"""Load local documents into normalized text and immutable metadata.

Markdown and plain-text files keep the original ``local-text-v1`` behaviour:
UTF-8 decoding with optional BOM removal, newline normalization, Markdown H1
title extraction, and the same default metadata keys and error messages.

Text-based PDF and DOCX files are additionally supported.  Extracted text is
normalized, each PDF page or DOCX paragraph is stripped, empty blocks are
omitted, and the remaining blocks are joined with a blank line (``"\n\n"``).
``Document.metadata`` then carries ``provenance_segments`` with half-open
character offsets into that returned text so chunks and citations can be
traced back to PDF pages or DOCX paragraphs:

* PDF: ``loader="pdf-pypdf-v1"``, ``provenance_kind="pdf_pages"``,
  ``page_count`` (total pages, including blank ones) and segments of the form
  ``{"kind": "pdf_page", "page": 1, "start_char": 0, "end_char": N}``.
  ``page`` is the 1-based original page number, so blank pages leave gaps.
* DOCX: ``loader="docx-python-docx-v1"``, ``provenance_kind="docx_paragraphs"``,
  ``paragraph_count`` (number of extracted non-empty body paragraphs) and
  segments of the form
  ``{"kind": "docx_paragraph", "paragraph": 0, "start_char": 0,
  "end_char": N, "style": "Normal"}``.  ``paragraph`` is the 0-based index
  among extracted non-empty paragraphs; ``style`` is included when the
  paragraph style can be resolved; table content is not extracted.
* Both formats also record ``suffix`` and ``line_count`` in metadata.

OCR is intentionally out of scope: image-only or blank PDFs fail with
``code="ocr_required"`` and a message that says OCR is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
import re
import time
from typing import Any
from zipfile import BadZipFile

from app.models import Document


SUPPORTED_SUFFIXES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".pdf": "application/pdf",
    ".docx": (
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    ),
}
MARKDOWN_SUFFIXES = {".md", ".markdown"}
PDF_SUFFIXES = {".pdf"}
DOCX_SUFFIXES = {".docx"}

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_MAX_PDF_PAGES = 200
DEFAULT_TIMEOUT_SECONDS = 30.0

TEXT_LOADER = "local-text-v1"
PDF_LOADER = "pdf-pypdf-v1"
DOCX_LOADER = "docx-python-docx-v1"
PDF_PROVENANCE_KIND = "pdf_pages"
DOCX_PROVENANCE_KIND = "docx_paragraphs"

_BLOCK_SEPARATOR = "\n\n"
_TITLE_STYLE_NAMES = {"heading 1", "title"}
_TITLE_STYLE_IDS = {"heading1", "title"}

_H1_PATTERN = re.compile(r"^ {0,3}#(?!#)[ \t]+(.+?)(?:[ \t]+#+[ \t]*)?$")
_FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})")


class DocumentLoadError(ValueError):
    """Raised when a source file cannot be loaded as a supported document.

    ``code`` is a stable, machine-readable reason.  The codes raised by this
    module are: ``unsupported_extension``, ``not_found``, ``not_a_file``,
    ``read_error``, ``source_root_not_found``, ``source_root_not_directory``,
    ``outside_source_root``, ``invalid_utf8``, ``invalid_limit``,
    ``too_large``, ``missing_dependency``, ``invalid_pdf``, ``corrupt_pdf``,
    ``encrypted_pdf``, ``too_many_pages``, ``ocr_required``, ``timeout``,
    ``invalid_docx``, ``corrupt_docx`` and ``empty_document``.
    """

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    """Normalized text and its immutable document metadata."""

    document: Document
    text: str


@dataclass(frozen=True, slots=True)
class _Limits:
    max_bytes: int
    max_pdf_pages: int
    timeout_seconds: float


@dataclass(frozen=True, slots=True)
class _Deadline:
    """Monotonic processing deadline shared by the PDF/DOCX extractors."""

    expires_at: float
    timeout_seconds: float

    @classmethod
    def start(cls, timeout_seconds: float) -> _Deadline:
        return cls(
            expires_at=time.monotonic() + timeout_seconds,
            timeout_seconds=timeout_seconds,
        )

    def check(self, path: Path, label: str) -> None:
        if time.monotonic() >= self.expires_at:
            raise DocumentLoadError(
                f"{label} processing timed out after "
                f"{self.timeout_seconds:g} seconds: {path}",
                code="timeout",
            )


def load_document(
    path: str | Path,
    source_root: str | Path | None = None,
    *,
    max_bytes: int | None = None,
    max_pdf_pages: int | None = None,
    timeout_seconds: float | None = None,
) -> LoadedDocument:
    """Load one supported file into normalized text and metadata.

    Markdown, TXT, PDF and DOCX files are accepted.  ``max_bytes``,
    ``max_pdf_pages`` and ``timeout_seconds`` fall back to
    ``DEFAULT_MAX_BYTES``, ``DEFAULT_MAX_PDF_PAGES`` and
    ``DEFAULT_TIMEOUT_SECONDS`` when ``None``.

    ``max_bytes`` is enforced for every format; the page limit and the
    monotonic processing deadline apply to PDF and DOCX.  ``timeout_seconds=0``
    expires immediately, which is useful for deterministic tests.  A value of
    ``0`` for ``max_bytes`` or ``max_pdf_pages`` rejects any non-empty content
    or any page respectively instead of being treated as "unlimited".
    """
    resolved_path = _resolve_file(path)
    suffix = resolved_path.suffix.lower()
    mime_type = SUPPORTED_SUFFIXES.get(suffix)
    if mime_type is None:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise DocumentLoadError(
            f"unsupported document extension {suffix!r}; expected one of: "
            f"{supported}",
            code="unsupported_extension",
        )

    limits = _resolve_limits(max_bytes, max_pdf_pages, timeout_seconds)
    deadline = _Deadline.start(limits.timeout_seconds)

    if suffix in PDF_SUFFIXES:
        title, text, metadata = _load_pdf(resolved_path, limits, deadline)
    elif suffix in DOCX_SUFFIXES:
        title, text, metadata = _load_docx(resolved_path, limits, deadline)
    else:
        title, text, metadata = _load_text(resolved_path, suffix, limits)

    source = _build_source(resolved_path, source_root)
    content_sha256 = sha256(text.encode("utf-8")).hexdigest()
    document_id = "doc_" + sha256(
        f"{source}\0{content_sha256}".encode("utf-8")
    ).hexdigest()

    document = Document(
        document_id=document_id,
        source=source,
        sha256=content_sha256,
        mime_type=mime_type,
        title=title,
        char_count=len(text),
        chunk_count=0,
        metadata=metadata,
    )
    return LoadedDocument(document=document, text=text)


def _load_text(
    resolved_path: Path,
    suffix: str,
    limits: _Limits,
) -> tuple[str, str, dict[str, Any]]:
    raw_bytes = _read_limited_bytes(resolved_path, limits.max_bytes)
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentLoadError(
            f"document is not valid UTF-8: {resolved_path}",
            code="invalid_utf8",
        ) from exc

    text = _normalize_newlines(decoded)
    title = (
        _extract_markdown_title(text)
        if suffix in MARKDOWN_SUFFIXES
        else None
    ) or resolved_path.stem
    metadata = {
        "encoding": "utf-8",
        "line_count": _count_lines(text),
        "loader": TEXT_LOADER,
        "suffix": suffix,
    }
    return title, text, metadata


def _load_pdf(
    resolved_path: Path,
    limits: _Limits,
    deadline: _Deadline,
) -> tuple[str, str, dict[str, Any]]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentLoadError(
            "pypdf is required to load PDF documents; install it with "
            f"'pip install pypdf': {resolved_path}",
            code="missing_dependency",
        ) from exc

    deadline.check(resolved_path, "PDF")
    raw_bytes = _read_limited_bytes(resolved_path, limits.max_bytes)
    deadline.check(resolved_path, "PDF")
    if not raw_bytes:
        raise DocumentLoadError(
            f"invalid PDF file (empty file): {resolved_path}",
            code="invalid_pdf",
        )
    if b"%PDF-" not in raw_bytes[:1024]:
        raise DocumentLoadError(
            f"invalid PDF file (missing %PDF- header): {resolved_path}",
            code="invalid_pdf",
        )

    try:
        reader = PdfReader(BytesIO(raw_bytes))
        if reader.is_encrypted:
            raise DocumentLoadError(
                "encrypted PDF files are not supported (password required): "
                f"{resolved_path}",
                code="encrypted_pdf",
            )
        pages = reader.pages
        page_count = len(pages)
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(
            f"corrupt or unreadable PDF file: {resolved_path}: {exc}",
            code="corrupt_pdf",
        ) from exc

    if page_count > limits.max_pdf_pages:
        raise DocumentLoadError(
            f"PDF has too many pages ({page_count}); max_pdf_pages limit is "
            f"{limits.max_pdf_pages}: {resolved_path}",
            code="too_many_pages",
        )

    title = _extract_pdf_metadata_title(reader) or resolved_path.stem

    page_texts: list[tuple[int, str, dict[str, Any]]] = []
    for page_index in range(page_count):
        deadline.check(resolved_path, "PDF")
        try:
            page = pages[page_index]
            raw_page_text = page.extract_text() or ""
        except Exception as exc:
            raise DocumentLoadError(
                f"corrupt or unreadable PDF file at page {page_index + 1}: "
                f"{resolved_path}: {exc}",
                code="corrupt_pdf",
            ) from exc
        page_text = _normalize_newlines(raw_page_text).strip()
        if page_text:
            page_texts.append((page_index + 1, page_text, {}))
        deadline.check(resolved_path, "PDF")

    deadline.check(resolved_path, "PDF")
    if not page_texts:
        raise DocumentLoadError(
            "PDF has no extractable text (blank, image-only, or scanned "
            f"PDF); OCR is required: {resolved_path}",
            code="ocr_required",
        )

    text, segments = _build_provenance(
        page_texts,
        kind="pdf_page",
        number_key="page",
    )
    metadata = {
        "loader": PDF_LOADER,
        "provenance_kind": PDF_PROVENANCE_KIND,
        "page_count": page_count,
        "provenance_segments": segments,
        "suffix": resolved_path.suffix.lower(),
        "line_count": _count_lines(text),
    }
    return title, text, metadata


def _load_docx(
    resolved_path: Path,
    limits: _Limits,
    deadline: _Deadline,
) -> tuple[str, str, dict[str, Any]]:
    try:
        from docx import Document as DocxDocument
        from docx.opc.exceptions import PackageNotFoundError
    except ImportError as exc:
        raise DocumentLoadError(
            "python-docx is required to load DOCX documents; install it with "
            f"'pip install python-docx': {resolved_path}",
            code="missing_dependency",
        ) from exc

    deadline.check(resolved_path, "DOCX")
    raw_bytes = _read_limited_bytes(resolved_path, limits.max_bytes)
    deadline.check(resolved_path, "DOCX")
    try:
        docx_document = DocxDocument(BytesIO(raw_bytes))
    except Exception as exc:
        if isinstance(exc, (BadZipFile, PackageNotFoundError, KeyError)):
            raise DocumentLoadError(
                "invalid DOCX file (not a valid OOXML package): "
                f"{resolved_path}: {exc}",
                code="invalid_docx",
            ) from exc
        raise DocumentLoadError(
            f"corrupt or unreadable DOCX file: {resolved_path}: {exc}",
            code="corrupt_docx",
        ) from exc

    deadline.check(resolved_path, "DOCX")
    try:
        paragraphs = docx_document.paragraphs
    except Exception as exc:
        raise DocumentLoadError(
            f"corrupt or unreadable DOCX file: {resolved_path}: {exc}",
            code="corrupt_docx",
        ) from exc

    # Only body paragraphs are extracted; table cell text is out of scope for
    # this loader version.  Indexes are 0-based positions among extracted
    # non-empty paragraphs, matching the decoded text order.
    blocks: list[tuple[int, str, dict[str, Any]]] = []
    title: str | None = None
    for paragraph_index, paragraph in enumerate(paragraphs):
        deadline.check(resolved_path, "DOCX")
        try:
            raw_text = paragraph.text or ""
        except Exception as exc:
            raise DocumentLoadError(
                "corrupt or unreadable DOCX file at paragraph "
                f"{paragraph_index}: {resolved_path}: {exc}",
                code="corrupt_docx",
            ) from exc
        block_text = _normalize_newlines(raw_text).strip()
        if not block_text:
            continue

        style_name, style_id = _docx_paragraph_style(paragraph)
        if title is None and _is_title_style(style_name, style_id):
            title = block_text
        extras: dict[str, Any] = {}
        if style_name is not None:
            extras["style"] = style_name
        blocks.append((len(blocks), block_text, extras))
        deadline.check(resolved_path, "DOCX")

    deadline.check(resolved_path, "DOCX")
    if not blocks:
        raise DocumentLoadError(
            f"DOCX document contains no extractable text: {resolved_path}",
            code="empty_document",
        )

    text, segments = _build_provenance(
        blocks,
        kind="docx_paragraph",
        number_key="paragraph",
    )
    metadata = {
        "loader": DOCX_LOADER,
        "provenance_kind": DOCX_PROVENANCE_KIND,
        "paragraph_count": len(segments),
        "provenance_segments": segments,
        "suffix": resolved_path.suffix.lower(),
        "line_count": _count_lines(text),
    }
    return title or resolved_path.stem, text, metadata


def _build_provenance(
    blocks: list[tuple[int, str, dict[str, Any]]],
    *,
    kind: str,
    number_key: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Join non-empty blocks with blank lines and record final-text offsets."""
    parts: list[str] = []
    segments: list[dict[str, Any]] = []
    cursor = 0
    for number, block_text, extras in blocks:
        if parts:
            cursor += len(_BLOCK_SEPARATOR)
        start_char = cursor
        end_char = start_char + len(block_text)
        segments.append(
            {
                "kind": kind,
                number_key: number,
                "start_char": start_char,
                "end_char": end_char,
                **extras,
            }
        )
        parts.append(block_text)
        cursor = end_char
    return _BLOCK_SEPARATOR.join(parts), segments


def _extract_pdf_metadata_title(reader: Any) -> str | None:
    """Return a non-empty PDF metadata title, or ``None`` when unavailable."""
    try:
        info = reader.metadata
        raw_title = info.title if info is not None else None
    except Exception:
        # A broken document-information dictionary must not hide PDF text.
        return None
    if not isinstance(raw_title, str):
        return None
    title = _normalize_newlines(raw_title).strip()
    return title or None


def _docx_paragraph_style(paragraph: Any) -> tuple[str | None, str | None]:
    """Return best-effort ``(style name, style id)`` for a paragraph."""
    try:
        style = paragraph.style
    except Exception:
        return None, None
    if style is None:
        return None, None
    raw_name = getattr(style, "name", None)
    raw_style_id = getattr(style, "style_id", None)
    name = (
        raw_name.strip()
        if isinstance(raw_name, str) and raw_name.strip()
        else None
    )
    style_id = (
        raw_style_id.strip()
        if isinstance(raw_style_id, str) and raw_style_id.strip()
        else None
    )
    return name, style_id


def _is_title_style(style_name: str | None, style_id: str | None) -> bool:
    if style_name is not None and style_name.lower() in _TITLE_STYLE_NAMES:
        return True
    if style_id is not None and style_id.lower() in _TITLE_STYLE_IDS:
        return True
    return False


def _resolve_limits(
    max_bytes: int | None,
    max_pdf_pages: int | None,
    timeout_seconds: float | None,
) -> _Limits:
    return _Limits(
        max_bytes=_resolve_int_limit(
            "max_bytes",
            max_bytes,
            DEFAULT_MAX_BYTES,
        ),
        max_pdf_pages=_resolve_int_limit(
            "max_pdf_pages",
            max_pdf_pages,
            DEFAULT_MAX_PDF_PAGES,
        ),
        timeout_seconds=_resolve_timeout_limit(timeout_seconds),
    )


def _resolve_int_limit(name: str, value: int | None, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DocumentLoadError(
            f"{name} must be a non-negative integer, got {value!r}",
            code="invalid_limit",
        )
    return value


def _resolve_timeout_limit(value: float | None) -> float:
    if value is None:
        return DEFAULT_TIMEOUT_SECONDS
    error_message = (
        "timeout_seconds must be a non-negative finite number, "
        f"got {value!r}"
    )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DocumentLoadError(error_message, code="invalid_limit")
    try:
        timeout = float(value)
    except OverflowError as exc:
        raise DocumentLoadError(error_message, code="invalid_limit") from exc
    if not math.isfinite(timeout) or timeout < 0:
        raise DocumentLoadError(error_message, code="invalid_limit")
    return timeout


def _read_limited_bytes(path: Path, max_bytes: int) -> bytes:
    try:
        with path.open("rb") as handle:
            data = handle.read(max_bytes + 1)
    except OSError as exc:
        raise DocumentLoadError(
            f"failed to read document: {path}",
            code="read_error",
        ) from exc
    if len(data) > max_bytes:
        raise DocumentLoadError(
            f"document is too large: {path} exceeds the {max_bytes}-byte "
            "limit",
            code="too_large",
        )
    return data


def _resolve_file(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise DocumentLoadError(
            f"document does not exist: {candidate}",
            code="not_found",
        ) from exc

    if not resolved.is_file():
        raise DocumentLoadError(
            f"document path is not a file: {resolved}",
            code="not_a_file",
        )
    return resolved


def _build_source(path: Path, source_root: str | Path | None) -> str:
    if source_root is None:
        return path.name

    root = Path(source_root).expanduser()
    try:
        resolved_root = root.resolve(strict=True)
    except FileNotFoundError as exc:
        raise DocumentLoadError(
            f"source root does not exist: {root}",
            code="source_root_not_found",
        ) from exc

    if not resolved_root.is_dir():
        raise DocumentLoadError(
            f"source root is not a directory: {resolved_root}",
            code="source_root_not_directory",
        )

    try:
        return path.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise DocumentLoadError(
            f"document is outside source root: {path}",
            code="outside_source_root",
        ) from exc


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _count_lines(text: str) -> int:
    return text.count("\n") + 1 if text else 0


def _extract_markdown_title(text: str) -> str | None:
    fence_character: str | None = None
    fence_length = 0

    for line in text.split("\n"):
        fence_match = _FENCE_PATTERN.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence_character is None:
                fence_character = marker[0]
                fence_length = len(marker)
            elif marker[0] == fence_character and len(marker) >= fence_length:
                fence_character = None
                fence_length = 0
            continue

        if fence_character is not None:
            continue

        heading_match = _H1_PATTERN.match(line)
        if heading_match:
            title = heading_match.group(1).strip()
            if title:
                return title

    return None
