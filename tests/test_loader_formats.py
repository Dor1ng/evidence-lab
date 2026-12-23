"""Tests for PDF/DOCX loading, limits, error codes and source provenance."""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import zipfile

import pytest
from pypdf import PdfReader, PdfWriter

from app.chunker import chunk_document
from app.loader import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_PDF_PAGES,
    DEFAULT_TIMEOUT_SECONDS,
    DOCX_LOADER,
    PDF_LOADER,
    SUPPORTED_SUFFIXES,
    DocumentLoadError,
    load_document,
)
from tests.document_samples import build_docx, build_pdf

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Fixture builders (runtime only; the tests stay offline and self-contained)
# ---------------------------------------------------------------------------


def _encrypt_pdf(data: bytes, password: str = "secret") -> bytes:
    """Encrypt a PDF with RC4-128 (no ``cryptography`` dependency needed)."""
    writer = PdfWriter()
    writer.append(PdfReader(io.BytesIO(data)))
    writer.encrypt(password, algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _docx_without_content_types() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("hello.txt", "not an OOXML package")
    return buffer.getvalue()


def _docx_with_broken_document_xml(valid: bytes) -> bytes:
    source = zipfile.ZipFile(io.BytesIO(valid))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "word/document.xml":
                data = (
                    b"<w:document xmlns:w='http://schemas.openxmlformats.org/"
                    b"wordprocessingml/2006/main'><w:body><w:p>"
                )
            target.writestr(item, data)
    return buffer.getvalue()


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


# ---------------------------------------------------------------------------
# Contract basics
# ---------------------------------------------------------------------------


def test_supported_suffixes_and_default_limits() -> None:
    assert SUPPORTED_SUFFIXES[".pdf"] == "application/pdf"
    assert SUPPORTED_SUFFIXES[".docx"] == (
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    )
    assert SUPPORTED_SUFFIXES[".md"] == "text/markdown"
    assert SUPPORTED_SUFFIXES[".txt"] == "text/plain"
    assert DEFAULT_MAX_BYTES >= 10 * 1024 * 1024
    assert 1 <= DEFAULT_MAX_PDF_PAGES <= 1000
    assert DEFAULT_TIMEOUT_SECONDS >= 1


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

_DOCX_PARAGRAPHS: list[tuple[str, str | None]] = [
    ("第一段：检索增强生成把检索与生成结合起来。", None),
    ("RAG 指南", "Heading 1"),
    ("第二段：引用必须能够回溯到原文。", None),
    ("   ", None),
    ("第三段：来源定位包含段落编号与字符偏移。", None),
    ("附录：另一个标题样式不应覆盖首个标题。", "Title"),
]
_DOCX_TEXTS = [
    "第一段：检索增强生成把检索与生成结合起来。",
    "RAG 指南",
    "第二段：引用必须能够回溯到原文。",
    "第三段：来源定位包含段落编号与字符偏移。",
    "附录：另一个标题样式不应覆盖首个标题。",
]
_DOCX_STYLES = ["Normal", "Heading 1", "Normal", "Normal", "Title"]


def test_docx_loads_paragraphs_with_provenance_and_chunks(
    tmp_path: Path,
) -> None:
    corpus_root = tmp_path / "corpus"
    path = _write(
        corpus_root / "guides" / "rag-guide.docx",
        build_docx(_DOCX_PARAGRAPHS),
    )

    loaded = load_document(path, corpus_root)
    expected_text = "\n\n".join(_DOCX_TEXTS)
    document = loaded.document
    metadata = document.metadata

    assert loaded.text == expected_text
    assert document.source == "guides/rag-guide.docx"
    assert document.mime_type == (
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    )
    assert document.title == "RAG 指南"
    assert document.char_count == len(expected_text)
    assert document.chunk_count == 0
    assert document.sha256 == sha256(expected_text.encode("utf-8")).hexdigest()
    assert document.document_id == "doc_" + sha256(
        f"guides/rag-guide.docx\0{document.sha256}".encode("utf-8")
    ).hexdigest()

    assert metadata["loader"] == DOCX_LOADER == "docx-python-docx-v1"
    assert metadata["provenance_kind"] == "docx_paragraphs"
    assert metadata["paragraph_count"] == len(_DOCX_TEXTS)
    assert metadata["suffix"] == ".docx"
    assert metadata["line_count"] == expected_text.count("\n") + 1
    json.dumps(metadata)  # metadata must stay JSON-serializable

    segments = metadata["provenance_segments"]
    assert [segment["kind"] for segment in segments] == (
        ["docx_paragraph"] * len(_DOCX_TEXTS)
    )
    assert [segment["paragraph"] for segment in segments] == list(
        range(len(_DOCX_TEXTS))
    )
    assert [segment["style"] for segment in segments] == _DOCX_STYLES
    assert segments[0]["start_char"] == 0
    assert segments[-1]["end_char"] == len(expected_text)
    assert all(
        loaded.text[segment["start_char"]:segment["end_char"]] == expected
        for segment, expected in zip(segments, _DOCX_TEXTS, strict=True)
    )
    assert all(
        left["end_char"] + 2 == right["start_char"]
        for left, right in zip(segments[:-1], segments[1:], strict=True)
    )
    assert "\n\n".join(
        loaded.text[segment["start_char"]:segment["end_char"]]
        for segment in segments
    ) == loaded.text

    chunked = chunk_document(
        document,
        loaded.text,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
    )
    assert len(chunked.chunks) == 1
    chunk = chunked.chunks[0]
    assert chunk.text == expected_text
    assert chunk.start_char == 0
    assert chunk.end_char == len(expected_text)
    assert chunk.provenance["kind"] == "docx_paragraphs"
    assert chunk.provenance["paragraphs"] == list(range(len(_DOCX_TEXTS)))
    assert len(chunk.provenance["segments"]) == len(_DOCX_TEXTS)
    assert chunked.document.chunk_count == 1
    assert chunked.document.metadata["provenance_segments"] == segments

    second = load_document(path, corpus_root)
    assert second.text == loaded.text
    assert second.document.document_id == document.document_id
    assert second.document.sha256 == document.sha256
    assert second.document.char_count == document.char_count
    assert second.document.title == document.title
    assert second.document.mime_type == document.mime_type
    assert second.document.metadata == metadata


def test_docx_title_uses_first_heading_or_title_style(tmp_path: Path) -> None:
    cover_path = _write(
        tmp_path / "cover.docx",
        build_docx([("正文内容。", None), ("封面标题", "Title")]),
    )
    assert load_document(cover_path).document.title == "封面标题"

    order_path = _write(
        tmp_path / "order.docx",
        build_docx(
            [
                ("正文内容。", None),
                ("封面标题", "Title"),
                ("章节标题", "Heading 1"),
            ]
        ),
    )
    assert load_document(order_path).document.title == "封面标题"

    fallback_path = _write(
        tmp_path / "monthly-report.docx",
        build_docx([("正文内容。", None), ("二级标题", "Heading 2")]),
    )
    assert load_document(fallback_path).document.title == "monthly-report"


@pytest.mark.parametrize(
    "paragraphs",
    [
        pytest.param([], id="no-paragraphs"),
        pytest.param([("", None), ("   ", None)], id="empty-and-whitespace"),
    ],
)
def test_docx_blank_document_raises_empty_document(
    tmp_path: Path,
    paragraphs: list[tuple[str, str | None]],
) -> None:
    path = _write(tmp_path / "blank.docx", build_docx(paragraphs))

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path)

    error = excinfo.value
    assert error.code == "empty_document"
    assert "no extractable text" in str(error)
    assert "DOCX" in str(error)


def test_docx_invalid_and_corrupt_files(tmp_path: Path) -> None:
    valid = build_docx([("正文内容。", None)])
    cases = [
        (
            "not-a-docx.docx",
            b"this is definitely not a DOCX package",
            "invalid_docx",
        ),
        ("empty.docx", b"", "invalid_docx"),
        ("truncated.docx", valid[: len(valid) // 2], "invalid_docx"),
        ("no-content-types.docx", _docx_without_content_types(), "invalid_docx"),
        ("broken-xml.docx", _docx_with_broken_document_xml(valid), "corrupt_docx"),
    ]

    for filename, data, expected_code in cases:
        path = _write(tmp_path / filename, data)
        with pytest.raises(DocumentLoadError) as excinfo:
            load_document(path)
        assert excinfo.value.code == expected_code, filename
        assert "DOCX" in str(excinfo.value), filename


def test_docx_too_large_limit(tmp_path: Path) -> None:
    data = build_docx([("正文内容。", None)])
    path = _write(tmp_path / "large.docx", data)

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path, max_bytes=len(data) - 1)
    error = excinfo.value
    assert error.code == "too_large"
    assert "too large" in str(error)
    assert f"{len(data) - 1}-byte limit" in str(error)

    assert load_document(path, max_bytes=len(data)).text == "正文内容。"


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


def test_pdf_loads_pages_with_provenance_and_chunks(tmp_path: Path) -> None:
    page_one = "Alpha one\nAlpha two"
    page_two = "Beta page"
    corpus_root = tmp_path / "corpus"
    path = _write(
        corpus_root / "guides" / "rag-handbook.pdf",
        build_pdf([page_one, page_two], title="RAG Handbook"),
    )

    loaded = load_document(path, source_root=corpus_root)
    expected_text = f"{page_one}\n\n{page_two}"
    document = loaded.document
    metadata = document.metadata

    assert loaded.text == expected_text
    assert document.source == "guides/rag-handbook.pdf"
    assert document.mime_type == "application/pdf"
    assert document.title == "RAG Handbook"
    assert document.char_count == len(expected_text)
    assert document.chunk_count == 0
    assert document.sha256 == sha256(expected_text.encode("utf-8")).hexdigest()
    assert document.document_id == "doc_" + sha256(
        f"guides/rag-handbook.pdf\0{document.sha256}".encode("utf-8")
    ).hexdigest()

    assert metadata["loader"] == PDF_LOADER == "pdf-pypdf-v1"
    assert metadata["provenance_kind"] == "pdf_pages"
    assert metadata["page_count"] == 2
    assert metadata["suffix"] == ".pdf"
    assert metadata["line_count"] == expected_text.count("\n") + 1
    json.dumps(metadata)

    segments = metadata["provenance_segments"]
    assert segments == [
        {
            "kind": "pdf_page",
            "page": 1,
            "start_char": 0,
            "end_char": len(page_one),
        },
        {
            "kind": "pdf_page",
            "page": 2,
            "start_char": len(page_one) + 2,
            "end_char": len(expected_text),
        },
    ]
    assert all(
        loaded.text[segment["start_char"]:segment["end_char"]] == page
        for segment, page in zip(segments, [page_one, page_two], strict=True)
    )
    assert "\n\n".join(
        loaded.text[segment["start_char"]:segment["end_char"]]
        for segment in segments
    ) == loaded.text

    chunked = chunk_document(
        document,
        loaded.text,
        chunk_size_chars=1000,
        chunk_overlap_chars=100,
    )
    assert len(chunked.chunks) == 1
    chunk = chunked.chunks[0]
    assert chunk.text == expected_text
    assert chunk.provenance["kind"] == "pdf_pages"
    assert chunk.provenance["pages"] == [1, 2]
    assert [item["page"] for item in chunk.provenance["segments"]] == [1, 2]
    assert chunked.document.metadata["provenance_segments"] == segments

    second = load_document(path, source_root=corpus_root)
    assert second.text == loaded.text
    assert second.document.document_id == document.document_id
    assert second.document.sha256 == document.sha256
    assert second.document.char_count == document.char_count
    assert second.document.title == document.title
    assert second.document.mime_type == document.mime_type
    assert second.document.metadata == metadata


def test_pdf_skips_blank_pages_but_keeps_page_numbers(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "three-pages.pdf",
        build_pdf(["Alpha page", None, "Gamma page"], title="Three Pages"),
    )

    loaded = load_document(path)
    expected_text = "Alpha page\n\nGamma page"

    assert loaded.text == expected_text
    assert loaded.document.title == "Three Pages"
    assert loaded.document.metadata["page_count"] == 3
    assert loaded.document.metadata["provenance_segments"] == [
        {
            "kind": "pdf_page",
            "page": 1,
            "start_char": 0,
            "end_char": len("Alpha page"),
        },
        {
            "kind": "pdf_page",
            "page": 3,
            "start_char": len("Alpha page") + 2,
            "end_char": len(expected_text),
        },
    ]
    segments = loaded.document.metadata["provenance_segments"]
    assert loaded.text[segments[0]["start_char"]:segments[0]["end_char"]] == (
        "Alpha page"
    )
    assert loaded.text[segments[1]["start_char"]:segments[1]["end_char"]] == (
        "Gamma page"
    )


@pytest.mark.parametrize("title", [None, "", "   "])
def test_pdf_title_falls_back_to_filename_stem(
    tmp_path: Path,
    title: str | None,
) -> None:
    path = _write(
        tmp_path / "quarterly-report.pdf",
        build_pdf(["Page text"], title=title),
    )

    loaded = load_document(path)

    assert loaded.document.title == "quarterly-report"


@pytest.mark.parametrize(
    "pages",
    [
        pytest.param([None, None], id="blank-pages"),
        pytest.param(["   "], id="whitespace-only"),
    ],
)
def test_pdf_without_extractable_text_requires_ocr(
    tmp_path: Path,
    pages: list[str | None],
) -> None:
    path = _write(
        tmp_path / "scanned.pdf",
        build_pdf(pages, title="Scanned"),
    )

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path)

    error = excinfo.value
    assert error.code == "ocr_required"
    assert "no extractable text" in str(error)
    assert "OCR" in str(error)


def test_pdf_corrupt_invalid_and_encrypted_files(tmp_path: Path) -> None:
    valid = build_pdf(["Secret text"], title="Valid")
    cases = [
        ("not-a-pdf.pdf", b"this is definitely not a PDF", "invalid_pdf"),
        ("empty.pdf", b"", "invalid_pdf"),
        ("truncated.pdf", valid[: len(valid) // 2], "corrupt_pdf"),
        (
            "garbage-body.pdf",
            b"%PDF-1.4\nthis is not a valid PDF body\n",
            "corrupt_pdf",
        ),
        ("encrypted.pdf", _encrypt_pdf(valid), "encrypted_pdf"),
    ]

    for filename, data, expected_code in cases:
        path = _write(tmp_path / filename, data)
        with pytest.raises(DocumentLoadError) as excinfo:
            load_document(path)
        assert excinfo.value.code == expected_code, filename
        assert "PDF" in str(excinfo.value), filename


def test_pdf_max_pages_limit(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "two-pages.pdf",
        build_pdf(["Alpha", "Beta"], title="Two"),
    )

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path, max_pdf_pages=1)
    error = excinfo.value
    assert error.code == "too_many_pages"
    assert "too many pages" in str(error)
    assert "max_pdf_pages" in str(error)

    assert load_document(path, max_pdf_pages=2).document.metadata[
        "page_count"
    ] == 2

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path, max_pdf_pages=0)
    assert excinfo.value.code == "too_many_pages"


def test_pdf_default_page_limit_is_enforced(tmp_path: Path) -> None:
    over_limit = _write(
        tmp_path / "too-many.pdf",
        build_pdf(["Page"] * (DEFAULT_MAX_PDF_PAGES + 1), title="Many"),
    )
    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(over_limit)
    assert excinfo.value.code == "too_many_pages"
    assert str(DEFAULT_MAX_PDF_PAGES) in str(excinfo.value)

    at_limit = _write(
        tmp_path / "at-limit.pdf",
        build_pdf(["Page"] * DEFAULT_MAX_PDF_PAGES, title="At Limit"),
    )
    loaded = load_document(at_limit)
    assert loaded.document.title == "At Limit"
    assert loaded.document.metadata["page_count"] == DEFAULT_MAX_PDF_PAGES
    assert len(loaded.document.metadata["provenance_segments"]) == (
        DEFAULT_MAX_PDF_PAGES
    )


def test_pdf_too_large_limit(tmp_path: Path) -> None:
    data = build_pdf(["Alpha"], title="Small")
    path = _write(tmp_path / "large.pdf", data)

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path, max_bytes=len(data) - 1)
    error = excinfo.value
    assert error.code == "too_large"
    assert "too large" in str(error)
    assert f"{len(data) - 1}-byte limit" in str(error)

    assert load_document(path, max_bytes=len(data)).document.title == "Small"

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path, max_bytes=0)
    assert excinfo.value.code == "too_large"


# ---------------------------------------------------------------------------
# Limits shared by formats
# ---------------------------------------------------------------------------


def test_max_bytes_applies_to_text_documents(tmp_path: Path) -> None:
    path = _write(tmp_path / "notes.txt", b"hello")

    loaded = load_document(path)
    assert loaded.text == "hello"
    assert loaded.document.metadata == {
        "encoding": "utf-8",
        "line_count": 1,
        "loader": "local-text-v1",
        "suffix": ".txt",
    }

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path, max_bytes=4)
    assert excinfo.value.code == "too_large"

    assert load_document(path, max_bytes=5).text == "hello"


def test_processing_timeout_for_pdf_and_docx(tmp_path: Path) -> None:
    cases = [
        (
            "timeout.pdf",
            build_pdf(["Alpha"], title="Timeout"),
            "PDF",
        ),
        (
            "timeout.docx",
            build_docx([("正文内容。", None)]),
            "DOCX",
        ),
    ]

    for filename, data, label in cases:
        path = _write(tmp_path / filename, data)
        with pytest.raises(DocumentLoadError) as excinfo:
            load_document(path, timeout_seconds=0)
        error = excinfo.value
        assert error.code == "timeout", filename
        assert "timed out" in str(error), filename
        assert label in str(error), filename


@pytest.mark.parametrize(
    ("module_name", "filename", "data_factory", "package_hint"),
    [
        (
            "pypdf",
            "dep.pdf",
            lambda: build_pdf(["Alpha"]),
            "pypdf",
        ),
        (
            "docx",
            "dep.docx",
            lambda: build_docx([("正文内容。", None)]),
            "python-docx",
        ),
    ],
)
def test_missing_dependencies_raise_document_load_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    filename: str,
    data_factory: Callable[[], bytes],
    package_hint: str,
) -> None:
    path = _write(tmp_path / filename, data_factory())
    monkeypatch.setitem(sys.modules, module_name, None)

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path)

    error = excinfo.value
    assert error.code == "missing_dependency"
    assert package_hint in str(error)
    assert "install" in str(error)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_bytes": -1},
        {"max_bytes": 1.5},
        {"max_bytes": True},
        {"max_pdf_pages": -1},
        {"timeout_seconds": -0.1},
        {"timeout_seconds": float("inf")},
    ],
)
def test_invalid_limits_are_rejected(
    tmp_path: Path,
    kwargs: dict[str, object],
) -> None:
    path = _write(tmp_path / "notes.txt", b"hello")

    with pytest.raises(DocumentLoadError) as excinfo:
        load_document(path, **kwargs)  # type: ignore[arg-type]

    assert excinfo.value.code == "invalid_limit"
    assert "must be" in str(excinfo.value)
