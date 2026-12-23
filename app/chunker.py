"""Deterministic heading-aware chunking for normalized documents."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import re

from app.models import Chunk, Document
from app.provenance import resolve_chunk_provenance


DEFAULT_CHUNK_SIZE_CHARS = 600
DEFAULT_CHUNK_OVERLAP_CHARS = 100

_HEADING_PATTERN = re.compile(
    r"^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+[ \t]*)?$"
)
_FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})")


class ChunkingError(ValueError):
    """Raised when document text or chunk settings violate the contract."""


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    """Chunks plus document metadata updated with the final chunk count."""

    document: Document
    chunks: list[Chunk]


@dataclass(frozen=True, slots=True)
class _Section:
    start_char: int
    end_char: int
    heading_path: tuple[str, ...]


def chunk_document(
    document: Document,
    text: str,
    *,
    chunk_size_chars: int = DEFAULT_CHUNK_SIZE_CHARS,
    chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
) -> ChunkingResult:
    """Split normalized text into deterministic, heading-aware chunks."""
    if document.char_count != len(text):
        raise ChunkingError(
            "document.char_count must equal len(text): "
            f"{document.char_count} != {len(text)}"
        )
    if chunk_size_chars < 1:
        raise ChunkingError("chunk_size_chars must be at least 1")
    if chunk_overlap_chars < 0:
        raise ChunkingError("chunk_overlap_chars cannot be negative")
    if chunk_overlap_chars >= chunk_size_chars:
        raise ChunkingError(
            "chunk_overlap_chars must be smaller than chunk_size_chars"
        )

    sections = _split_sections(
        text,
        markdown=document.mime_type.startswith("text/markdown"),
    )
    chunks: list[Chunk] = []
    for section in sections:
        chunks.extend(
            _chunk_section(
                document=document,
                text=text,
                section=section,
                chunk_size_chars=chunk_size_chars,
                chunk_overlap_chars=chunk_overlap_chars,
                first_ordinal=len(chunks),
            )
        )

    updated_document = document.model_copy(
        update={
            "chunk_count": len(chunks),
            "metadata": {
                **document.metadata,
                "chunk_size_chars": chunk_size_chars,
                "chunk_overlap_chars": chunk_overlap_chars,
            },
        }
    )
    return ChunkingResult(document=updated_document, chunks=chunks)


def _split_sections(text: str, *, markdown: bool) -> list[_Section]:
    if not text:
        return []
    if not markdown:
        return [_Section(0, len(text), ())]

    sections: list[_Section] = []
    section_start = 0
    heading_path: tuple[str, ...] = ()
    line_start = 0
    fence_character: str | None = None
    fence_length = 0

    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        fence_match = _FENCE_PATTERN.match(content)
        if fence_match:
            marker = fence_match.group(1)
            if fence_character is None:
                fence_character = marker[0]
                fence_length = len(marker)
            elif marker[0] == fence_character and len(marker) >= fence_length:
                fence_character = None
                fence_length = 0
            line_start += len(line)
            continue

        heading_match = (
            _HEADING_PATTERN.match(content)
            if fence_character is None
            else None
        )
        if heading_match:
            if line_start > section_start:
                sections.append(
                    _Section(section_start, line_start, heading_path)
                )
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            heading_path = (*heading_path[: level - 1], title)
            section_start = line_start

        line_start += len(line)

    if section_start < len(text):
        sections.append(_Section(section_start, len(text), heading_path))
    return sections


def _chunk_section(
    *,
    document: Document,
    text: str,
    section: _Section,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    first_ordinal: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    start_char = section.start_char

    while start_char < section.end_char:
        end_char = min(start_char + chunk_size_chars, section.end_char)
        chunk_text = text[start_char:end_char]
        ordinal = first_ordinal + len(chunks)
        chunk_sha256 = sha256(chunk_text.encode("utf-8")).hexdigest()
        identity = "\0".join(
            (
                document.document_id,
                str(ordinal),
                str(start_char),
                str(end_char),
                "\x1f".join(section.heading_path),
                chunk_sha256,
            )
        )
        chunk_id = "chunk_" + sha256(identity.encode("utf-8")).hexdigest()
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                ordinal=ordinal,
                text=chunk_text,
                heading_path=list(section.heading_path),
                start_char=start_char,
                end_char=end_char,
                sha256=chunk_sha256,
                character_count=len(chunk_text),
                provenance=resolve_chunk_provenance(
                    document,
                    start_char,
                    end_char,
                ),
            )
        )

        if end_char == section.end_char:
            break
        start_char = end_char - chunk_overlap_chars

    return chunks
