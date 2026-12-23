from hashlib import sha256

import pytest

from app.chunker import ChunkingError, chunk_document
from app.models import Document


def make_document(
    text: str,
    *,
    mime_type: str = "text/plain",
    source: str = "notes.txt",
) -> Document:
    content_sha256 = sha256(text.encode("utf-8")).hexdigest()
    document_id = "doc_" + sha256(
        f"{source}\0{content_sha256}".encode("utf-8")
    ).hexdigest()
    return Document(
        document_id=document_id,
        source=source,
        sha256=content_sha256,
        mime_type=mime_type,
        title=source,
        char_count=len(text),
        chunk_count=0,
    )


def test_empty_document_returns_no_chunks() -> None:
    document = make_document("")

    result = chunk_document(
        document,
        "",
        chunk_size_chars=10,
        chunk_overlap_chars=2,
    )

    assert result.chunks == []
    assert result.document.chunk_count == 0


def test_plain_text_uses_fixed_size_and_overlap() -> None:
    text = "abcdefghijklmnopqrstuvwxyz"
    document = make_document(text)

    result = chunk_document(
        document,
        text,
        chunk_size_chars=10,
        chunk_overlap_chars=3,
    )

    assert [chunk.ordinal for chunk in result.chunks] == [0, 1, 2, 3]
    assert [
        (chunk.start_char, chunk.end_char) for chunk in result.chunks
    ] == [(0, 10), (7, 17), (14, 24), (21, 26)]
    assert [
        chunk.text for chunk in result.chunks
    ] == [
        "abcdefghij",
        "hijklmnopq",
        "opqrstuvwx",
        "vwxyz",
    ]
    assert result.chunks[0].text[-3:] == result.chunks[1].text[:3]
    assert result.document.chunk_count == len(result.chunks)
    assert all(
        chunk.document_id == document.document_id
        for chunk in result.chunks
    )
    assert all(
        chunk.sha256 == sha256(chunk.text.encode("utf-8")).hexdigest()
        for chunk in result.chunks
    )


def test_markdown_headings_create_nested_heading_paths() -> None:
    text = "preamble\n# A 标题\nintro\n## B\nbody\n### C\ndeep\n## D\nlast"
    document = make_document(text, mime_type="text/markdown", source="guide.md")

    result = chunk_document(
        document,
        text,
        chunk_size_chars=600,
        chunk_overlap_chars=0,
    )

    assert [chunk.heading_path for chunk in result.chunks] == [
        [],
        ["A 标题"],
        ["A 标题", "B"],
        ["A 标题", "B", "C"],
        ["A 标题", "D"],
    ]
    assert "".join(chunk.text for chunk in result.chunks) == text
    assert [
        (chunk.start_char, chunk.end_char) for chunk in result.chunks
    ] == [(0, 9), (9, 22), (22, 32), (32, 43), (43, 52)]


def test_headings_inside_fenced_code_are_ignored() -> None:
    text = "```md\n# not a heading\n```\n# Real heading\nbody"
    document = make_document(text, mime_type="text/markdown", source="guide.md")

    result = chunk_document(
        document,
        text,
        chunk_size_chars=600,
        chunk_overlap_chars=0,
    )

    assert [chunk.heading_path for chunk in result.chunks] == [
        [],
        ["Real heading"],
    ]
    assert "".join(chunk.text for chunk in result.chunks) == text


def test_long_section_keeps_heading_path_and_overlap() -> None:
    body = "0123456789" * 6
    text = f"# Long\n{body}"
    document = make_document(text, mime_type="text/markdown", source="long.md")

    result = chunk_document(
        document,
        text,
        chunk_size_chars=20,
        chunk_overlap_chars=5,
    )

    assert len(result.chunks) > 1
    assert all(
        chunk.heading_path == ["Long"] for chunk in result.chunks
    )
    for left, right in zip(result.chunks, result.chunks[1:]):
        assert left.end_char - right.start_char == 5


def test_chunk_ids_are_stable_across_repeated_calls() -> None:
    text = "# Stable\n" + "same content " * 30
    document = make_document(text, mime_type="text/markdown", source="stable.md")

    first = chunk_document(document, text)
    second = chunk_document(document, text)

    assert [
        chunk.chunk_id for chunk in first.chunks
    ] == [chunk.chunk_id for chunk in second.chunks]


def test_invalid_overlap_is_rejected() -> None:
    text = "content"
    document = make_document(text)

    with pytest.raises(ChunkingError, match="smaller than chunk_size_chars"):
        chunk_document(
            document,
            text,
            chunk_size_chars=10,
            chunk_overlap_chars=10,
        )


def test_document_char_count_must_match_text() -> None:
    document = make_document("short")

    with pytest.raises(ChunkingError, match="char_count must equal len"):
        chunk_document(
            document,
            "longer text",
            chunk_size_chars=10,
            chunk_overlap_chars=2,
        )
