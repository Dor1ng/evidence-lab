from pathlib import Path

import pytest

from app.loader import DocumentLoadError, load_document


def test_load_markdown_normalizes_newlines_and_extracts_title(
    tmp_path: Path,
) -> None:
    corpus_root = tmp_path / "corpus"
    path = corpus_root / "guides" / "rag.md"
    path.parent.mkdir(parents=True)
    path.write_bytes("# RAG 指南\r\n\r\n## 检索\r\n内容".encode("utf-8"))

    loaded = load_document(path, source_root=corpus_root)

    assert loaded.text == "# RAG 指南\n\n## 检索\n内容"
    assert loaded.document.source == "guides/rag.md"
    assert loaded.document.mime_type == "text/markdown"
    assert loaded.document.title == "RAG 指南"
    assert loaded.document.char_count == len(loaded.text)
    assert loaded.document.chunk_count == 0
    assert loaded.document.metadata["line_count"] == 4


def test_load_txt_uses_file_stem_as_title(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_bytes("第一行\r\n第二行".encode("utf-8"))

    loaded = load_document(path)

    assert loaded.text == "第一行\n第二行"
    assert loaded.document.source == "notes.txt"
    assert loaded.document.mime_type == "text/plain"
    assert loaded.document.title == "notes"


def test_markdown_title_ignores_h2_and_fenced_h1(tmp_path: Path) -> None:
    path = tmp_path / "guide.md"
    path.write_text(
        "```markdown\n# not a document title\n```\n## Section\n# Real title\n",
        encoding="utf-8",
    )

    loaded = load_document(path)

    assert loaded.document.title == "Real title"


def test_utf8_bom_is_removed(tmp_path: Path) -> None:
    path = tmp_path / "bom.md"
    path.write_bytes(b"\xef\xbb\xbf# Title\nBody")

    loaded = load_document(path)

    assert loaded.text == "# Title\nBody"
    assert loaded.document.title == "Title"


def test_empty_document_is_valid(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    loaded = load_document(path)

    assert loaded.text == ""
    assert loaded.document.char_count == 0
    assert loaded.document.title == "empty"
    assert loaded.document.metadata["line_count"] == 0


def test_repeated_load_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "repeat.md"
    path.write_text("# Stable\nSame content", encoding="utf-8")

    first = load_document(path)
    second = load_document(path)

    assert first.text == second.text
    assert first.document.document_id == second.document.document_id
    assert first.document.source == second.document.source
    assert first.document.sha256 == second.document.sha256
    assert first.document.char_count == second.document.char_count


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="unsupported document extension"):
        load_document(path)


def test_invalid_utf8_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(DocumentLoadError, match="not valid UTF-8"):
        load_document(path)


def test_directory_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DocumentLoadError, match="not a file"):
        load_document(tmp_path)


def test_document_outside_source_root_is_rejected(tmp_path: Path) -> None:
    corpus_root = tmp_path / "corpus"
    corpus_root.mkdir()
    path = tmp_path / "outside.txt"
    path.write_text("outside", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="outside source root"):
        load_document(path, source_root=corpus_root)
