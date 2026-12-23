from pathlib import Path

from app.chunker import chunk_document
from app.loader import load_document
from evals.corpus import CORPUS_PATHS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CORPUS_SOURCES = {
    "README.md",
    "docs/architecture.md",
    "docs/product-requirements.md",
    "docs/retrieval-design.md",
    "docs/evaluation-guide.md",
    "docs/operations-runbook.md",
}


def test_week5_corpus_has_six_expected_documents() -> None:
    sources = {
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in CORPUS_PATHS
    }

    assert sources == EXPECTED_CORPUS_SOURCES


def test_each_corpus_document_parses_into_heading_aware_chunks() -> None:
    for path in CORPUS_PATHS:
        loaded = load_document(path, source_root=PROJECT_ROOT)
        chunked = chunk_document(loaded.document, loaded.text)

        assert loaded.document.title
        assert loaded.document.char_count == len(loaded.text)
        assert loaded.document.char_count > 0
        assert chunked.chunks
        assert chunked.document.chunk_count == len(chunked.chunks)
        assert all(chunk.text for chunk in chunked.chunks)
        assert all(chunk.heading_path for chunk in chunked.chunks)
