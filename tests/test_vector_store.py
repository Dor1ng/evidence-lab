from hashlib import sha256
from pathlib import Path

import pytest

from app.chunker import chunk_document
from app.models import Document
from app.vector_store import VectorStore

pytestmark = pytest.mark.integration


def make_document_and_chunks() -> tuple[Document, list]:
    text = "# 标题\n第一段证据。\n第二段证据。"
    content_sha256 = sha256(text.encode("utf-8")).hexdigest()
    document = Document(
        document_id="doc_" + content_sha256,
        source="guide.md",
        sha256=content_sha256,
        mime_type="text/markdown",
        title="标题",
        char_count=len(text),
    )
    result = chunk_document(
        document,
        text,
        chunk_size_chars=20,
        chunk_overlap_chars=5,
    )
    return result.document, result.chunks


def test_vector_store_upsert_is_idempotent(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "chroma")
    document, chunks = make_document_and_chunks()
    embeddings = [[1.0, 0.0, 0.0] for _ in chunks]

    store.upsert_chunks(document, chunks, embeddings)
    store.upsert_chunks(document, chunks, embeddings)

    assert store.count() == len(chunks)
    assert store.contains_chunk_ids([chunk.chunk_id for chunk in chunks])
    assert store.list_chunk_ids() == {
        chunk.chunk_id for chunk in chunks
    }


def test_vector_store_persists_across_instances(tmp_path: Path) -> None:
    chroma_path = tmp_path / "chroma"
    document, chunks = make_document_and_chunks()
    embeddings = [[0.0, 1.0, 0.0] for _ in chunks]
    VectorStore(chroma_path).upsert_chunks(document, chunks, embeddings)

    reopened = VectorStore(chroma_path)

    assert reopened.count() == len(chunks)
    assert reopened.contains_chunk_ids(
        [chunk.chunk_id for chunk in chunks]
    )


def test_vector_store_rejects_embedding_count_mismatch(
    tmp_path: Path,
) -> None:
    store = VectorStore(tmp_path / "chroma")
    document, chunks = make_document_and_chunks()

    with pytest.raises(ValueError, match="equal length"):
        store.upsert_chunks(document, chunks, [])


def test_vector_store_search_orders_by_cosine_similarity(
    tmp_path: Path,
) -> None:
    store = VectorStore(tmp_path / "chroma")
    document, [base_chunk] = make_document_and_chunks()
    chunks = []
    start_char = 0
    for index in range(3):
        text = f"第{index + 1}条证据"
        end_char = start_char + len(text)
        chunks.append(
            base_chunk.model_copy(
                update={
                    "chunk_id": f"chunk-{index + 1}",
                    "ordinal": index,
                    "text": text,
                    "start_char": start_char,
                    "end_char": end_char,
                    "character_count": len(text),
                }
            )
        )
        start_char = end_char
    document = document.model_copy(
        update={
            "char_count": start_char,
            "chunk_count": len(chunks),
        }
    )
    store.upsert_chunks(
        document,
        chunks,
        [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0]],
    )

    matches = store.search([1.0, 0.0, 0.0], top_k=2)

    assert len(matches) == min(2, len(chunks))
    assert matches[0].chunk_id == chunks[0].chunk_id
    assert matches[0].score > matches[1].score
