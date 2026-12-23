from pathlib import Path

import pytest

from app.chunker import chunk_document
from app.config import Settings
from app.knowledge_bases import (
    list_knowledge_bases,
    preview_knowledge_base,
    validate_collection_name,
)
from app.loader import load_document
from app.metadata_store import MetadataStore
from app.vector_store import VectorStore
from tests.support import chunk_settings as make_settings

pytestmark = pytest.mark.integration


def ingest_file(
    settings: Settings,
    collection: str,
    relative_name: str,
    text: str,
) -> None:
    path = settings.corpus_path / relative_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    loaded = load_document(path, source_root=settings.corpus_path)
    chunked = chunk_document(
        loaded.document,
        loaded.text,
        chunk_size_chars=60,
        chunk_overlap_chars=10,
    )
    vector_store = VectorStore(settings.chroma_path, collection)
    vector_store.upsert_chunks(
        chunked.document,
        chunked.chunks,
        [[1.0, 0.0, 0.0] for _ in chunked.chunks],
    )
    MetadataStore(settings.sqlite_path).save_document_and_chunks(
        chunked.document,
        chunked.chunks,
    )


def test_list_knowledge_bases_includes_empty_default(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)

    summaries = list_knowledge_bases(settings.chroma_path)

    assert [summary.model_dump() for summary in summaries] == [
        {
            "collection": "default",
            "document_count": 0,
            "chunk_count": 0,
        }
    ]


def test_list_and_preview_are_isolated_by_collection(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    ingest_file(
        settings,
        "project-docs",
        "guides/rag.md",
        "# RAG\n" + "证据检索。" * 30,
    )
    ingest_file(
        settings,
        "project-docs",
        "operations.md",
        "# Operations\n" + "运行维护。" * 30,
    )
    ingest_file(
        settings,
        "default",
        "general.txt",
        "通用资料。" * 30,
    )

    summaries = {
        summary.collection: summary
        for summary in list_knowledge_bases(settings.chroma_path)
    }
    project = summaries["project-docs"]

    assert project.document_count == 2
    assert project.chunk_count > 2
    assert summaries["default"].document_count == 1

    preview = preview_knowledge_base(
        settings.chroma_path,
        "project-docs",
        max_chunks_per_document=1,
        max_documents=1,
    )

    assert preview.collection == "project-docs"
    assert preview.document_count == 2
    assert preview.chunk_count == project.chunk_count
    assert len(preview.documents) == 1
    assert preview.documents_truncated == 1
    assert preview.documents[0].source == "guides/rag.md"
    assert len(preview.documents[0].chunks) == 1
    assert preview.documents[0].chunks[0].heading_path


def test_preview_preserves_each_stored_chunk_id(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    ingest_file(settings, "project-docs", "guide.txt", "0123456789" * 12)

    preview = preview_knowledge_base(settings.chroma_path, "project-docs")
    document = preview.documents[0]
    stored = MetadataStore(settings.sqlite_path).list_chunks(document.document_id)

    assert len(document.chunks) == 2
    assert [chunk.chunk_id for chunk in document.chunks] == [
        chunk.chunk_id for chunk in stored[:2]
    ]


def test_preview_unknown_valid_collection_is_empty(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)

    preview = preview_knowledge_base(settings.chroma_path, "missing-kb")

    assert preview.collection == "missing-kb"
    assert preview.document_count == 0
    assert preview.chunk_count == 0
    assert preview.documents == []


@pytest.mark.parametrize(
    "name",
    [
        "",
        "ab",
        "../default",
        "中文知识库",
        "bad name",
        "abc-",
        "abc_",
        "a" * 64,
    ],
)
def test_validate_collection_name_rejects_unsupported_names(name: str) -> None:
    with pytest.raises(ValueError, match="collection name"):
        validate_collection_name(name)
