from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
import sqlite3

import pytest

from app.chunker import chunk_document
from app.config import Settings
from app.ingestion import IngestService
from app.lexical_index import (
    fts5_available,
    fts_match_query,
    fts_table_name,
    index_tokens,
)
from app.loader import load_document
from app.metadata_store import MetadataStore
from app.migration import (
    apply_plan,
    build_plan,
    rollback_mapping,
    verify_mapping,
)
from app.retrieval import RetrievalService
from app.vector_store import VectorStore
from tests.support import collection_settings as make_settings

pytestmark = pytest.mark.integration


class FakeEmbedder:
    def __init__(self) -> None:
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.query_calls.append(query)
        return [1.0, 0.0, 0.0]


def make_service(
    tmp_path: Path,
    *,
    collection: str = "kb-one",
    **overrides: object,
) -> tuple[Settings, FakeEmbedder, MetadataStore, VectorStore, RetrievalService]:
    settings = make_settings(tmp_path, **overrides)
    embedder = FakeEmbedder()
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, collection)
    ingestion = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=vector_store,
    )
    corpus = settings.corpus_path
    corpus.mkdir(parents=True, exist_ok=True)
    return settings, embedder, store, vector_store, RetrievalService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=vector_store,
    )


def ingest_text(
    tmp_path: Path,
    service: IngestService,
    *,
    relative: str,
    text: str,
    source_root: Path,
):
    path = source_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return service.ingest_path(path, source_root=source_root)


def _legacy_document(
    source_root: Path,
    relative: str,
    text: str,
    *,
    created_at: datetime,
):
    path = source_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    loaded = load_document(path, source_root=source_root)
    chunked = chunk_document(
        loaded.document.model_copy(update={"created_at": created_at}),
        loaded.text,
        chunk_size_chars=100,
        chunk_overlap_chars=20,
    )
    return loaded, chunked


# ---------------------------------------------------------------------------
# FTS5 / tokenizer / isolation
# ---------------------------------------------------------------------------


def test_fts5_is_available_and_tables_are_collection_specific() -> None:
    assert fts5_available() is True
    assert fts_table_name("default") != fts_table_name("distributed-systems")
    assert fts_table_name("default").startswith("chunks_fts_")


def test_index_and_query_tokens_are_shared_and_heading_weight_matters() -> None:
    # English plural normalization and CJK n-grams come from one tokenizer.
    assert "retry" in index_tokens("retries")
    assert '"retry"' in (fts_match_query("retries") or "")
    assert fts_match_query("   ") is None


def test_bm25_heading_weight_reorders_heading_match(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    store = MetadataStore(settings.sqlite_path)
    store.ensure_collection("kb")
    docs = []
    for doc_id, source, body, heading in (
        ("doc_heading", "heading.md", "普通说明内容。", ["特殊条款"]),
        ("doc_body", "body.md", "特殊条款只出现在正文。", ["普通章节"]),
    ):
        text = f"# {heading[0]}\n{body}"
        chunks = [
            {
                "chunk_id": f"{doc_id}_c0",
                "document_id": doc_id,
                "ordinal": 0,
                "text": body,
                "heading_path": heading,
                "start_char": 0,
                "end_char": len(body),
                "sha256": "a" * 64,
                "character_count": len(body),
            }
        ]
        from app.models import Chunk, Document

        document = Document(
            document_id=doc_id,
            source=source,
            sha256="a" * 64,
            mime_type="text/markdown",
            title=heading[0],
            char_count=len(text),
            chunk_count=1,
        )
        chunk = Chunk(**chunks[0])
        store.save_document_and_chunks(document, [chunk])
        docs.append((document, chunk))
    store.replace_collection_mapping(
        "kb",
        [
            {
                "document_id": document.document_id,
                "logical_path": document.source,
                "version": 1,
                "is_active": True,
                "chunks": [chunk],
            }
            for document, chunk in docs
        ],
    )

    heading_first = store.fts_search(
        "kb", "特殊条款", limit=5, heading_weight=1.0
    )
    body_first = store.fts_search(
        "kb", "特殊条款", limit=5, heading_weight=0.0
    )

    assert heading_first[0].chunk_id == "doc_heading_c0"
    assert body_first[0].chunk_id == "doc_body_c0"
    assert all(match.score >= 0 for match in heading_first)


# ---------------------------------------------------------------------------
# Ingestion / scoped retrieval / fallback
# ---------------------------------------------------------------------------


def test_ingest_creates_mapping_and_fts(tmp_path: Path) -> None:
    settings, embedder, store, vector_store, _ = make_service(tmp_path)
    ingestion = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=vector_store,
    )
    response = ingest_text(
        tmp_path,
        ingestion,
        relative="guides/rag.md",
        text="# RAG\n检索证据必须能够追溯。",
        source_root=settings.corpus_path,
    )

    assert response.status == "ok"
    assert response.logical_path == "guides/rag.md"
    assert response.version == 1
    assert store.count_active_documents("kb-one") == 1
    assert store.count_active_chunks("kb-one") == response.chunks
    status = store.fts_status("kb-one")
    assert status["consistent"] is True
    assert status["fts_rows"] == response.chunks
    # Chroma has the active flag used by the scoped vector prefilter.
    raw = vector_store.collection.get(include=["metadatas"])
    assert all(metadata["active"] is True for metadata in raw["metadatas"])


def test_bilingual_fts_ranks_distinct_concepts_and_preserves_query(tmp_path):
    settings, embedder, store, vectors, retrieval = make_service(
        tmp_path, retrieval_index_mode="fts", fts_ranking_mode="bilingual",
        rerank_vector_weight=0, rerank_lexical_weight=1,
    )
    ingestion = IngestService(
        settings=settings, embedder=embedder, metadata_store=store, vector_store=vectors,
    )
    for name, text in [
        ("one", "Search retrieval search retrieval."),
        ("both", "Image retrieval is enabled."),
    ]:
        ingest_text(
            tmp_path, ingestion, relative=f"{name}.md",
            text=text, source_root=settings.corpus_path,
        )
    trace = retrieval.retrieve("图片检索")
    assert trace.query == "图片检索"
    assert trace.config["lexical_backend"] == "fts5_bm25+bilingual"
    assert "image" in trace.config["lexical_query"]
    assert "Image retrieval" in trace.candidate_hits[0].chunk.text
    assert not trace.errors


def test_fts_path_never_loads_all_chunks_or_all_chroma_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings, embedder, store, vector_store, retrieval = make_service(
        tmp_path,
        retrieval_index_mode="fts",
    )
    ingestion = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=vector_store,
    )
    for index in range(3):
        ingest_text(
            tmp_path,
            ingestion,
            relative=f"doc{index}.md",
            text=f"# Doc {index}\n特殊条款证据编号 {index}。",
            source_root=settings.corpus_path,
        )

    def forbidden(*args: object, **kwargs: object):
        raise AssertionError("FTS path must not perform a full chunk/Chroma ID scan")

    monkeypatch.setattr(store, "list_chunks_with_documents", forbidden)
    monkeypatch.setattr(vector_store, "list_chunk_ids", forbidden)

    trace = retrieval.retrieve("特殊条款")

    assert trace.candidate_hits
    assert trace.config["lexical_backend"] == "fts5_bm25+coverage"
    assert trace.config["collection_mapping_used"] is True
    assert trace.config["candidate_metadata_batch"] is True
    assert trace.config["vector_active_filter"] == "metadata_active"
    assert trace.config["lexical_candidates"] >= 1
    assert trace.errors == []


def test_auto_falls_back_to_legacy_when_collection_not_migrated(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, "legacy-kb")

    loaded, chunked = _legacy_document(
        settings.corpus_path,
        "a.md",
        "# A\n旧的全库扫描仍然可用。",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    store.save_document_and_chunks(chunked.document, chunked.chunks)
    vector_store.upsert_chunks(
        chunked.document,
        chunked.chunks,
        [[1.0, 0.0, 0.0] for _ in chunked.chunks],
    )

    retrieval = RetrievalService(
        settings=settings,
        embedder=FakeEmbedder(),
        metadata_store=store,
        vector_store=vector_store,
    )
    trace = retrieval.retrieve("全库扫描")

    assert trace.config["lexical_backend"] == "legacy_coverage"
    assert trace.config["collection_mapping_used"] is False
    assert trace.config["backend_fallback_reason"] == "collection_not_migrated"
    assert trace.config["vector_active_filter"] is None


def test_explicit_fts_requires_migrated_collection(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, retrieval_index_mode="fts")
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, "legacy-kb")
    loaded, chunked = _legacy_document(
        settings.corpus_path,
        "a.md",
        "内容。",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    del loaded
    store.save_document_and_chunks(chunked.document, chunked.chunks)
    retrieval = RetrievalService(
        settings=settings,
        embedder=FakeEmbedder(),
        metadata_store=store,
        vector_store=vector_store,
    )
    with pytest.raises(RuntimeError, match="migrated collection mapping"):
        retrieval.retrieve("内容")


def test_fts_and_vector_candidates_are_isolated_by_collection(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    store = MetadataStore(settings.sqlite_path)
    other = VectorStore(settings.chroma_path, "kb-other")
    ingestion_other = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=other,
    )
    ingest_text(
        tmp_path,
        ingestion_other,
        relative="other.md",
        text="# Other\n独有词银河只在另一个知识库。",
        source_root=settings.corpus_path,
    )
    selected = VectorStore(settings.chroma_path, "kb-selected")
    ingestion_selected = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=selected,
    )
    ingest_text(
        tmp_path,
        ingestion_selected,
        relative="selected.md",
        text="# Selected\n普通说明只在本知识库。",
        source_root=settings.corpus_path,
    )
    retrieval = RetrievalService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=selected,
    )

    trace = retrieval.retrieve("独有词银河")
    chunk_ids = {hit.chunk.chunk_id for hit in trace.raw_candidates}
    sources = {hit.metadata["source"] for hit in trace.raw_candidates}

    assert "other.md" not in sources
    assert trace.config["lexical_candidates"] == 0
    assert all("other" not in chunk_id for chunk_id in chunk_ids)


def test_same_chunk_can_be_shared_by_two_collections(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    store = MetadataStore(settings.sqlite_path)
    stores = {
        name: VectorStore(settings.chroma_path, name)
        for name in ("kb-a", "kb-b")
    }
    for name, vector_store in stores.items():
        ingestion = IngestService(
            settings=settings,
            embedder=embedder,
            metadata_store=store,
            vector_store=vector_store,
        )
        response = ingest_text(
            tmp_path,
            ingestion,
            relative="shared.md",
            text="# Shared\n共享片段同时服务于两个知识库。",
            source_root=settings.corpus_path,
        )
        assert response.status == "ok"
    assert store.count_active_documents("kb-a") == 1
    assert store.count_active_documents("kb-b") == 1
    assert store.count_active_chunks("kb-a") == store.count_active_chunks("kb-b")
    shared = store.list_collection_chunks("kb-a", active_only=True)[0]
    assert store.chunk_reference_report(shared.chunk_id)["active_collections"] == [
        "kb-a",
        "kb-b",
    ]
    assert store.fts_search("kb-a", "共享片段", limit=5)
    assert store.fts_search("kb-b", "共享片段", limit=5)


def test_version_update_excludes_old_chunk_from_fts_and_retrieval(
    tmp_path: Path,
) -> None:
    settings, embedder, store, vector_store, retrieval = make_service(
        tmp_path,
        retrieval_index_mode="fts",
    )
    ingestion = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=vector_store,
    )
    first = ingest_text(
        tmp_path,
        ingestion,
        relative="guide.md",
        text="# Guide\n旧条款只存在于第一版文档。",
        source_root=settings.corpus_path,
    )
    old_chunk_ids = {
        chunk.chunk_id
        for chunk in store.list_chunks(first.document_id)
    }
    second = ingest_text(
        tmp_path,
        ingestion,
        relative="guide.md",
        text="# Guide\n新版内容已经替换旧的描述。",
        source_root=settings.corpus_path,
    )

    assert first.status == "ok"
    assert second.status == "updated"
    assert second.version == 2
    assert second.previous_document_id == first.document_id
    assert store.fts_status("kb-one")["consistent"] is True
    assert store.fts_search("kb-one", "旧条款", limit=5) == []
    trace = retrieval.retrieve("旧条款")
    all_ids = {
        hit.chunk.chunk_id
        for hit in [
            *trace.raw_candidates,
            *trace.reranked_hits,
            *trace.candidate_hits,
            *trace.selected_hits,
        ]
    }
    assert old_chunk_ids.isdisjoint(all_ids)
    assert trace.config["lexical_candidates"] == 0
    # Old mapping survives as inactive history, so citations remain locatable.
    old_rows = store.list_chunk_collections(next(iter(old_chunk_ids)))
    assert old_rows and old_rows[0]["is_active"] == 0
    trace_row = store.get_collection_chunk(
        "kb-one",
        next(iter(old_chunk_ids)),
        active_only=False,
    )
    assert trace_row is not None


# ---------------------------------------------------------------------------
# Migration / rollback / integrity
# ---------------------------------------------------------------------------


def test_migration_plan_apply_verify_rollback_and_idempotence(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, "legacy-kb")
    old_loaded, old_chunked = _legacy_document(
        settings.corpus_path,
        "guide.md",
        "# Guide\n旧版本内容。",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    new_loaded, new_chunked = _legacy_document(
        settings.corpus_path,
        "guide.md",
        "# Guide\n新版本内容包含更多信息。",
        created_at=datetime(2026, 1, 2, tzinfo=UTC),
    )
    other_loaded, other_chunked = _legacy_document(
        settings.corpus_path,
        "other.md",
        "# Other\n另一个文档。",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    for chunked in (old_chunked, new_chunked, other_chunked):
        store.save_document_and_chunks(chunked.document, chunked.chunks)
        vector_store.upsert_chunks(
            chunked.document,
            chunked.chunks,
            [[1.0, 0.0, 0.0] for _ in chunked.chunks],
        )
    del old_loaded, new_loaded, other_loaded

    assert store.has_collection("legacy-kb") is False
    plan = build_plan(settings.chroma_path, store)
    plan_by_name = {item.collection: item for item in plan}
    entries = plan_by_name["legacy-kb"].documents
    by_path = {}
    for entry in entries:
        by_path.setdefault(entry["logical_path"], []).append(entry)
    assert len(by_path["guide.md"]) == 2
    assert [item["is_active"] for item in by_path["guide.md"]] == [False, True]
    assert by_path["guide.md"][1]["document_id"] == new_chunked.document.document_id

    applied = apply_plan(settings.chroma_path, store, plan)
    assert applied
    verification = verify_mapping(settings.chroma_path, store)
    assert verification["ok"] is True
    assert store.has_collection("legacy-kb") is True
    assert store.count_active_documents("legacy-kb") == 2
    assert store.count_active_chunks("legacy-kb") == (
        len(new_chunked.chunks) + len(other_chunked.chunks)
    )
    assert store.fts_status("legacy-kb")["consistent"] is True
    active_ids = {
        chunk.chunk_id
        for chunk in store.list_collection_chunks(
            "legacy-kb", active_only=True
        )
    }
    assert old_chunked.chunks[0].chunk_id not in active_ids
    assert new_chunked.chunks[0].chunk_id in active_ids
    # Full text reconstructed even though legacy rows never stored it.
    content = store.get_document_content(new_chunked.document.document_id)
    assert content is not None and "新版本内容" in content
    # All legacy Chroma members remain mapped (old version is inactive).
    all_mapped = store.list_collection_chunks("legacy-kb", active_only=False)
    assert {chunk.chunk_id for chunk in all_mapped} == {
        chunk.chunk_id
        for chunk in [
            *old_chunked.chunks,
            *new_chunked.chunks,
            *other_chunked.chunks,
        ]
    }
    # Idempotent second backfill keeps the same plan/verification.
    second = apply_plan(settings.chroma_path, store, plan)
    assert second
    assert verify_mapping(settings.chroma_path, store)["ok"] is True
    assert store.count_active_documents("legacy-kb") == 2

    rollback = rollback_mapping(settings.chroma_path, store)
    assert rollback["collections"]
    assert store.has_collection("legacy-kb") is False
    raw = vector_store.collection.get(include=["metadatas"])
    assert all(meta["active"] is True for meta in raw["metadatas"])
    # Re-apply after rollback is supported and restores the same state.
    apply_plan(settings.chroma_path, store, plan)
    assert verify_mapping(settings.chroma_path, store)["ok"] is True


def test_read_only_database_path_with_fragment_character(tmp_path: Path) -> None:
    path = tmp_path / "metadata #1.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE documents (id INTEGER)")
        connection.execute("INSERT INTO documents VALUES (1)")
    assert MetadataStore(path, read_only=True).count_documents() == 1


def test_read_only_inventory_does_not_create_mapping_tables(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, "legacy-kb")
    _loaded, chunked = _legacy_document(
        settings.corpus_path,
        "a.md",
        "旧库内容。",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    store.save_document_and_chunks(chunked.document, chunked.chunks)
    vector_store.upsert_chunks(
        chunked.document,
        chunked.chunks,
        [[1.0, 0.0, 0.0] for _ in chunked.chunks],
    )
    db_path = settings.sqlite_path
    # Simulate a pre-task-04 database: drop the new mapping tables.
    with sqlite3.connect(db_path) as connection:
        for table in (
            "collection_chunks",
            "collection_documents",
            "collections",
            "document_contents",
            "import_job_files",
            "import_jobs",
        ):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
    with sqlite3.connect(db_path) as connection:
        tables_before = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    read_only = MetadataStore(db_path, read_only=True)
    plans = build_plan(settings.chroma_path, read_only)
    assert plans
    with sqlite3.connect(db_path) as connection:
        tables_after = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert tables_before == tables_after
