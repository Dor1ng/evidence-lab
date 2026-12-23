"""Concurrency smoke tests for SQLite/Chroma under the task-06 request model."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion import IngestService
from app.metadata_store import MetadataStore
from app.vector_store import VectorStore

pytestmark = pytest.mark.integration


class FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0]


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "metadata.db",
        chroma_path=tmp_path / "data" / "chroma",
        corpus_path=tmp_path / "data" / "corpus",
        import_staging_dir=tmp_path / "data" / "staging",
        chunk_size_chars=100,
        chunk_overlap_chars=20,
        retrieval_index_mode="auto",
        rerank_mode="linear",
    )


def test_concurrent_trace_writes_are_serialized(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    store = MetadataStore(settings.sqlite_path)
    from app.models import RetrievalTrace

    traces = [
        RetrievalTrace(
            trace_id=f"trace_concurrent_{index:04d}",
            query=f"query {index}",
            collection="default",
            latency_ms=float(index),
            errors=[],
        )
        for index in range(120)
    ]
    errors: list[BaseException] = []

    def writer(batch: list[RetrievalTrace]) -> None:
        try:
            for trace in batch:
                store.save_trace(trace)
                assert store.get_trace(trace.trace_id) is not None
        except BaseException as exc:  # pragma: no cover - diagnostics
            errors.append(exc)

    threads = [
        threading.Thread(target=writer, args=(traces[index::8],))
        for index in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors
    assert store.count_traces() == 120
    assert store.get_trace("trace_concurrent_0119") is not None


def test_concurrent_ingest_into_one_collection(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    corpus = settings.corpus_path
    corpus.mkdir(parents=True, exist_ok=True)
    embedder = FakeEmbedder()
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, "default")
    service = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=vector_store,
    )
    errors: list[BaseException] = []
    results: list[str] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        try:
            path = corpus / f"doc-{index}.md"
            path.write_text(
                f"# Doc {index}\nunique_concurrent_{index} 内容 {index}",
                encoding="utf-8",
            )
            response = service.ingest_path(path, source_root=corpus)
            with lock:
                results.append(response.status)
        except BaseException as exc:  # pragma: no cover - diagnostics
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert not errors
    assert sorted(results) == ["ok"] * 8
    assert store.count_active_chunks("default") == 8
    assert vector_store.count() == 8
    documents = store.list_collection_documents("default")
    assert len(documents) == 8
    fts = store.fts_status("default")
    assert fts["fts_exists"] is True
    assert fts["consistent"] is True
