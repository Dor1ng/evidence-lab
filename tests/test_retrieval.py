from pathlib import Path

import pytest

from app.config import Settings
from app.metadata_store import MetadataStore
from app.models import Chunk, Document, RetrievalHit
from app.retrieval import (
    RetrievalService,
    _Candidate,
    _diversify_by_source,
    _select_context,
)
from app.vector_store import VectorStore

pytestmark = pytest.mark.integration


class FakeEmbedder:
    def __init__(self, query_embedding: list[float]) -> None:
        self.query_embedding = query_embedding
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return self.query_embedding


def make_settings(tmp_path: Path) -> Settings:
    return make_settings_with_overrides(tmp_path)


def make_settings_with_overrides(
    tmp_path: Path,
    *,
    candidate_pool_size: int | None = None,
    rerank_mode: str = "linear",
    lexical_recall_enabled: bool = True,
    context_dedup_enabled: bool = False,
) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "metadata.db",
        chroma_path=tmp_path / "data" / "chroma",
        corpus_path=tmp_path / "data" / "corpus",
        top_k=5,
        candidate_pool_size=candidate_pool_size,
        context_k=3,
        rerank_mode=rerank_mode,
        lexical_recall_enabled=lexical_recall_enabled,
        context_dedup_enabled=context_dedup_enabled,
    )


def make_records(
    count: int = 5,
    texts: list[str] | None = None,
) -> tuple[Document, list[Chunk]]:
    chunks = []
    char_count = 0
    for index in range(count):
        text = (
            texts[index]
            if texts is not None
            else f"第 {index + 1} 条证据。"
        )
        start_char = char_count
        end_char = start_char + len(text)
        chunks.append(
            Chunk(
                chunk_id=f"chunk-{index + 1}",
                document_id="doc-1",
                ordinal=index,
                text=text,
                heading_path=["证据"],
                start_char=start_char,
                end_char=end_char,
                sha256=f"{index + 1:064x}"[-64:],
                character_count=len(text),
            )
        )
        char_count = end_char

    document = Document(
        document_id="doc-1",
        source="guide.md",
        sha256="a" * 64,
        mime_type="text/markdown",
        title="证据指南",
        char_count=char_count,
        chunk_count=len(chunks),
    )
    return document, chunks


def make_service(
    tmp_path: Path,
    *,
    count: int = 5,
    candidate_pool_size: int | None = None,
    rerank_mode: str = "linear",
    texts: list[str] | None = None,
    lexical_recall_enabled: bool = True,
) -> tuple[RetrievalService, MetadataStore]:
    settings = make_settings_with_overrides(
        tmp_path,
        candidate_pool_size=candidate_pool_size,
        rerank_mode=rerank_mode,
        lexical_recall_enabled=lexical_recall_enabled,
    )
    metadata_store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path)
    document, chunks = make_records(count, texts=texts)
    metadata_store.save_document_and_chunks(document, chunks)
    vector_store.upsert_chunks(
        document,
        chunks,
        [
            [1.0 - index * 0.1, index * 0.01, 0.0]
            for index in range(len(chunks))
        ],
    )
    return (
        RetrievalService(
            settings=settings,
            embedder=FakeEmbedder([1.0, 0.0, 0.0]),
            metadata_store=metadata_store,
            vector_store=vector_store,
        ),
        metadata_store,
    )


def test_retrieve_limits_candidates_and_selected_context(
    tmp_path: Path,
) -> None:
    service, metadata_store = make_service(tmp_path)

    trace = service.retrieve("第一条证据是什么？")

    assert len(trace.candidate_hits) == 5
    assert len(trace.selected_hits) == 3
    assert trace.selected_hits == trace.candidate_hits[:3]
    assert [hit.rank for hit in trace.candidate_hits] == [1, 2, 3, 4, 5]
    assert trace.candidate_hits[0].chunk.chunk_id == "chunk-1"
    assert trace.candidate_hits[0].score > trace.candidate_hits[1].score
    assert trace.config["top_k"] == 5
    assert trace.config["context_k"] == 3
    assert trace.config["candidate_pool_size"] == 5
    assert trace.config["rerank_mode"] == "linear"
    assert trace.config["rerank_vector_weight"] == 0.5
    assert trace.config["rerank_lexical_weight"] == 0.5
    assert trace.config["rrf_k"] == 60
    assert len(trace.raw_candidates) == 5
    assert len(trace.reranked_hits) == 5
    assert "evidence" in str(
        trace.config["query_expansion"]
    ).casefold()

    stored = metadata_store.get_trace(trace.trace_id)
    assert stored == trace
    assert metadata_store.count_traces() == 1


def test_retrieve_records_candidate_pool_separately_from_returned_hits(
    tmp_path: Path,
) -> None:
    service, _ = make_service(tmp_path, count=30)

    trace = service.retrieve("第一条证据是什么？")

    assert trace.config["candidate_pool_size"] == 20
    assert len(trace.raw_candidates) == 20
    assert len(trace.reranked_hits) == 20
    assert len(trace.candidate_hits) == 5
    assert len(trace.selected_hits) == 3


def test_retrieve_uses_configured_candidate_pool_size(
    tmp_path: Path,
) -> None:
    service, _ = make_service(
        tmp_path,
        count=30,
        candidate_pool_size=12,
    )

    trace = service.retrieve("第一条证据是什么？")

    assert trace.config["candidate_pool_size"] == 12
    assert len(trace.raw_candidates) == 12
    assert len(trace.reranked_hits) == 12


def test_retrieve_supports_rrf_and_records_ranks(
    tmp_path: Path,
) -> None:
    service, _ = make_service(tmp_path, count=30, rerank_mode="rrf")

    trace = service.retrieve("第一条证据是什么？")

    assert trace.config["rerank_mode"] == "rrf"
    assert len(trace.reranked_hits) == 20
    assert all(
        "vector_rank" in hit.metadata
        and "lexical_rank" in hit.metadata
        for hit in trace.reranked_hits
    )
    for hit in trace.reranked_hits:
        fallback_rank = len(trace.reranked_hits) + 1
        vector_rank = hit.metadata["vector_rank"] or fallback_rank
        lexical_rank = hit.metadata["lexical_rank"] or fallback_rank
        expected_score = (
            1 / (60 + vector_rank)
            + 1 / (60 + lexical_rank)
        )
        assert hit.score == pytest.approx(expected_score)


def test_retrieve_with_empty_collection_records_trace(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    metadata_store = MetadataStore(settings.sqlite_path)
    service = RetrievalService(
        settings=settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        metadata_store=metadata_store,
        vector_store=VectorStore(settings.chroma_path),
    )

    trace = service.retrieve("没有资料的问题")

    assert trace.candidate_hits == []
    assert trace.raw_candidates == []
    assert trace.reranked_hits == []
    assert trace.selected_hits == []
    assert trace.errors == []
    assert trace.config["candidate_pool_size"] == 0
    assert metadata_store.get_trace(trace.trace_id) == trace


def test_retrieve_rejects_empty_query(tmp_path: Path) -> None:
    service, _ = make_service(tmp_path, count=1)

    with pytest.raises(ValueError, match="must not be empty"):
        service.retrieve("   ")


def test_lexical_recall_recovers_candidate_outside_vector_pool(
    tmp_path: Path,
) -> None:
    texts = [
        "普通说明一。",
        "普通说明二。",
        "普通说明三。",
        "普通说明四。",
        "特殊条款只出现在最后一段。",
    ]
    service, _ = make_service(
        tmp_path,
        count=len(texts),
        candidate_pool_size=2,
        texts=texts,
    )

    trace = service.retrieve("特殊条款")

    raw_ids = [hit.chunk.chunk_id for hit in trace.raw_candidates]
    assert "chunk-5" in raw_ids
    lexical_only = next(
        hit for hit in trace.raw_candidates if hit.chunk.chunk_id == "chunk-5"
    )
    assert lexical_only.metadata["vector_rank"] is None
    assert lexical_only.metadata["lexical_rank"] == 1
    assert trace.config["vector_candidates"] == 2
    assert trace.config["lexical_candidates"] == 1


def test_disabling_lexical_recall_keeps_vector_only_candidates(
    tmp_path: Path,
) -> None:
    texts = [
        "普通说明一。",
        "普通说明二。",
        "普通说明三。",
        "普通说明四。",
        "特殊条款只出现在最后一段。",
    ]
    service, _ = make_service(
        tmp_path,
        count=len(texts),
        candidate_pool_size=2,
        texts=texts,
        lexical_recall_enabled=False,
    )

    trace = service.retrieve("特殊条款")

    assert len(trace.raw_candidates) == 2
    assert all(
        hit.metadata["candidate_sources"] == ["vector"]
        for hit in trace.raw_candidates
    )


def test_lexical_recall_is_limited_to_selected_collection(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    metadata_store = MetadataStore(settings.sqlite_path)
    document, chunks = make_records(count=1, texts=["普通说明。"])
    metadata_store.save_document_and_chunks(document, chunks)
    selected_store = VectorStore(
        settings.chroma_path,
        collection_name="selected-kb",
    )
    selected_store.upsert_chunks(
        document,
        chunks,
        [[1.0, 0.0, 0.0]],
    )

    other_text = "特殊条款只存在于另一个知识库。"
    other_chunk = chunks[0].model_copy(
        update={
            "chunk_id": "chunk-other",
            "document_id": "doc-other",
            "text": other_text,
            "start_char": 0,
            "end_char": len(other_text),
            "sha256": "b" * 64,
            "character_count": len(other_text),
        }
    )
    other_document = document.model_copy(
        update={
            "document_id": "doc-other",
            "source": "other.md",
            "sha256": "b" * 64,
            "char_count": len(other_text),
            "chunk_count": 1,
        }
    )
    metadata_store.save_document_and_chunks(other_document, [other_chunk])
    VectorStore(
        settings.chroma_path,
        collection_name="other-kb",
    ).upsert_chunks(
        other_document,
        [other_chunk],
        [[0.0, 1.0, 0.0]],
    )
    service = RetrievalService(
        settings=settings,
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        metadata_store=metadata_store,
        vector_store=selected_store,
    )

    trace = service.retrieve("特殊条款")

    candidate_ids = {
        hit.chunk.chunk_id for hit in trace.reranked_hits
    }
    assert "chunk-other" not in candidate_ids
    assert trace.config["lexical_candidates"] == 0


def test_context_dedup_removes_normalized_duplicate_text() -> None:
    document, chunks = make_records(
        count=3,
        texts=["Same evidence.", " same   evidence. ", "Different."],
    )
    hits = [
        RetrievalHit(
            chunk=chunk,
            score=1.0 - index * 0.1,
            rank=index + 1,
            metadata={"source": document.source},
        )
        for index, chunk in enumerate(chunks)
    ]

    selected = _select_context(hits, 2, deduplicate=True)

    assert [hit.chunk.chunk_id for hit in selected] == ["chunk-1", "chunk-3"]


def test_source_diversity_penalty_promotes_a_second_source() -> None:
    document, chunks = make_records(
        count=3,
        texts=["First.", "Second.", "Third."],
    )
    other_document = document.model_copy(
        update={
            "document_id": "doc-2",
            "source": "other.md",
        }
    )
    documents = [document, document, other_document]
    candidates = [
        _Candidate(
            chunk=chunk,
            document=docs,
            vector_score=1.0 - index * 0.01,
            vector_rank=index + 1,
            lexical_score=0.0,
            lexical_rank=None,
        )
        for index, (chunk, docs) in enumerate(zip(chunks, documents))
    ]
    scored = [
        (candidates[0], 1.0),
        (candidates[1], 0.99),
        (candidates[2], 0.98),
    ]

    diversified = _diversify_by_source(scored, penalty=0.05)

    assert [candidate.document.source for candidate, _ in diversified] == [
        "guide.md",
        "other.md",
        "guide.md",
    ]
