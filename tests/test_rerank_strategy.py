from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from app.answer import INSUFFICIENT_EVIDENCE_ANSWER, AnswerService
from app.config import Settings
from app.llm import LLMCompletion
from app.metadata_store import MetadataStore
from app.models import Chunk, Document
from app.retrieval import RetrievalService
from app.vector_store import VectorStore
from tests.support import QueryEmbedder

pytestmark = pytest.mark.integration


class FakeScorer:
    def __init__(
        self,
        *,
        mapping: dict[str, float] | None = None,
        error: Exception | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.mapping = mapping or {}
        self.error = error
        self.calls: list[tuple[str, list[str]]] = []
        self._metadata = metadata or {
            "model": "fake/reranker",
            "model_version": "rev-1",
            "max_length": 128,
            "batch_size": 8,
            "device": "cpu",
            "loaded": True,
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        if self.error is not None:
            raise self.error
        return [float(self.mapping.get(passage, 0.0)) for passage in passages]


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "sqlite_path": tmp_path / "data" / "metadata.db",
        "chroma_path": tmp_path / "data" / "chroma",
        "corpus_path": tmp_path / "data" / "corpus",
        "top_k": 5,
        "context_k": 3,
        "candidate_pool_size": 20,
        "rerank_mode": "cross_encoder",
        "rerank_model": "fake/model",
        "rerank_model_revision": "v1",
        "rerank_max_length": 128,
        "rerank_batch_size": 8,
        "rerank_device": "cpu",
        "rerank_local_files_only": True,
        "rerank_fallback": "linear",
        "lexical_recall_enabled": False,
        "source_diversity_penalty": 0.0,
        "context_dedup_enabled": False,
    }
    values.update(overrides)
    return Settings(**values)


def build_service(
    tmp_path: Path,
    entries: list[dict[str, Any]],
    *,
    reranker: FakeScorer | None = None,
    **setting_overrides: Any,
) -> tuple[RetrievalService, MetadataStore, Settings]:
    settings = make_settings(tmp_path, **setting_overrides)
    metadata_store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for index, entry in enumerate(entries):
        entry = {"id": f"chunk-{index + 1}", **entry}
        grouped.setdefault(str(entry.get("source", "guide.md")), []).append(
            entry
        )

    for document_index, (source, group) in enumerate(grouped.items()):
        chunks: list[Chunk] = []
        embeddings: list[list[float]] = []
        offset = 0
        for ordinal, entry in enumerate(group):
            text = str(entry["text"])
            chunk = Chunk(
                chunk_id=str(entry["id"]),
                document_id=f"doc-{document_index}",
                ordinal=ordinal,
                text=text,
                heading_path=["证据"],
                start_char=offset,
                end_char=offset + len(text),
                sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                character_count=len(text),
            )
            chunks.append(chunk)
            embedding = entry.get("embedding")
            if embedding is None:
                embedding = [1.0 - 0.05 * ordinal, 0.01 * ordinal, 0.0]
            embeddings.append(list(embedding))
            offset += len(text)
        document = Document(
            document_id=f"doc-{document_index}",
            source=source,
            sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
            mime_type="text/markdown",
            title=source,
            char_count=offset,
            chunk_count=len(chunks),
        )
        metadata_store.save_document_and_chunks(document, chunks)
        vector_store.upsert_chunks(document, chunks, embeddings)

    service = RetrievalService(
        settings=settings,
        embedder=QueryEmbedder(),
        metadata_store=metadata_store,
        vector_store=vector_store,
        reranker=reranker,
    )
    return service, metadata_store, settings


def test_cross_encoder_orders_candidates_and_records_raw_scores(
    tmp_path: Path,
) -> None:
    entries = [
        {"id": f"chunk-{index}", "text": f"文本{index}"}
        for index in range(1, 6)
    ]
    scorer = FakeScorer(
        mapping={
            "文本1": 0.2,
            "文本2": 0.9,
            "文本3": 0.5,
            "文本4": 0.4,
            "文本5": 0.8,
        }
    )
    service, metadata_store, _ = build_service(
        tmp_path,
        entries,
        reranker=scorer,
        candidate_pool_size=5,
        context_k=3,
    )

    trace = service.retrieve("原问题")

    assert scorer.calls[0][0] == "原问题"
    assert [hit.chunk.chunk_id for hit in trace.reranked_hits] == [
        "chunk-2",
        "chunk-5",
        "chunk-3",
        "chunk-4",
        "chunk-1",
    ]
    assert [hit.score for hit in trace.candidate_hits] == pytest.approx(
        [0.9, 0.8, 0.5, 0.4, 0.2]
    )
    assert [hit.chunk.chunk_id for hit in trace.selected_hits] == [
        "chunk-2",
        "chunk-5",
        "chunk-3",
    ]
    assert trace.config["rerank_mode"] == "cross_encoder"
    assert trace.config["effective_rerank_mode"] == "cross_encoder"
    assert trace.config["rerank_fallback"] is False
    assert trace.config["rerank_scorer"] == scorer.metadata
    assert trace.config["ranking_stages"] == {
        "after_merge": [
            hit.chunk.chunk_id for hit in trace.raw_candidates
        ],
        "after_rerank": [
            "chunk-2",
            "chunk-5",
            "chunk-3",
            "chunk-4",
            "chunk-1",
        ],
        "after_source_penalty": [
            "chunk-2",
            "chunk-5",
            "chunk-3",
            "chunk-4",
            "chunk-1",
        ],
        "after_context_selection": [
            "chunk-2",
            "chunk-5",
            "chunk-3",
        ],
    }
    assert trace.rerank["requested_mode"] == "cross_encoder"
    assert trace.rerank["effective_mode"] == "cross_encoder"
    assert trace.rerank["raw_scores"]["chunk-2"] == pytest.approx(0.9)
    assert trace.rerank["linear_reference"]["after_source_penalty"]
    assert trace.rerank["source_penalty_applied"] is False

    top = trace.reranked_hits[0]
    assert top.retriever == "hybrid-cross_encoder"
    assert top.metadata["rerank_raw_score"] == pytest.approx(0.9)
    assert top.metadata["rerank_score"] == pytest.approx(0.9)
    assert top.metadata["rerank_mode"] == "cross_encoder"
    assert top.metadata["requested_rerank_mode"] == "cross_encoder"
    assert top.metadata["rerank_rank"] == 1
    assert top.metadata["source_penalty_rank"] == 1
    assert top.metadata["linear_score"] is not None
    assert top.metadata["linear_rank"] is not None
    assert metadata_store.get_trace(trace.trace_id) == trace


def test_cross_encoder_ties_are_deterministic_by_vector_then_chunk_id(
    tmp_path: Path,
) -> None:
    entries = [
        {
            "id": f"chunk-{index}",
            "text": f"并列文本{index}",
            "embedding": [1.0, 0.05 * index, 0.0],
        }
        for index in range(1, 6)
    ]
    scorer = FakeScorer(
        mapping={f"并列文本{index}": 0.5 for index in range(1, 6)}
    )
    service, _, _ = build_service(
        tmp_path,
        entries,
        reranker=scorer,
        candidate_pool_size=5,
        context_k=3,
    )

    trace = service.retrieve("并列")

    assert [hit.chunk.chunk_id for hit in trace.candidate_hits] == [
        "chunk-1",
        "chunk-2",
        "chunk-3",
        "chunk-4",
        "chunk-5",
    ]
    assert {hit.score for hit in trace.reranked_hits} == {0.5}


def test_cross_encoder_receives_original_query_and_fixed_pool(
    tmp_path: Path,
) -> None:
    entries = [
        {
            "id": f"chunk-{index}",
            "text": f"候选文本{index}",
            "embedding": [1.0 - 0.01 * index, 0.0, 0.0],
        }
        for index in range(1, 26)
    ]
    scorer = FakeScorer()
    service, _, _ = build_service(
        tmp_path,
        entries,
        reranker=scorer,
        candidate_pool_size=20,
        top_k=5,
        context_k=5,
    )

    trace = service.retrieve("原始 问题")

    assert trace.config["candidate_pool_size"] == 20
    assert len(trace.raw_candidates) == 20
    assert len(trace.reranked_hits) == 20
    assert len(trace.candidate_hits) == 5
    assert len(trace.selected_hits) == 5
    assert len(scorer.calls) == 1
    query, passages = scorer.calls[0]
    assert query == "原始 问题"
    assert len(passages) == 20
    assert passages == [hit.chunk.text for hit in trace.raw_candidates]
    assert trace.config["ranking_stages"]["after_merge"] == [
        hit.chunk.chunk_id for hit in trace.raw_candidates
    ]


def test_cross_encoder_records_source_penalty_stage(
    tmp_path: Path,
) -> None:
    entries = [
        {"id": "a1", "text": "矩阵 A1", "source": "a.md"},
        {"id": "a2", "text": "矩阵 A2", "source": "a.md"},
        {"id": "b1", "text": "矩阵 B1", "source": "b.md"},
        {"id": "b2", "text": "矩阵 B2", "source": "b.md"},
    ]
    scorer = FakeScorer(
        mapping={
            "矩阵 A1": 1.0,
            "矩阵 A2": 0.9,
            "矩阵 B1": 0.8,
            "矩阵 B2": 0.7,
        }
    )
    service, _, _ = build_service(
        tmp_path,
        entries,
        reranker=scorer,
        candidate_pool_size=4,
        context_k=4,
        source_diversity_penalty=0.2,
    )

    trace = service.retrieve("矩阵")

    assert trace.config["ranking_stages"]["after_rerank"] == [
        "a1",
        "a2",
        "b1",
        "b2",
    ]
    assert trace.config["ranking_stages"]["after_source_penalty"] == [
        "a1",
        "b1",
        "a2",
        "b2",
    ]
    assert trace.rerank["source_penalty_applied"] is True
    by_id = {hit.chunk.chunk_id: hit for hit in trace.reranked_hits}
    assert by_id["a2"].metadata["rerank_rank"] == 2
    assert by_id["a2"].metadata["source_penalty_rank"] == 3
    assert by_id["b1"].metadata["rerank_rank"] == 3
    assert by_id["b1"].metadata["source_penalty_rank"] == 2
    assert [
        hit.chunk.chunk_id for hit in trace.selected_hits
    ] == ["a1", "b1", "a2", "b2"]


def test_empty_candidates_skip_cross_encoder_and_record_empty_stages(
    tmp_path: Path,
) -> None:
    scorer = FakeScorer(error=AssertionError("scorer must not be called"))
    service, _, _ = build_service(
        tmp_path,
        [],
        reranker=scorer,
        rerank_mode="cross_encoder",
    )

    trace = service.retrieve("空库")

    assert trace.candidate_hits == []
    assert trace.reranked_hits == []
    assert trace.selected_hits == []
    assert trace.errors == []
    assert scorer.calls == []
    assert trace.config["rerank_mode"] == "cross_encoder"
    assert trace.config["effective_rerank_mode"] == "none"
    assert trace.config["rerank_fallback"] is False
    assert trace.config["rerank_scorer"] is None
    assert trace.rerank["requested_mode"] == "cross_encoder"
    assert trace.rerank["effective_mode"] == "none"
    assert trace.rerank["skipped_reason"] == "empty_candidates"
    assert trace.config["ranking_stages"] == {
        "after_merge": [],
        "after_rerank": [],
        "after_source_penalty": [],
        "after_context_selection": [],
    }


def test_cross_encoder_failure_falls_back_to_linear_and_marks_effective_mode(
    tmp_path: Path,
) -> None:
    entries = [
        {"id": f"chunk-{index}", "text": f"回退文本{index}"}
        for index in range(1, 5)
    ]
    failing = FakeScorer(error=RuntimeError("model missing"))
    ce_service, _, _ = build_service(
        tmp_path / "ce",
        entries,
        reranker=failing,
        candidate_pool_size=4,
        context_k=4,
    )
    linear_service, _, _ = build_service(
        tmp_path / "linear",
        entries,
        rerank_mode="linear",
        candidate_pool_size=4,
        context_k=4,
    )

    ce_trace = ce_service.retrieve("回退")
    linear_trace = linear_service.retrieve("回退")

    assert ce_trace.config["rerank_mode"] == "cross_encoder"
    assert ce_trace.config["effective_rerank_mode"] == "linear"
    assert ce_trace.config["rerank_fallback"] is True
    assert "model missing" in str(
        ce_trace.config["rerank_fallback_reason"]
    )
    assert ce_trace.config["rerank_scorer"]["loaded"] is False
    assert ce_trace.config["rerank_scorer"]["error"]
    assert ce_trace.config["rerank_scorer"]["model"] == "fake/reranker"
    assert ce_trace.config["rerank_scorer"]["model_version"] == "rev-1"
    assert ce_trace.rerank["fallback"] is True
    assert ce_trace.errors == []
    assert [
        hit.chunk.chunk_id for hit in ce_trace.candidate_hits
    ] == [hit.chunk.chunk_id for hit in linear_trace.candidate_hits]
    assert [hit.score for hit in ce_trace.candidate_hits] == pytest.approx(
        [hit.score for hit in linear_trace.candidate_hits]
    )
    assert ce_trace.config["ranking_stages"]["after_rerank"] == (
        linear_trace.config["ranking_stages"]["after_rerank"]
    )
    assert ce_trace.config["ranking_stages"]["after_source_penalty"] == (
        linear_trace.config["ranking_stages"]["after_source_penalty"]
    )
    top = ce_trace.candidate_hits[0]
    assert top.retriever == "hybrid-linear"
    assert top.metadata["rerank_mode"] == "linear"
    assert top.metadata["requested_rerank_mode"] == "cross_encoder"
    assert top.metadata["rerank_fallback"] is True


def test_missing_model_falls_back_to_linear_with_real_loader(
    tmp_path: Path,
) -> None:
    entries = [{"id": "chunk-1", "text": "真实加载失败回退。"}]
    service, _, _ = build_service(
        tmp_path,
        entries,
        rerank_mode="cross_encoder",
        rerank_model="local-model-that-does-not-exist",
        rerank_model_revision="main",
        rerank_local_files_only=True,
        rerank_fallback="linear",
        candidate_pool_size=1,
        context_k=1,
    )

    trace = service.retrieve("回退")

    assert trace.config["effective_rerank_mode"] == "linear"
    assert trace.config["rerank_fallback"] is True
    assert trace.config["rerank_scorer"]["loaded"] is False
    assert trace.config["rerank_scorer"]["error"]
    assert [hit.chunk.chunk_id for hit in trace.candidate_hits] == [
        "chunk-1"
    ]
    assert trace.errors == []


def test_fallback_error_mode_raises_and_persists_retrieval_error(
    tmp_path: Path,
) -> None:
    entries = [{"id": "chunk-1", "text": "错误文本"}]
    failing = FakeScorer(error=RuntimeError("model missing"))
    service, metadata_store, _ = build_service(
        tmp_path,
        entries,
        reranker=failing,
        rerank_fallback="error",
        candidate_pool_size=1,
        context_k=1,
    )

    with pytest.raises(RuntimeError, match="cross_encoder unavailable"):
        service.retrieve("错误")

    assert metadata_store.count_traces() == 1


def test_merge_only_modes_skip_source_penalty(tmp_path: Path) -> None:
    entries = [
        {"id": f"chunk-{index}", "text": f"普通说明{index}"}
        for index in range(1, 6)
    ]
    vector_service, _, _ = build_service(
        tmp_path / "vector",
        entries,
        rerank_mode="none",
        lexical_recall_enabled=False,
        candidate_pool_size=5,
        context_k=5,
        source_diversity_penalty=0.3,
    )
    hybrid_service, _, _ = build_service(
        tmp_path / "merge",
        entries,
        rerank_mode="none",
        lexical_recall_enabled=True,
        candidate_pool_size=5,
        context_k=5,
        source_diversity_penalty=0.3,
    )

    vector_trace = vector_service.retrieve("普通说明")
    merge_trace = hybrid_service.retrieve("普通说明")

    assert vector_trace.config["effective_rerank_mode"] == "none"
    assert vector_trace.config["rerank_fallback"] is False
    assert vector_trace.candidate_hits[0].retriever == "vector"
    assert vector_trace.rerank["source_penalty_applied"] is False
    assert vector_trace.config["ranking_stages"]["after_rerank"] == (
        vector_trace.config["ranking_stages"]["after_source_penalty"]
    )
    assert merge_trace.config["effective_rerank_mode"] == "none"
    assert merge_trace.candidate_hits[0].retriever == "hybrid-merge"
    assert merge_trace.rerank["source_penalty_applied"] is False
    assert merge_trace.config["ranking_stages"]["after_merge"] == (
        merge_trace.config["ranking_stages"]["after_rerank"]
    )
    assert merge_trace.config["ranking_stages"]["after_rerank"] == (
        merge_trace.config["ranking_stages"]["after_source_penalty"]
    )


class FakeLLM:
    model_name = "fake-llm"

    def __init__(self) -> None:
        self.calls = 0
        self.content = json.dumps(
            {
                "answer": "五节点容忍两个故障。[C1]",
                "claims": [
                    {
                        "text": "五节点容忍两个故障。",
                        "citation_ids": ["C1"],
                    }
                ],
            },
            ensure_ascii=False,
        )

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCompletion:
        self.calls += 1
        return LLMCompletion(
            content=self.content,
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )


@pytest.mark.parametrize(
    ("raw_score", "decision", "model_calls"),
    [
        (0.2, "refuse", 0),
        (0.5, "gray", 1),
        (0.8, "answer", 1),
    ],
)
def test_gate_consumes_raw_cross_encoder_score_end_to_end(
    tmp_path: Path,
    raw_score: float,
    decision: str,
    model_calls: int,
) -> None:
    text = "五节点容忍两个故障。"
    scorer = FakeScorer(mapping={text: raw_score})
    service, metadata_store, settings = build_service(
        tmp_path,
        [{"id": "chunk-1", "text": text}],
        reranker=scorer,
        candidate_pool_size=1,
        context_k=1,
        evidence_gate_enabled=True,
        evidence_gate_low_threshold=0.4,
        evidence_gate_high_threshold=0.6,
        evidence_gate_threshold_version="integration-v1",
    )
    llm = FakeLLM()
    answer_service = AnswerService(
        settings=settings,
        retrieval_service=service,
        metadata_store=metadata_store,
        llm_client=llm,
    )

    response = answer_service.answer("五节点容忍几个故障？")

    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == decision
    assert response.evidence_gate["score"] == pytest.approx(raw_score)
    assert response.evidence_gate["score_source"] == "cross_encoder"
    assert response.evidence_gate["score_hit_chunk_id"] == "chunk-1"
    assert response.evidence_gate["model_called"] is bool(model_calls)
    assert response.evidence_gate["threshold_version"] == "integration-v1"
    assert llm.calls == model_calls
    if decision == "refuse":
        assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
        assert response.claims == []
        assert response.citations == []
        assert response.token_usage.total_tokens == 0
    else:
        assert response.answer == "五节点容忍两个故障。[C1]"
        assert response.token_usage.total_tokens == 120


def test_hybrid_merge_records_lexical_candidates(tmp_path: Path) -> None:
    texts = [
        "普通说明一。",
        "普通说明二。",
        "普通说明三。",
        "普通说明四。",
        "特殊条款只出现在最后一段。",
    ]
    entries = [
        {"id": f"chunk-{index}", "text": text}
        for index, text in enumerate(texts, start=1)
    ]
    service, _, _ = build_service(
        tmp_path,
        entries,
        rerank_mode="none",
        lexical_recall_enabled=True,
        candidate_pool_size=5,
        context_k=5,
    )

    trace = service.retrieve("特殊条款")

    assert trace.config["lexical_candidates"] >= 1
    assert any(
        "lexical" in hit.metadata["candidate_sources"]
        for hit in trace.reranked_hits
    )
    assert trace.candidate_hits[0].retriever == "hybrid-merge"
