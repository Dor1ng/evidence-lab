from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.answer import INSUFFICIENT_EVIDENCE_ANSWER, AnswerService
from app.config import Settings
from app.llm import LLMCompletion
from app.metadata_store import MetadataStore
from app.models import Chunk, Document, RetrievalHit, RetrievalTrace

pytestmark = pytest.mark.integration


VALID_CONTENT = json.dumps(
    {
        "answer": "证据可用。[C1]",
        "claims": [
            {
                "text": "证据可用。",
                "citation_ids": ["C1"],
            }
        ],
    },
    ensure_ascii=False,
)


class FakeLLM:
    model_name = "fake-llm"

    def __init__(self, content: str = VALID_CONTENT) -> None:
        self.content = content
        self.calls = 0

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


class StubRetrievalService:
    def __init__(self, trace: RetrievalTrace) -> None:
        self.trace = trace
        self.calls = 0

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        persist: bool = True,
    ) -> RetrievalTrace:
        self.calls += 1
        return self.trace


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "sqlite_path": tmp_path / "data" / "metadata.db",
        "chroma_path": tmp_path / "data" / "chroma",
        "corpus_path": tmp_path / "data" / "corpus",
        "top_k": 5,
        "context_k": 3,
        "rerank_mode": "cross_encoder",
        "evidence_gate_enabled": True,
        "evidence_gate_score_source": "auto",
        "evidence_gate_low_threshold": 0.4,
        "evidence_gate_high_threshold": 0.6,
        "evidence_gate_threshold_version": "test-v1",
    }
    values.update(overrides)
    return Settings(**values)


def make_chunk(
    *,
    text: str = "证据一：五节点容忍两个故障。",
    chunk_id: str = "chunk-1",
    document_id: str = "doc-1",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        ordinal=0,
        text=text,
        heading_path=["证据"],
        start_char=0,
        end_char=len(text),
        sha256="a" * 64,
        character_count=len(text),
    )


def make_trace(
    *,
    scores: list[float] | None = None,
    vector_scores: list[float] | None = None,
    requested: str = "cross_encoder",
    effective: str = "cross_encoder",
    fallback: bool = False,
    errors: list[str] | None = None,
    empty: bool = False,
) -> RetrievalTrace:
    if empty:
        return RetrievalTrace(
            trace_id="trace-1",
            query="测试问题",
            config={
                "rerank_mode": requested,
                "effective_rerank_mode": effective,
                "rerank_fallback": fallback,
            },
            errors=errors or [],
        )

    vector_values = (
        vector_scores
        if vector_scores is not None
        else (scores if scores is not None else [0.5])
    )
    count = len(vector_values)
    raw_values = scores if scores is not None else [None] * count
    assert len(raw_values) == count
    hits: list[RetrievalHit] = []
    for index in range(count):
        chunk = make_chunk(
            text=f"证据{index + 1}：五节点容忍两个故障。",
            chunk_id=f"chunk-{index + 1}",
            document_id=f"doc-{index + 1}",
        )
        metadata: dict[str, Any] = {
            "source": f"doc{index + 1}.md",
            "vector_score": vector_values[index],
        }
        if raw_values[index] is not None:
            metadata["rerank_raw_score"] = raw_values[index]
        hits.append(
            RetrievalHit(
                chunk=chunk,
                score=0.5,
                rank=index + 1,
                retriever=f"hybrid-{effective}",
                metadata=metadata,
            )
        )
    return RetrievalTrace(
        trace_id="trace-1",
        query="测试问题",
        config={
            "rerank_mode": requested,
            "effective_rerank_mode": effective,
            "rerank_fallback": fallback,
        },
        raw_candidates=hits,
        reranked_hits=hits,
        candidate_hits=hits,
        selected_hits=hits,
        errors=errors or [],
    )


def make_service(
    tmp_path: Path,
    trace: RetrievalTrace,
    *,
    settings: Settings | None = None,
    llm: FakeLLM | None = None,
) -> tuple[AnswerService, MetadataStore, FakeLLM, StubRetrievalService]:
    settings = settings or make_settings(tmp_path)
    metadata_store = MetadataStore(settings.sqlite_path)
    for hit in trace.selected_hits:
        document = Document(
            document_id=hit.chunk.document_id,
            source=str(hit.metadata.get("source", "guide.md")),
            sha256="b" * 64,
            mime_type="text/markdown",
            title="测试文档",
            char_count=len(hit.chunk.text),
            chunk_count=1,
        )
        metadata_store.save_document_and_chunks(document, [hit.chunk])
    llm = llm or FakeLLM()
    retrieval = StubRetrievalService(trace)
    service = AnswerService(
        settings=settings,
        retrieval_service=retrieval,  # type: ignore[arg-type]
        metadata_store=metadata_store,
        llm_client=llm,
    )
    return service, metadata_store, llm, retrieval


def test_gate_refuses_low_score_without_model_call_or_tokens(
    tmp_path: Path,
) -> None:
    trace = make_trace(scores=[0.2, 0.3])
    service, metadata_store, llm, retrieval = make_service(
        tmp_path,
        trace,
    )

    response = service.answer("测试问题")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.claims == []
    assert response.citations == []
    assert response.token_usage.total_tokens == 0
    assert response.token_usage.estimated_cost == 0
    assert llm.calls == 0
    assert retrieval.calls == 1
    assert response.evidence_gate is not None
    gate = response.evidence_gate
    assert gate["decision"] == "refuse"
    assert gate["model_called"] is False
    assert gate["score"] == pytest.approx(0.3)
    assert gate["score_source"] == "cross_encoder"
    assert gate["score_aggregation"] == "max_selected_raw"
    assert gate["score_hit_chunk_id"] == "chunk-2"
    assert gate["low_threshold"] == pytest.approx(0.4)
    assert gate["high_threshold"] == pytest.approx(0.6)
    assert gate["threshold_version"] == "test-v1"

    stored = metadata_store.get_trace(response.trace_id)
    assert stored is not None
    assert stored.evidence_gate == gate
    # A normal early refusal is not a runtime error.
    assert stored.errors == []


def test_gate_refusal_does_not_require_llm_configuration(
    tmp_path: Path,
) -> None:
    trace = make_trace(scores=[0.2])
    settings = make_settings(tmp_path, llm_api_key=None)
    metadata_store = MetadataStore(settings.sqlite_path)
    service = AnswerService(
        settings=settings,
        retrieval_service=StubRetrievalService(trace),  # type: ignore[arg-type]
        metadata_store=metadata_store,
        llm_client=None,
    )

    response = service.answer("测试问题")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == "refuse"
    assert response.evidence_gate["model_called"] is False
    assert response.token_usage.total_tokens == 0
    stored = metadata_store.get_trace(response.trace_id)
    assert stored is not None
    assert stored.errors == []


def test_gate_gray_zone_calls_model_and_uses_existing_validation(
    tmp_path: Path,
) -> None:
    trace = make_trace(scores=[0.5])
    service, metadata_store, llm, _ = make_service(tmp_path, trace)

    response = service.answer("测试问题")

    assert response.answer == "证据可用。[C1]"
    assert len(response.citations) == 1
    assert len(response.claims) == 1
    assert response.token_usage.total_tokens == 120
    assert llm.calls == 1
    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == "gray"
    assert response.evidence_gate["model_called"] is True
    stored = metadata_store.get_trace(response.trace_id)
    assert stored is not None
    assert stored.evidence_gate["decision"] == "gray"
    assert stored.errors == []


@pytest.mark.parametrize(
    ("score", "decision", "called"),
    [
        (0.399, "refuse", 0),
        (0.4, "gray", 1),
        (0.599, "gray", 1),
        (0.6, "answer", 1),
    ],
)
def test_gate_threshold_boundaries(
    tmp_path: Path,
    score: float,
    decision: str,
    called: int,
) -> None:
    trace = make_trace(scores=[score])
    service, _, llm, _ = make_service(tmp_path, trace)

    response = service.answer("测试问题")

    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == decision
    assert response.evidence_gate["model_called"] is bool(called)
    assert llm.calls == called
    if decision == "refuse":
        assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
        assert response.token_usage.total_tokens == 0
    else:
        assert response.answer != INSUFFICIENT_EVIDENCE_ANSWER


def test_gate_uses_raw_vector_similarity_not_candidate_min_max(
    tmp_path: Path,
) -> None:
    trace = make_trace(
        scores=None,
        vector_scores=[0.1, 0.05],
        requested="linear",
        effective="linear",
    )
    settings = make_settings(
        tmp_path,
        rerank_mode="linear",
        evidence_gate_low_threshold=0.2,
        evidence_gate_high_threshold=0.5,
    )
    service, _, llm, _ = make_service(tmp_path, trace, settings=settings)

    response = service.answer("测试问题")

    assert response.evidence_gate is not None
    gate = response.evidence_gate
    assert gate["score_source"] == "vector"
    assert gate["score"] == pytest.approx(0.1)
    assert gate["decision"] == "refuse"
    assert gate["model_called"] is False
    assert llm.calls == 0
    assert response.token_usage.total_tokens == 0


def test_gate_skips_when_cross_encoder_score_is_missing(
    tmp_path: Path,
) -> None:
    trace = make_trace(
        scores=None,
        vector_scores=[0.9],
        requested="cross_encoder",
        effective="cross_encoder",
    )
    service, _, llm, _ = make_service(tmp_path, trace)

    response = service.answer("测试问题")

    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == "skipped_missing_score"
    assert response.evidence_gate["score"] is None
    assert response.evidence_gate["model_called"] is True
    assert llm.calls == 1
    assert response.answer == "证据可用。[C1]"


def test_gate_skips_when_cross_encoder_fell_back(tmp_path: Path) -> None:
    trace = make_trace(
        scores=None,
        vector_scores=[0.9],
        requested="cross_encoder",
        effective="linear",
        fallback=True,
    )
    service, _, llm, _ = make_service(tmp_path, trace)

    response = service.answer("测试问题")

    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == "skipped_fallback"
    assert response.evidence_gate["rerank_fallback"] is True
    assert response.evidence_gate["model_called"] is True
    assert llm.calls == 1
    assert response.answer == "证据可用。[C1]"


@pytest.mark.parametrize(
    "low,high,decision",
    [
        (None, None, "skipped_missing_threshold"),
        (0.7, 0.4, "skipped_invalid_threshold"),
    ],
    ids=["missing", "inverted"],
)
def test_gate_skips_bad_thresholds_and_keeps_v1_flow(
    tmp_path: Path, low: float | None, high: float | None, decision: str,
) -> None:
    trace = make_trace(scores=[0.2])
    settings = make_settings(
        tmp_path,
        evidence_gate_low_threshold=low,
        evidence_gate_high_threshold=high,
    )
    service, _, llm, _ = make_service(tmp_path, trace, settings=settings)

    response = service.answer("测试问题")

    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == decision
    assert response.evidence_gate["model_called"] is True
    assert llm.calls == 1
    assert response.answer == "证据可用。[C1]"


def test_gate_empty_context_uses_existing_refusal(tmp_path: Path) -> None:
    trace = make_trace(empty=True)
    service, metadata_store, llm, _ = make_service(tmp_path, trace)

    response = service.answer("空库问题")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.citations == []
    assert response.claims == []
    assert response.token_usage.total_tokens == 0
    assert llm.calls == 0
    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == "empty_context"
    assert response.evidence_gate["model_called"] is False
    stored = metadata_store.get_trace(response.trace_id)
    assert stored is not None
    assert "insufficient_evidence" in stored.errors
    assert stored.evidence_gate["decision"] == "empty_context"


def test_gate_disabled_keeps_old_path(tmp_path: Path) -> None:
    trace = make_trace(scores=[0.2])
    settings = make_settings(tmp_path, evidence_gate_enabled=False)
    service, metadata_store, llm, _ = make_service(
        tmp_path,
        trace,
        settings=settings,
    )

    response = service.answer("测试问题")

    assert response.answer == "证据可用。[C1]"
    assert llm.calls == 1
    assert response.evidence_gate is None
    stored = metadata_store.get_trace(response.trace_id)
    assert stored is not None
    assert stored.evidence_gate is None


def test_gate_selects_source_specific_thresholds(tmp_path: Path) -> None:
    settings = make_settings(
        tmp_path,
        evidence_gate_low_threshold=None,
        evidence_gate_high_threshold=None,
        evidence_gate_vector_low_threshold=0.2,
        evidence_gate_vector_high_threshold=0.5,
        evidence_gate_cross_encoder_low_threshold=0.4,
        evidence_gate_cross_encoder_high_threshold=0.6,
    )
    ce_service, _, ce_llm, _ = make_service(
        tmp_path / "ce",
        make_trace(scores=[0.3]),
        settings=settings,
    )
    vector_service, _, vector_llm, _ = make_service(
        tmp_path / "vector",
        make_trace(
            scores=None,
            vector_scores=[0.3],
            requested="linear",
            effective="linear",
        ),
        settings=settings,
    )

    ce_response = ce_service.answer("测试问题")
    vector_response = vector_service.answer("测试问题")

    assert ce_response.evidence_gate is not None
    assert ce_response.evidence_gate["decision"] == "refuse"
    assert ce_response.evidence_gate["score_source"] == "cross_encoder"
    assert ce_response.evidence_gate["low_threshold"] == pytest.approx(0.4)
    assert ce_llm.calls == 0
    assert vector_response.evidence_gate is not None
    assert vector_response.evidence_gate["decision"] == "gray"
    assert vector_response.evidence_gate["score_source"] == "vector"
    assert vector_response.evidence_gate["low_threshold"] == pytest.approx(0.2)
    assert vector_llm.calls == 1


def test_gate_generic_low_keeps_per_source_high(tmp_path: Path) -> None:
    trace = make_trace(scores=[0.5])
    settings = make_settings(
        tmp_path,
        evidence_gate_low_threshold=0.4,
        evidence_gate_high_threshold=None,
        evidence_gate_cross_encoder_high_threshold=0.6,
    )
    service, _, llm, _ = make_service(tmp_path, trace, settings=settings)

    response = service.answer("测试问题")

    assert response.evidence_gate is not None
    assert response.evidence_gate["low_threshold"] == pytest.approx(0.4)
    assert response.evidence_gate["high_threshold"] == pytest.approx(0.6)
    assert response.evidence_gate["decision"] == "gray"
    assert llm.calls == 1


def test_gate_generic_high_keeps_per_source_low(tmp_path: Path) -> None:
    trace = make_trace(scores=[0.3])
    settings = make_settings(
        tmp_path,
        evidence_gate_low_threshold=None,
        evidence_gate_high_threshold=0.6,
        evidence_gate_cross_encoder_low_threshold=0.4,
    )
    service, _, llm, _ = make_service(tmp_path, trace, settings=settings)

    response = service.answer("测试问题")

    assert response.evidence_gate is not None
    assert response.evidence_gate["low_threshold"] == pytest.approx(0.4)
    assert response.evidence_gate["high_threshold"] == pytest.approx(0.6)
    assert response.evidence_gate["decision"] == "refuse"
    assert llm.calls == 0


def test_gate_auto_skips_rrf_mode_without_calibration(
    tmp_path: Path,
) -> None:
    trace = make_trace(
        scores=None,
        vector_scores=[0.9],
        requested="rrf",
        effective="rrf",
    )
    service, _, llm, _ = make_service(tmp_path, trace)

    response = service.answer("测试问题")

    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == "skipped_missing_score"
    assert response.evidence_gate["score"] is None
    assert "no calibrated gate profile" in str(
        response.evidence_gate["reason"]
    )
    assert response.evidence_gate["model_called"] is True
    assert llm.calls == 1
    assert response.answer == "证据可用。[C1]"


def test_gate_explicit_vector_source_allows_rrf_mode(
    tmp_path: Path,
) -> None:
    trace = make_trace(
        scores=None,
        vector_scores=[0.3],
        requested="rrf",
        effective="rrf",
    )
    settings = make_settings(tmp_path, evidence_gate_score_source="vector")
    service, _, llm, _ = make_service(tmp_path, trace, settings=settings)

    response = service.answer("测试问题")

    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == "refuse"
    assert response.evidence_gate["score_source"] == "vector"
    assert response.evidence_gate["model_called"] is False
    assert llm.calls == 0


def test_gate_does_not_bypass_existing_evidence_validation(
    tmp_path: Path,
) -> None:
    content = json.dumps(
        {
            "answer": "伪造引用 [C9]",
            "claims": [
                {
                    "text": "伪造引用",
                    "citation_ids": ["C9"],
                }
            ],
        },
        ensure_ascii=False,
    )
    trace = make_trace(scores=[0.5])
    service, metadata_store, llm, _ = make_service(
        tmp_path,
        trace,
        llm=FakeLLM(content),
    )

    response = service.answer("测试问题")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.claims == []
    assert response.citations == []
    assert response.token_usage.total_tokens == 120
    assert llm.calls == 1
    assert response.evidence_gate is not None
    assert response.evidence_gate["decision"] == "gray"
    assert response.evidence_gate["model_called"] is True
    stored = metadata_store.get_trace(response.trace_id)
    assert stored is not None
    assert "invalid_citations:C9" in stored.errors
