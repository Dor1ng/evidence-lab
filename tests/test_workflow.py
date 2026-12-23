from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from app.answer import INSUFFICIENT_EVIDENCE_ANSWER
from app.config import Settings
from app.ingestion import IngestService
from app.llm import LLMCompletion
from app.main import create_app
from app.metadata_store import MetadataStore
from app.vector_store import VectorStore
from tests.support import FixedEmbedder

pytestmark = pytest.mark.integration


class FixedLLM:
    model_name = "fake-deepseek"

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCompletion:
        return LLMCompletion(
            content=(
                '{"answer": "证据可以被追踪。[C1]", '
                '"claims": [{"text": "证据可以被追踪。", '
                '"citation_ids": ["C1"]}]}'
            ),
            prompt_tokens=30,
            completion_tokens=10,
            total_tokens=40,
        )


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "metadata.db",
        chroma_path=tmp_path / "data" / "chroma",
        corpus_path=tmp_path / "data" / "corpus",
        chunk_size_chars=100,
        chunk_overlap_chars=20,
        top_k=5,
        context_k=3,
    )


def test_local_ingest_retrieve_answer_workflow(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    embedder = FixedEmbedder()
    metadata_store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path)
    source = tmp_path / "guide.md"
    source.write_text(
        "# 证据\nEvidenceLab 的每条回答都引用真实 Chunk。",
        encoding="utf-8",
    )

    ingest_response = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=metadata_store,
        vector_store=vector_store,
    ).ingest_path(source)
    assert ingest_response.status == "ok"

    app = create_app(
        settings,
        embedder=embedder,
        llm_client=FixedLLM(),
        metadata_store=metadata_store,
        vector_store=vector_store,
    )
    with TestClient(app) as client:
        retrieve_response = client.post(
            "/api/v1/retrieve",
            json={"query": "回答引用什么？", "top_k": 5},
        )
        answer_response = client.post(
            "/api/v1/answer",
            json={"query": "回答引用什么？", "top_k": 5},
        )

    assert retrieve_response.status_code == 200
    retrieve_payload = retrieve_response.json()
    assert retrieve_payload["hits"]
    assert retrieve_payload["trace_id"].startswith("trace_")

    assert answer_response.status_code == 200
    answer_payload = answer_response.json()
    assert answer_payload["answer"].endswith("[C1]")
    assert answer_payload["citations"]
    assert answer_payload["claims"][0]["support_status"] == "supported"
    assert answer_payload["trace_id"].startswith("trace_")
    assert answer_payload["latency_ms"] >= 0

    trace = metadata_store.get_trace(answer_payload["trace_id"])
    assert trace is not None
    assert trace.answer == answer_payload["answer"]
    assert trace.citations[0].chunk_id == retrieve_payload["hits"][0]["chunk"][
        "chunk_id"
    ]
    assert [
        claim.model_dump(mode="json") for claim in trace.claims
    ] == answer_payload["claims"]

    with TestClient(app) as client:
        trace_response = client.get(
            f"/api/v1/traces/{answer_payload['trace_id']}"
        )
        missing_trace_response = client.get(
            "/api/v1/traces/trace_missing"
        )

    assert trace_response.status_code == 200
    assert trace_response.json()["answer_id"] == answer_payload["answer_id"]
    assert missing_trace_response.status_code == 404


def test_answer_without_evidence_does_not_require_api_key(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings, embedder=FixedEmbedder())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/answer",
            json={"query": "知识库为空时怎么办？"},
        )

    assert response.status_code == 200
    assert response.json()["answer"] == INSUFFICIENT_EVIDENCE_ANSWER


def test_answer_with_evidence_requires_api_key(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    embedder = FixedEmbedder()
    metadata_store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path)
    source = tmp_path / "guide.md"
    source.write_text("存在证据，但未配置回答模型。", encoding="utf-8")
    IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=metadata_store,
        vector_store=vector_store,
    ).ingest_path(source)
    app = create_app(
        settings,
        embedder=embedder,
        metadata_store=metadata_store,
        vector_store=vector_store,
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/answer",
            json={"query": "证据是什么？"},
        )

    assert response.status_code == 503
    assert "EVIDENCELAB_LLM_API_KEY" in response.json()["detail"]
