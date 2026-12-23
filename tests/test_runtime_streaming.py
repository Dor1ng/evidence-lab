from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from app.answer import AnswerCancelled, AnswerService, INSUFFICIENT_EVIDENCE_ANSWER
from app.config import Settings
from app.embedding_cache import CachedEmbedder
from app.ingestion import IngestService
from app.llm import LLMCompletion, LLMError
from app.main import create_app
from app.metadata_store import MetadataStore
from app.retrieval import RetrievalService
from app.vector_store import VectorStore

pytestmark = pytest.mark.integration


class FakeEmbedder:
    def __init__(self) -> None:
        self.model_name = "fake-embed"
        self.query_calls: list[str] = []
        self.document_calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.query_calls.append(query)
        return [1.0, 0.0, 0.0]


class SlowLLM:
    model_name = "fake-llm"

    def __init__(
        self,
        *,
        delay: float = 0.0,
        content: str | None = None,
    ) -> None:
        self.delay = delay
        self.calls = 0
        self.content = content or json.dumps(
            {
                "answer": "证据结论 [C1]",
                "claims": [
                    {"text": "证据结论", "citation_ids": ["C1"]},
                ],
            },
            ensure_ascii=False,
        )

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        return LLMCompletion(
            content=self.content,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )


class FailingLLM:
    model_name = "failing-llm"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        self.calls += 1
        raise LLMError("upstream model unavailable")


class AsyncFakeLLM:
    model_name = "async-fake-llm"

    def __init__(self) -> None:
        self.calls = 0

    async def acomplete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCompletion:
        self.calls += 1
        await asyncio.sleep(0.01)
        return LLMCompletion(
            content=json.dumps(
                {
                    "answer": "异步证据结论 [C1]",
                    "claims": [
                        {"text": "异步证据结论", "citation_ids": ["C1"]},
                    ],
                },
                ensure_ascii=False,
            ),
            prompt_tokens=12,
            completion_tokens=6,
            total_tokens=18,
        )


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "data_dir": tmp_path / "data",
        "sqlite_path": tmp_path / "data" / "metadata.db",
        "chroma_path": tmp_path / "data" / "chroma",
        "corpus_path": tmp_path / "data" / "corpus",
        "import_staging_dir": tmp_path / "data" / "staging",
        "chunk_size_chars": 100,
        "chunk_overlap_chars": 20,
        "retrieval_index_mode": "auto",
        "rerank_mode": "linear",
        "top_k": 5,
        "context_k": 3,
        "request_worker_threads": 2,
        "request_queue_limit": 4,
        "request_queue_timeout_seconds": 1.0,
        "llm_max_concurrency": 4,
        "sse_heartbeat_seconds": 5.0,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def seed_document(settings: Settings, embedder: FakeEmbedder) -> str:
    corpus = settings.corpus_path
    corpus.mkdir(parents=True, exist_ok=True)
    path = corpus / "guide.md"
    path.write_text("# Guide\nunique_evidence_token 证据内容说明。", encoding="utf-8")
    vector_store = VectorStore(settings.chroma_path, "runtime-kb")
    ingestion = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=MetadataStore(settings.sqlite_path),
        vector_store=vector_store,
    )
    response = ingestion.ingest_path(path, source_root=corpus)
    return response.document_id


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    event_name = "message"
    data_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
        elif not line.strip() and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
            event_name = "message"
            data_lines = []
    return events


@asynccontextmanager
async def run_app(app):
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            yield client


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@asynccontextmanager
async def run_uvicorn(app):
    port = _free_port()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        loop="asyncio",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while time.time() < deadline:
        if server.started:
            break
        await asyncio.sleep(0.05)
    if not server.started:
        raise AssertionError("uvicorn server did not start")
    try:
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            trust_env=False,  # Keep loopback integration requests off system proxies.
            timeout=30.0,
        ) as client:
            yield client
    finally:
        server.should_exit = True
        thread.join(timeout=10)


# ---------------------------------------------------------------------------
# Stage timings / cache metadata
# ---------------------------------------------------------------------------


def test_retrieval_records_stage_timings_and_cache_meta(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    seed_document(settings, embedder)
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, "runtime-kb")
    cached = CachedEmbedder(
        embedder,
        enabled=True,
        max_entries=8,
        model_version="fake-embed-v1",
        preprocess_version="query-expansion-v1",
        model_name="fake-embed",
    )
    service = RetrievalService(
        settings=settings,
        embedder=cached,
        metadata_store=store,
        vector_store=vector_store,
    )
    stages: list[tuple[str, str]] = []

    first = service.retrieve(
        "unique_evidence_token",
        queue_ms=7.0,
        progress=lambda stage, status, extra: stages.append((stage, status)),
    )
    second = service.retrieve("unique_evidence_token")

    assert first.config["query_embedding_cache"]["cache_hit"] is False
    assert second.config["query_embedding_cache"]["cache_hit"] is True
    assert first.timings_ms["queue"] == 7.0
    for key in (
        "query_embedding",
        "vector_recall",
        "lexical_recall",
        "candidate_merge",
        "rerank",
        "rerank_wait",
        "context_selection",
        "retrieval_total",
    ):
        assert key in first.timings_ms
        assert first.timings_ms[key] >= 0
    assert first.timings_ms["query_embedding"] >= 0
    assert ("embedding", "started") in stages
    assert ("embedding", "completed") in stages
    assert ("bm25", "completed") in stages
    assert ("rerank", "completed") in stages
    assert ("context", "completed") in stages
    assert ("retrieve", "completed") in stages
    assert len(embedder.query_calls) == 1
    assert cached.snapshot()["hits"] == 1


# ---------------------------------------------------------------------------
# SSE / async LLM / validation safety
# ---------------------------------------------------------------------------


def test_sse_emits_progress_and_validated_answer(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    seed_document(settings, embedder)
    llm = SlowLLM()
    app = create_app(settings, embedder=embedder, llm_client=llm)

    async def run() -> None:
        async with run_uvicorn(app) as client:
            async with client.stream(
                "POST",
                "/api/v1/answer/stream",
                json={
                    "query": "unique_evidence_token",
                    "collection": "runtime-kb",
                    "top_k": 5,
                },
            ) as response:
                assert response.status_code == 200
                assert response.headers["content-type"].startswith(
                    "text/event-stream"
                )
                text = "".join(
                    [chunk async for chunk in response.aiter_text()]
                )
            events = parse_sse(text)
            names = [event for event, _ in events]
            assert names[-1] == "done"
            assert "answer" in names
            progress = [data for event, data in events if event == "progress"]
            stages = {item["stage"] for item in progress}
            assert {"queue", "embedding", "vector", "bm25", "merge", "rerank", "context", "gate", "generate", "validate", "persist"} <= stages
            sequences = [item["sequence"] for _, item in events]
            assert sequences == sorted(sequences)
            assert sequences == list(range(1, len(sequences) + 1))
            answer_payload = next(
                data for event, data in events if event == "answer"
            )
            assert answer_payload["answer"] == "证据结论 [C1]"
            assert answer_payload["claims"]
            assert answer_payload["citations"]
            trace_id = answer_payload["trace_id"]
            trace = (await client.get(f"/api/v1/traces/{trace_id}")).json()
            assert trace["answer"] == "证据结论 [C1]"
            assert trace["timings_ms"]["total"] >= trace["timings_ms"]["query_embedding"]
            assert trace["errors"] == []
            assert llm.calls == 1

    asyncio.run(run())


def test_sse_uses_async_llm_client_when_available(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    seed_document(settings, embedder)
    llm = AsyncFakeLLM()
    app = create_app(settings, embedder=embedder, llm_client=llm)

    async def run() -> None:
        async with run_uvicorn(app) as client:
            response = await client.post(
                "/api/v1/answer/stream",
                json={
                    "query": "unique_evidence_token",
                    "collection": "runtime-kb",
                    "top_k": 5,
                },
            )
            events = parse_sse(response.text)
            answer = next(
                data for event, data in events if event == "answer"
            )
            assert answer["answer"] == "异步证据结论 [C1]"
            assert llm.calls == 1

    asyncio.run(run())


def test_sse_never_leaks_unvalidated_answer(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    seed_document(settings, embedder)
    raw_text = "不能泄漏的原始模型输出 [C9]"
    llm = SlowLLM(
        content=json.dumps(
            {
                "answer": raw_text,
                "claims": [
                    {"text": "伪造结论", "citation_ids": ["C9"]},
                ],
            },
            ensure_ascii=False,
        )
    )
    app = create_app(settings, embedder=embedder, llm_client=llm)

    async def run() -> None:
        async with run_uvicorn(app) as client:
            response = await client.post(
                "/api/v1/answer/stream",
                json={
                    "query": "unique_evidence_token",
                    "collection": "runtime-kb",
                    "top_k": 5,
                },
            )
            assert response.status_code == 200
            events = parse_sse(response.text)
            assert all(raw_text not in json.dumps(data, ensure_ascii=False) for _, data in events)
            answer = next(
                data for event, data in events if event == "answer"
            )
            assert answer["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
            assert answer["claims"] == []
            assert answer["citations"] == []
            trace = (
                await client.get(f"/api/v1/traces/{answer['trace_id']}")
            ).json()
            assert any(
                error.startswith("invalid_citation") or "unsupported_claim" in error
                for error in trace["errors"]
            )

    asyncio.run(run())


def test_sse_llm_error_emits_error_and_persists_failed_trace(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    seed_document(settings, embedder)
    llm = FailingLLM()
    app = create_app(settings, embedder=embedder, llm_client=llm)

    async def run() -> None:
        async with run_uvicorn(app) as client:
            response = await client.post(
                "/api/v1/answer/stream",
                json={
                    "query": "unique_evidence_token",
                    "collection": "runtime-kb",
                    "top_k": 5,
                },
            )
            assert response.status_code == 200
            events = parse_sse(response.text)
            names = [event for event, _ in events]
            assert "answer" not in names
            assert names[-2:] == ["error", "done"]
            error_payload = next(
                data for event, data in events if event == "error"
            )
            done_payload = next(
                data for event, data in events if event == "done"
            )
            assert "upstream model unavailable" in error_payload["detail"]
            assert done_payload["cancelled"] is False
            assert error_payload["trace_id"]
            trace = (
                await client.get(
                    f"/api/v1/traces/{error_payload['trace_id']}"
                )
            ).json()
            assert any(
                error.startswith("llm_error:")
                for error in trace["errors"]
            )
            assert trace["answer"] is None
            assert llm.calls == 1

    asyncio.run(run())


def test_sse_disconnect_leaves_trace_queryable(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    seed_document(settings, embedder)
    llm = SlowLLM(delay=0.8)
    app = create_app(settings, embedder=embedder, llm_client=llm)

    async def run() -> None:
        trace_id = None
        async with run_uvicorn(app) as client:
            async with client.stream(
                "POST",
                "/api/v1/answer/stream",
                json={
                    "query": "unique_evidence_token",
                    "collection": "runtime-kb",
                    "top_k": 5,
                },
            ) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data:"):
                        payload = json.loads(line.split(":", 1)[1].strip())
                        if payload.get("stage") == "retrieve" and payload.get("status") == "completed":
                            trace_id = payload.get("trace_id")
                            break
            # Closing the response context disconnects the stream.
            assert trace_id
            await asyncio.sleep(0.2)
            trace_response = await client.get(f"/api/v1/traces/{trace_id}")
            assert trace_response.status_code == 200
            assert trace_response.json()["trace_id"] == trace_id

    asyncio.run(run())


def test_cancelled_answer_saves_retrieval_trace_without_llm_call(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    seed_document(settings, embedder)
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, "runtime-kb")
    llm = SlowLLM()
    service = AnswerService(
        settings=settings,
        retrieval_service=RetrievalService(
            settings=settings,
            embedder=embedder,
            metadata_store=store,
            vector_store=vector_store,
        ),
        metadata_store=store,
        llm_client=llm,
    )
    progress: list[tuple[str, str]] = []
    with pytest.raises(AnswerCancelled) as raised:
        service.answer(
            "unique_evidence_token",
            cancel_check=lambda: True,
            progress=lambda stage, status, extra: progress.append(
                (stage, status)
            ),
        )
    trace = store.get_trace(raised.value.trace_id)
    assert trace is not None
    assert "request_cancelled" in trace.errors
    assert trace.answer is None
    assert trace.token_usage is not None
    assert trace.token_usage.total_tokens == 0
    assert llm.calls == 0
    assert ("cancelled", "completed") in progress


# ---------------------------------------------------------------------------
# Bounded queue / health responsiveness / runtime metrics
# ---------------------------------------------------------------------------


def test_health_stays_responsive_and_queue_is_bounded(tmp_path: Path) -> None:
    settings = make_settings(
        tmp_path,
        request_worker_threads=1,
        request_queue_limit=1,
        request_queue_timeout_seconds=0.4,
    )
    embedder = FakeEmbedder()
    seed_document(settings, embedder)
    llm = SlowLLM(delay=0.35)
    app = create_app(settings, embedder=embedder, llm_client=llm)

    async def run() -> None:
        async with run_app(app) as client:
            tasks = [
                asyncio.create_task(
                    client.post(
                        "/api/v1/answer",
                        json={
                            "query": "unique_evidence_token",
                            "collection": "runtime-kb",
                            "top_k": 5,
                        },
                    )
                )
                for _ in range(3)
            ]
            await asyncio.sleep(0.1)
            health_started = time.perf_counter()
            health = await client.get("/api/v1/health")
            health_ms = (time.perf_counter() - health_started) * 1000.0
            responses = await asyncio.gather(*tasks)
            statuses = sorted(item.status_code for item in responses)
            assert health.status_code == 200
            assert health_ms < 200.0
            assert statuses.count(200) >= 1
            assert 429 in statuses
            assert any(
                item.status_code == 200
                and item.json()["answer"] == "证据结论 [C1]"
                for item in responses
            )

    asyncio.run(run())


def test_runtime_metrics_and_embedding_cache_hit(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    embedder = FakeEmbedder()
    seed_document(settings, embedder)
    llm = SlowLLM()
    app = create_app(settings, embedder=embedder, llm_client=llm)

    async def run() -> None:
        async with run_app(app) as client:
            first = await client.post(
                "/api/v1/answer",
                json={
                    "query": "unique_evidence_token",
                    "collection": "runtime-kb",
                    "top_k": 5,
                },
            )
            second = await client.post(
                "/api/v1/answer",
                json={
                    "query": "unique_evidence_token",
                    "collection": "runtime-kb",
                    "top_k": 5,
                },
            )
            assert first.status_code == 200
            assert second.status_code == 200
            metrics = (await client.get("/api/v1/runtime/metrics")).json()
            assert metrics["embedding_cache"]["hits"] >= 1
            assert metrics["request_pool"]["completed"] >= 2
            assert metrics["inference_limiter"]["embedding_calls"] >= 2
            timings = second.json()["timings_ms"]
            for key in (
                "queue",
                "query_embedding",
                "vector_recall",
                "lexical_recall",
                "candidate_merge",
                "rerank",
                "rerank_wait",
                "context_selection",
                "evidence_gate",
                "llm_generation",
                "claim_validation",
                "persistence",
                "total",
            ):
                assert key in timings
            trace = (await client.get(f"/api/v1/traces/{second.json()['trace_id']}")).json()
            assert trace["timings_ms"]["total"] == timings["total"]
            assert trace["config"]["query_embedding_cache"]["cache_hit"] is True

    asyncio.run(run())
