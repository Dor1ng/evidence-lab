"""Focused task-06 unit checks: single model instance, semaphores, pool."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from app.concurrency import (
    BoundedRequestPool,
    InferenceLimiter,
    QueueFullError,
)
from app.embedder import LazyEmbedder

pytestmark = pytest.mark.integration


def test_lazy_embedder_loads_one_model_instance_under_concurrency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instances: list[object] = []
    lock = threading.Lock()

    class FakeModel:
        def __init__(self, model_name: str, *, local_files_only: bool = False):
            time.sleep(0.05)
            self.model_name = model_name
            self.model_version = "fake-v1"
            with lock:
                instances.append(self)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            return [1.0]

    monkeypatch.setattr("app.embedder.Embedder", FakeModel)
    lazy = LazyEmbedder("fake-model")
    results: list[float] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            results.append(lazy.embed_query("q")[0])
        except BaseException as exc:  # pragma: no cover - diagnostics
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors
    assert results == [1.0] * 10
    assert len(instances) == 1
    assert lazy.load_count == 1
    assert lazy.model_version == "fake-v1"


def test_inference_limiter_limits_embedding_and_reranker_separately() -> None:
    limiter = InferenceLimiter(embedding_max=2, reranker_max=1)
    lock = threading.Lock()
    state = {"embed": 0, "embed_max": 0, "rerank": 0, "rerank_max": 0}
    embedding_ready = threading.Barrier(3)
    rerank_started = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []

    def embedding_worker() -> None:
        try:
            with limiter.embedding_slot():
                with lock:
                    state["embed"] += 1
                    state["embed_max"] = max(state["embed_max"], state["embed"])
                embedding_ready.wait(timeout=5)
                release.wait(timeout=5)
                with lock:
                    state["embed"] -= 1
        except BaseException as exc:  # pragma: no cover - diagnostics
            errors.append(exc)

    def rerank_worker() -> None:
        try:
            with limiter.reranker_slot():
                rerank_started.set()
                with lock:
                    state["rerank"] += 1
                    state["rerank_max"] = max(
                        state["rerank_max"], state["rerank"]
                    )
                release.wait(timeout=5)
                with lock:
                    state["rerank"] -= 1
        except BaseException as exc:  # pragma: no cover - diagnostics
            errors.append(exc)

    threads = [
        threading.Thread(target=embedding_worker),
        threading.Thread(target=embedding_worker),
        threading.Thread(target=rerank_worker),
    ]
    for thread in threads:
        thread.start()
    embedding_ready.wait(timeout=5)
    assert rerank_started.wait(timeout=5)
    # Both kinds run concurrently; each kind stays under its own limit.
    assert state["embed_max"] == 2
    assert state["rerank_max"] == 1
    release.set()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors
    snapshot = limiter.snapshot()
    assert snapshot["embedding_calls"] == 2
    assert snapshot["reranker_calls"] == 1


def test_bounded_pool_queue_limit_and_inline_control() -> None:
    async def run() -> None:
        inline = BoundedRequestPool(
            max_workers=1,
            max_queue=1,
            queue_timeout_seconds=0.5,
            mode="inline",
        )
        queued: list[float] = []
        result, queue_ms = await inline.run(
            lambda: "inline",
            on_queued=lambda ms: queued.append(ms),
        )
        assert result == "inline"
        assert queue_ms == 0.0
        assert queued == [0.0]
        inline.shutdown()

        pool = BoundedRequestPool(
            max_workers=1,
            max_queue=1,
            queue_timeout_seconds=0.15,
            mode="pool",
        )
        started = threading.Event()

        def slow() -> str:
            started.set()
            time.sleep(0.35)
            return "ok"

        first = asyncio.create_task(pool.run(slow))
        await asyncio.to_thread(started.wait, 2)
        second = asyncio.create_task(pool.run(slow))
        await asyncio.sleep(0.03)
        third = asyncio.create_task(pool.run(lambda: "third"))
        results = await asyncio.gather(
            first, second, third, return_exceptions=True
        )
        assert results[0] == ("ok", results[0][1])
        assert results[1][0] == "ok"
        assert results[1][1] > 0
        assert isinstance(results[2], QueueFullError)
        snapshot = pool.snapshot()
        assert snapshot["rejected"] == 1
        assert snapshot["completed"] == 2
        pool.shutdown()

    asyncio.run(run())


def test_cancelled_worker_holds_capacity_until_thread_exits():
    async def run():
        pool = BoundedRequestPool(max_workers=1, max_queue=1, queue_timeout_seconds=0.08)
        started = threading.Event()
        finish = threading.Event()

        def block():
            started.set()
            finish.wait(5)

        try:
            running = asyncio.create_task(pool.run(block))
            assert await asyncio.to_thread(started.wait, 2)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
            assert pool.snapshot()["inflight"] == 1
            queued = asyncio.create_task(pool.run(lambda: "queued"))
            async with asyncio.timeout(2):
                while pool.snapshot()["inflight"] < 2:
                    await asyncio.sleep(0.001)
            with pytest.raises(QueueFullError):
                await pool.run(lambda: "overflow")
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            async with asyncio.timeout(2):
                while pool.snapshot()["inflight"] > 1:
                    await asyncio.sleep(0.001)
            assert pool.snapshot()["cancelled"] == 2
            finish.set()
            assert (await pool.run(lambda: "ok"))[0] == "ok"
            assert pool.snapshot()["inflight"] == 0
        finally:
            finish.set()
            pool.shutdown()

    asyncio.run(run())
