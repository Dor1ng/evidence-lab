"""Bounded request execution and inference concurrency controls (task 06)."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import BoundedSemaphore, Lock
from time import perf_counter
from typing import Any, Iterator


class QueueFullError(RuntimeError):
    """Raised when the bounded request queue cannot accept more work."""


class InlineExecution:
    """Placeholder for ``request_execution_mode=inline`` (pre-task-06)."""


class BoundedRequestPool:
    """Bounded worker pool with a finite waiting queue and queue timeout.

    The semaphore counts both running and queued requests.  When all
    ``workers + queue_limit`` slots are occupied, new requests fail fast with
    :class:`QueueFullError` instead of growing an unbounded executor queue.
    ``inline`` mode intentionally executes on the event loop for the
    before/after load-test control.
    """

    def __init__(
        self,
        *,
        max_workers: int,
        max_queue: int,
        queue_timeout_seconds: float,
        mode: str = "pool",
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if max_queue < 1:
            raise ValueError("max_queue must be at least 1")
        self.max_workers = int(max_workers)
        self.max_queue = int(max_queue)
        self.queue_timeout_seconds = float(queue_timeout_seconds)
        self.mode = mode
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="evidence-request",
        )
        self._slots = asyncio.Semaphore(max_workers + max_queue)
        self._lock = Lock()
        self._stats = {
            "submitted": 0,
            "completed": 0,
            "rejected": 0,
            "cancelled": 0,
            "inflight": 0,
            "failed": 0,
            "queue_ms_total": 0.0,
            "queue_ms_max": 0.0,
        }

    async def run(
        self,
        func: Any,
        *args: Any,
        on_queued: Any | None = None,
        **kwargs: Any,
    ) -> tuple[Any, float]:
        """Run ``func`` and return ``(result, queue_wait_ms)``.

        ``on_queued`` (if supplied) is called with the measured queue wait
        immediately before the worker starts; endpoints use it to pass queue
        timing into the trace/timings without blocking the event loop.
        """
        with self._lock:
            self._stats["submitted"] += 1
        if self.mode == "inline":
            if on_queued is not None:
                try:
                    on_queued(0.0)
                except Exception:
                    pass
            try:
                result = func(*args, **kwargs)
            except Exception:
                with self._lock:
                    self._stats["failed"] += 1
                raise
            with self._lock:
                self._stats["completed"] += 1
            return result, 0.0

        started = perf_counter()
        try:
            await asyncio.wait_for(
                self._slots.acquire(),
                timeout=self.queue_timeout_seconds,
            )
        except asyncio.CancelledError:
            with self._lock:
                self._stats["cancelled"] += 1
            raise
        except TimeoutError as exc:
            with self._lock:
                self._stats["rejected"] += 1
            raise QueueFullError(
                "request queue is full; try again later"
            ) from exc
        loop = asyncio.get_running_loop()
        queue_state = {"ms": 0.0}

        def runner() -> Any:
            # Queue wait is measured from admission until the worker really
            # starts executing, so it includes both admission-slot wait and
            # executor backlog wait.  This is what a caller experiences as
            # "queued"; queue_timeout_seconds bounds admission only.
            worker_started = perf_counter()
            actual_queue_ms = (worker_started - started) * 1000.0
            queue_state["ms"] = actual_queue_ms
            with self._lock:
                self._stats["queue_ms_total"] += actual_queue_ms
                self._stats["queue_ms_max"] = max(
                    self._stats["queue_ms_max"],
                    actual_queue_ms,
                )
            if on_queued is not None:
                try:
                    on_queued(actual_queue_ms)
                except Exception:
                    pass
            return func(*args, **kwargs)

        # Only the executor knows whether cancellation stopped a queued job
        # or left a running thread behind. Release exactly once on completion.
        def finished(_future: Any) -> None:
            with self._lock:
                self._stats["inflight"] -= 1
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._slots.release)

        try:
            work = self._executor.submit(runner)
        except Exception:
            self._slots.release()
            with self._lock:
                self._stats["failed"] += 1
            raise
        with self._lock:
            self._stats["inflight"] += 1
        work.add_done_callback(finished)
        try:
            result = await asyncio.wrap_future(work)
        except asyncio.CancelledError:
            with self._lock:
                self._stats["cancelled"] += 1
            raise
        except Exception:
            with self._lock:
                self._stats["failed"] += 1
            raise
        with self._lock:
            self._stats["completed"] += 1
        return result, queue_state["ms"]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
        return {
            "mode": self.mode,
            "workers": self.max_workers,
            "queue_limit": self.max_queue,
            "capacity": self.max_workers + self.max_queue,
            "queue_timeout_seconds": self.queue_timeout_seconds,
            **stats,
            "queue_ms_avg": (
                stats["queue_ms_total"] / stats["completed"]
                if stats["completed"]
                else 0.0
            ),
        }

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=False)


class InferenceLimiter:
    """Independent concurrency limits for embedding and reranker inference.

    The API runs retrieval inside the request worker pool; these semaphores
    prevent that pool from launching more model calls than the CPU/model can
    handle.  ``snapshot`` exposes wait statistics for task-06 reports.
    """

    def __init__(
        self,
        *,
        embedding_max: int,
        reranker_max: int,
    ) -> None:
        if embedding_max < 1 or reranker_max < 1:
            raise ValueError("inference limits must be at least 1")
        self.embedding_max = int(embedding_max)
        self.reranker_max = int(reranker_max)
        self._embedding = BoundedSemaphore(self.embedding_max)
        self._reranker = BoundedSemaphore(self.reranker_max)
        self._lock = Lock()
        self._stats = {
            "embedding_calls": 0,
            "embedding_wait_ms": 0.0,
            "embedding_wait_max_ms": 0.0,
            "reranker_calls": 0,
            "reranker_wait_ms": 0.0,
            "reranker_wait_max_ms": 0.0,
        }

    @contextmanager
    def embedding_slot(self) -> Iterator[float]:
        started = perf_counter()
        self._embedding.acquire()
        wait_ms = (perf_counter() - started) * 1000.0
        with self._lock:
            self._stats["embedding_calls"] += 1
            self._stats["embedding_wait_ms"] += wait_ms
            self._stats["embedding_wait_max_ms"] = max(
                self._stats["embedding_wait_max_ms"],
                wait_ms,
            )
        try:
            yield wait_ms
        finally:
            self._embedding.release()

    @contextmanager
    def reranker_slot(self) -> Iterator[float]:
        started = perf_counter()
        self._reranker.acquire()
        wait_ms = (perf_counter() - started) * 1000.0
        with self._lock:
            self._stats["reranker_calls"] += 1
            self._stats["reranker_wait_ms"] += wait_ms
            self._stats["reranker_wait_max_ms"] = max(
                self._stats["reranker_wait_max_ms"],
                wait_ms,
            )
        try:
            yield wait_ms
        finally:
            self._reranker.release()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            stats = dict(self._stats)
        return {
            "embedding_max_concurrency": self.embedding_max,
            "reranker_max_concurrency": self.reranker_max,
            **stats,
            "embedding_wait_avg_ms": (
                stats["embedding_wait_ms"] / stats["embedding_calls"]
                if stats["embedding_calls"]
                else 0.0
            ),
            "reranker_wait_avg_ms": (
                stats["reranker_wait_ms"] / stats["reranker_calls"]
                if stats["reranker_calls"]
                else 0.0
            ),
        }


class NullLimiter:
    """No-op limiter for direct sync CLI/tests."""

    @contextmanager
    def embedding_slot(self) -> Iterator[float]:
        yield 0.0

    @contextmanager
    def reranker_slot(self) -> Iterator[float]:
        yield 0.0

    def snapshot(self) -> dict[str, Any]:
        return {}
