"""SSE answer progress stream (task 06).

Only a fully validated ``AnswerResponse`` is emitted as an ``answer`` event;
partial model text never leaves the server.  Every event carries a monotonic
``sequence`` so a later task-10 client can resume/replay from a trace.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
import json
from time import monotonic, perf_counter
import threading
from typing import Any

from fastapi import Request

from app.answer import (
    SYSTEM_PROMPT,
    AnswerCancelled,
    AnswerService,
)
from app.concurrency import BoundedRequestPool, QueueFullError
from app.evidence_gate import mark_model_called
from app.llm import LLMConfigurationError, LLMError


def _sse(event: str, payload: dict[str, Any]) -> str:
    return (
        f"event: {event}\n"
        f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"
    )


async def answer_event_stream(
    *,
    request: Request,
    service: AnswerService,
    request_pool: BoundedRequestPool,
    resolve_async_llm: Callable[[], Awaitable[Any | None]],
    llm_semaphore: asyncio.Semaphore,
    query: str,
    top_k: int | None,
    heartbeat_seconds: float = 15.0,
) -> AsyncIterator[str]:
    """Yield SSE frames for one answer request.

    ``queue`` -> ``retrieve``/``embedding``/``vector``/``bm25``/``merge``/
    ``rerank``/``context`` -> ``gate`` -> ``generate`` -> ``validate`` ->
    ``persist`` -> ``answer`` -> ``done``.
    """
    settings = service.settings
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
    cancel_event = threading.Event()
    sequence = {"value": 0}

    def emit(event: str, data: dict[str, Any]) -> None:
        sequence["value"] += 1
        payload = {"sequence": sequence["value"], **data}
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (event, payload))
        except RuntimeError:
            pass

    def progress(stage: str, status: str, extra: dict[str, Any]) -> None:
        emit(
            "progress",
            {"type": "stage", "stage": stage, "status": status, **extra},
        )

    async def produce() -> None:
        trace_id: str | None = None
        try:
            emit(
                "progress",
                {
                    "type": "stage",
                    "stage": "queue",
                    "status": "started",
                    "trace_id": None,
                },
            )
            queue_box = {"ms": 0.0}

            def on_queued(ms: float) -> None:
                queue_box["ms"] = ms
                emit(
                    "progress",
                    {
                        "type": "stage",
                        "stage": "queue",
                        "status": "completed",
                        "elapsed_ms": ms,
                        "trace_id": None,
                    },
                )

            prepared, _queue_ms = await request_pool.run(
                lambda: service.prepare(
                    query,
                    top_k=top_k,
                    progress=progress,
                    cancel_check=cancel_event.is_set,
                    queue_ms=queue_box["ms"],
                    persist_retrieval=True,
                ),
                on_queued=on_queued,
            )
            trace_id = prepared.trace.trace_id
            if prepared.early_response is not None:
                emit("answer", prepared.early_response.model_dump(mode="json"))
                emit(
                    "done",
                    {
                        "trace_id": trace_id,
                        "answer_id": prepared.early_response.answer_id,
                        "cancelled": False,
                    },
                )
                return

            gate = prepared.gate
            if gate is not None:
                gate = mark_model_called(gate, called=True)
            emit(
                "progress",
                {
                    "type": "stage",
                    "stage": "generate",
                    "status": "started",
                    "trace_id": trace_id,
                },
            )
            llm_started = perf_counter()
            try:
                async_client = await resolve_async_llm()
                if async_client is not None:
                    await llm_semaphore.acquire()
                    try:
                        completion = await async_client.acomplete(
                            system_prompt=SYSTEM_PROMPT,
                            user_prompt=service._build_user_prompt(
                                prepared.trace
                            ),
                        )
                    finally:
                        llm_semaphore.release()
                else:
                    completion, _ = await request_pool.run(
                        lambda: service._resolve_llm_client().complete(
                            system_prompt=SYSTEM_PROMPT,
                            user_prompt=service._build_user_prompt(
                                prepared.trace
                            ),
                        )
                    )
            except Exception as exc:
                llm_ms = (perf_counter() - llm_started) * 1000.0
                if isinstance(exc, (LLMError, LLMConfigurationError)):
                    try:
                        service.record_llm_failure(
                            prepared,
                            gate=gate,
                            llm_ms=llm_ms,
                            error=exc,
                            progress=progress,
                        )
                    except Exception:
                        pass
                emit(
                    "error",
                    {"detail": str(exc), "trace_id": trace_id},
                )
                emit(
                    "done",
                    {"trace_id": trace_id, "cancelled": False},
                )
                return

            llm_ms = (perf_counter() - llm_started) * 1000.0
            emit(
                "progress",
                {
                    "type": "stage",
                    "stage": "generate",
                    "status": "completed",
                    "elapsed_ms": llm_ms,
                    "trace_id": trace_id,
                },
            )
            if cancel_event.is_set():
                try:
                    service._cancel(
                        prepared.trace,
                        gate,
                        prepared.started_at,
                        progress,
                        token_usage=completion.token_usage(settings),
                        extra_timings={"llm_generation": llm_ms},
                    )
                except AnswerCancelled as exc:
                    emit(
                        "error",
                        {
                            "detail": "request cancelled",
                            "trace_id": exc.trace_id,
                        },
                    )
                    emit(
                        "done",
                        {
                            "trace_id": exc.trace_id,
                            "cancelled": True,
                        },
                    )
                    return

            response, _ = await request_pool.run(
                lambda: service.finalize(
                    prepared,
                    completion,
                    llm_ms=llm_ms,
                    progress=progress,
                    gate=gate,
                )
            )
            emit("answer", response.model_dump(mode="json"))
            emit(
                "done",
                {
                    "trace_id": response.trace_id,
                    "answer_id": response.answer_id,
                    "cancelled": False,
                },
            )
        except AnswerCancelled as exc:
            emit(
                "error",
                {"detail": "request cancelled", "trace_id": exc.trace_id},
            )
            emit(
                "done",
                {"trace_id": exc.trace_id, "cancelled": True},
            )
        except QueueFullError as exc:
            emit("error", {"detail": str(exc), "trace_id": trace_id})
            emit("done", {"trace_id": trace_id, "cancelled": False})
        except Exception as exc:
            emit(
                "error",
                {
                    "detail": str(exc),
                    "trace_id": trace_id or service.last_trace_id,
                },
            )
            emit(
                "done",
                {
                    "trace_id": trace_id or service.last_trace_id,
                    "cancelled": False,
                },
            )

    producer = asyncio.create_task(produce())
    last_ping = monotonic()
    try:
        while True:
            try:
                event, payload = await asyncio.wait_for(
                    queue.get(),
                    timeout=0.2,
                )
            except TimeoutError:
                if await request.is_disconnected():
                    cancel_event.set()
                    break
                if monotonic() - last_ping >= heartbeat_seconds:
                    last_ping = monotonic()
                    yield ": ping\n\n"
                continue
            yield _sse(event, payload)
            if event == "done":
                break
            if await request.is_disconnected():
                cancel_event.set()
                break
    except asyncio.CancelledError:
        cancel_event.set()
        raise
    finally:
        cancel_event.set()
        if not producer.done():
            try:
                await asyncio.wait_for(
                    asyncio.shield(producer),
                    timeout=1.0,
                )
            except Exception:
                producer.cancel()
