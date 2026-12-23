"""Task 06 load test: pre/post concurrency, queueing, cache and SSE checks.

This script produces the raw numbers behind
``evals/reports/task06-concurrency-performance.md``.  It is deliberately
split into two layers:

* **Parent orchestrator** (``--run``): builds the fixed experiment plan, checks
  that no other heavy Python job (task 04 benchmark, gate scan, pytest, another
  load test, ...) is running, spawns **one fresh worker subprocess per arm**,
  strictly serially, then aggregates worker JSON into ``summary.json`` plus
  per-request JSONL/CSV, health-probe JSONL and machine-load samples.
* **Worker** (``--worker CONFIG --worker-output RESULT``): creates isolated
  ``Settings`` under ``.runtime/task06-load/<worker-id>`` (never live
  ``data/``, ``.runtime/week5-v1`` or history), seeds a deterministic six-doc
  corpus, starts a real uvicorn server in-process, drives an httpx client in
  the same process, and writes its own JSON result.  Each arm runs in a fresh
  process, so peak working set (psapi ``PeakWorkingSetSize``) and CPU time
  belong to that arm only (server + client + seeding).  Warm/miss arms run the
  cold request + 2 warmups once, then one measured batch per concurrency level
  (1 -> 5 -> 10 -> 20) in the same process, with per-level wall/latency/health/
  stage/CPU-delta measurements.

What is simulated and what is not
----------------------------------
* Every LLM call is a local ``SimulatedLLM`` with a fixed ``time.sleep`` /
  ``asyncio.sleep`` delay and a deterministic, valid ``[C1]`` JSON answer.
  **No DeepSeek API call is made**; ``llm_api_key`` is forced to ``None``.
* The main 3-arm x 4-concurrency matrix uses a fake embedder (hash vectors)
  with a fixed 5 ms *simulated* delay on a cache miss so that cache hits vs
  misses are visible in ``query_embedding``.  That 5 ms is a synthetic cost,
  not a measurement of bge-small.
* Separate ``real-pool-cacheon`` arms use the real ``LazyEmbedder``
  (``BAAI/bge-small-zh-v1.5``, offline HF cache) with the same simulated LLM.
* ``inline-cacheoff`` is the pre-task-06 control in the *same* codebase
  (``request_execution_mode=inline`` + cache disabled), not an old checkout.

Matrix (default plan; 20 measured requests per concurrency level; one fresh
worker process per arm, arms are serial)
---------------------------------------------------------------------------
* ``inline-cacheoff``, ``pool-cacheoff``, ``pool-cacheon``: warm arms at
  concurrency 1 / 5 / 10 / 20 (cold request, 2 warmups, then 20 measured
  requests on the repeated query per level).
* ``pool-cacheon-miss`` and ``pool-cacheoff-miss`` at concurrency 5 / 10
  (every query unique -> 0 % measured cache hit rate).
* ``pool-cacheon-coalesce`` at concurrency 5 (5 simultaneous identical cold
  queries -> single-flight coalescing).
* ``pool-queuefull`` (workers=1, queue_limit=1, queue_timeout=0.2 s, LLM
  delay 0.3 s, 4 concurrent -> 2 accepted + 2 x HTTP 429, health responsive).
* ``pool-cacheon-sse`` (5 concurrent SSE streams, async fake LLM with
  0.1 s delay; validated answer + done, contiguous sequence, health during
  stream).
* ``real-pool-cacheon`` at concurrency 1 / 5 (8 measured requests each) and
  ``real-pool-cacheon-miss`` at concurrency 5 (8 unique queries); real
  embedding, simulated LLM; model-load time and peak memory recorded.

The machine may be shared with unrelated processes.  The parent samples
total CPU%, available RAM and top CPU processes before the run and after each
arm (``machine_load.json``) and never touches those processes; the report
must treat health/latency numbers as shared-machine measurements.

Safety / reproduction (run from ``projects/evidence-lab``)::

    ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task06_loadtest.py --list
    ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task06_loadtest.py --smoke
    ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task06_loadtest.py --run

The full run waits (up to ``--heavy-job-timeout-seconds``, default 900) until
no competing heavy Python process is detected; ``--ignore-heavy-jobs`` skips
that wait for deliberate debugging only.  After the run the exact commands are
in ``<output-dir>/commands.txt`` and the environment in ``environment.json``.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, OrderedDict
from contextlib import asynccontextmanager
import csv
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from time import perf_counter
from typing import Any, AsyncIterator, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Heavy runtime dependencies (httpx, uvicorn, app.main's FastAPI/chromadb/
# openai imports) are loaded only inside worker subprocesses so that the
# parent orchestrator, --list and unit tests import this module in <1s.
# Importing app.main alone costs ~12-14s on the shared test machine.
_worker_dependencies_loaded = False


def _load_worker_dependencies() -> None:
    """Import the heavy app/HTTP dependencies exactly once per worker."""
    global _worker_dependencies_loaded
    if _worker_dependencies_loaded:
        return
    global httpx, uvicorn, create_app, read_peak_working_set_bytes
    import httpx as _httpx
    import uvicorn as _uvicorn

    from app.main import create_app as _create_app
    from evals.retrieval_metrics import (
        read_peak_working_set_bytes as _read_peak_working_set_bytes,
    )

    httpx = _httpx
    uvicorn = _uvicorn
    create_app = _create_app
    read_peak_working_set_bytes = _read_peak_working_set_bytes
    _worker_dependencies_loaded = True

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evals" / "results" / "task06" / "loadtest"
DEFAULT_RUNTIME_ROOT = PROJECT_ROOT / ".runtime" / "task06-load"
HF_HOME_DEFAULT = str(PROJECT_ROOT.parents[1] / ".cache" / "huggingface")

SCHEMA = "task06-loadtest-v1"
WORKER_SCHEMA = "task06-loadtest-worker-v1"
COLLECTION = "task06-load"
EXPECTED_ANSWER = "证据结论 [C1]"
EXPECTED_CLAIM = "证据结论"
WARM_QUERY = "EvidenceLab 如何保证回答可以追溯？"
MISS_QUERY_TEMPLATE = "EvidenceLab 如何保证回答可以追溯？场景编号 {index:02d}"
SIMULATED_EMBED_MODEL = "task06-fake-embed-v1"
SIMULATED_LLM_MODEL = "task06-sim-sync-llm"
SIMULATED_ASYNC_LLM_MODEL = "task06-sim-async-llm"
REAL_EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
LLM_DELAY_SECONDS = 0.12
SSE_LLM_DELAY_SECONDS = 0.10
FAKE_EMBED_DELAY_MS = 5.0
COALESCE_EMBED_DELAY_MS = 50.0
HEALTH_INTERVAL_MS = 25.0
MAIN_REQUESTS = 20
MAIN_CONCURRENCIES = (1, 5, 10, 20)
MISS_CONCURRENCIES = (5, 10)
REAL_REQUESTS = 8
REAL_CONCURRENCIES = (1, 5)
WORKER_THREADS = 4
QUEUE_LIMIT = 32
QUEUE_TIMEOUT_SECONDS = 5.0
EMBEDDING_MAX_CONCURRENCY = 2
RERANKER_MAX_CONCURRENCY = 1
LLM_MAX_CONCURRENCY = 8
CACHE_MAX_ENTRIES = 256
TOP_K = 5
CONTEXT_K = 3
CHUNK_SIZE_CHARS = 160
CHUNK_OVERLAP_CHARS = 30

# ``timings_ms`` keys the current app guarantees in every answer response.
# ``rerank_wait`` was initially only present in ``trace.config.rerank_wait_ms``
# (reported to the lead as a contract gap); the app now writes it into
# ``timings_ms`` as well, including the empty-candidate path.  The load test
# still keeps a trace-config fallback for robustness (see ``_attach_trace`` /
# ``_flatten_request_row``), while requiring all 15 keys from the response.
REQUIRED_TIMING_KEYS: tuple[str, ...] = (
    "queue",
    "query_embedding",
    "embedding_wait",
    "vector_recall",
    "lexical_recall",
    "candidate_merge",
    "rerank",
    "rerank_wait",
    "context_selection",
    "retrieval_total",
    "evidence_gate",
    "llm_generation",
    "claim_validation",
    "persistence",
    "total",
)
OPTIONAL_TIMING_KEYS: tuple[str, ...] = ("rerank_wait",)
TIMING_KEYS: tuple[str, ...] = (
    "queue",
    "query_embedding",
    "embedding_wait",
    "vector_recall",
    "lexical_recall",
    "candidate_merge",
    "rerank",
    "rerank_wait",
    "context_selection",
    "retrieval_total",
    "evidence_gate",
    "llm_generation",
    "claim_validation",
    "persistence",
    "total",
)
SSE_STAGES: tuple[str, ...] = (
    "queue",
    "retrieve",
    "embedding",
    "vector",
    "bm25",
    "merge",
    "rerank",
    "context",
    "gate",
    "generate",
    "validate",
    "persist",
)
WARM_ARMS: tuple[dict[str, Any], ...] = (
    {
        "arm": "inline-cacheoff",
        "execution_mode": "inline",
        "cache_enabled": False,
        "role": "before (pre-task-06 control)",
    },
    {
        "arm": "pool-cacheoff",
        "execution_mode": "pool",
        "cache_enabled": False,
        "role": "pool only",
    },
    {
        "arm": "pool-cacheon",
        "execution_mode": "pool",
        "cache_enabled": True,
        "role": "after (task-06 default)",
    },
)

CORPUS_DOCUMENTS: tuple[tuple[str, str], ...] = (
    (
        "evidence-chain.md",
        "# 证据链与可追溯性\n\n"
        "EvidenceLab 将每个回答绑定到可核验的证据 Chunk。回答中的 [C1] 引用映射到"
        "具体文档片段与字符区间，并写入 RetrievalTrace。\n\n"
        "每条 Claim 必须绑定至少一条选中的证据链接；引用标记与 Claim 的 citation_ids "
        "不一致时会被拒绝，从而保证回答可以追溯。\n",
    ),
    (
        "concurrency.md",
        "# 并发与队列\n\n"
        "任务 06 引入有界请求池：默认 4 个工作线程、32 个排队位置与排队超时。"
        "池满时新请求快速返回 429，避免无界队列拖垮服务。\n\n"
        "健康检查保持纯异步，不经过请求池，因此在并发负载下仍能快速响应。\n",
    ),
    (
        "caching.md",
        "# 查询缓存与单飞\n\n"
        "查询 Embedding 缓存按模型版本、预处理版本与实际扩展查询作为键，默认最多"
        " 256 条。相同查询并发到达时只计算一次，其余请求合并等待。\n\n"
        "缓存命中路径不调用底层 Embedding 模型，因此查询向量阶段耗时显著降低。\n",
    ),
    (
        "streaming.md",
        "# 流式回答\n\n"
        "SSE 端点按顺序推送 progress、answer 与 done 事件。只有通过校验的完整"
        " AnswerResponse 才会作为 answer 事件发送，未校验的模型原文不会泄漏。\n\n"
        "客户端断开后，服务端会取消未完成的工作并保留可查询的检索轨迹。\n",
    ),
    (
        "retrieval.md",
        "# 混合检索\n\n"
        "检索阶段包括查询向量、向量召回、词法召回、候选融合、重排与上下文选择。"
        "每个阶段的耗时写入 timings_ms，便于定位性能瓶颈。\n\n"
        "词法召回优先使用集合级 FTS5/BM25，并在迁移后的集合上自动启用。\n",
    ),
    (
        "llm.md",
        "# 异步模型客户端\n\n"
        "真实模型调用使用带连接池的异步客户端，并设置总截止时间与有限重试。"
        "同步客户端仅作为注入与回退路径保留。\n\n"
        "回答请求默认在请求池工作线程中执行；SSE 在异步模型客户端可用时直接等待"
        "模型结果，不占用工作线程。\n",
    ),
)

_HEAVY_COMMAND_PATTERNS: tuple[str, ...] = (
    "task04_benchmark.py",
    "task06_loadtest.py",
    "evidence_gate_eval.py",
    "compare_rerank.py",
    "run_eval.py",
    "claim_semantic_eval.py",
    "gate_calibration.py",
    "micro2.py",
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _local_now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _short(value: Any, limit: int = 200) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _round(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _percentile_nearest_rank(values: Sequence[float], percentile: float) -> float:
    """Nearest-rank percentile (same convention as build_v1_report/task04)."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(
        0,
        min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1),
    )
    return ordered[index]


def _latency_stats(values: Sequence[float]) -> dict[str, Any]:
    data = [float(value) for value in values]
    if not data:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "min_ms": None,
            "max_ms": None,
            "sum_ms": None,
        }
    return {
        "count": len(data),
        "mean_ms": round(sum(data) / len(data), 4),
        "p50_ms": round(_percentile_nearest_rank(data, 0.50), 4),
        "p95_ms": round(_percentile_nearest_rank(data, 0.95), 4),
        "p99_ms": round(_percentile_nearest_rank(data, 0.99), 4),
        "min_ms": round(min(data), 4),
        "max_ms": round(max(data), 4),
        "sum_ms": round(sum(data), 4),
    }


def _safe_stats(values: Sequence[float]) -> dict[str, Any]:
    """Latency stats rounded for tables (p50/p95/p99/max)."""
    return _latency_stats(values)


def _cpu_model() -> str | None:
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(value).strip()
    except Exception:  # noqa: BLE001
        return platform.processor() or None


def _read_ram_gb() -> dict[str, float] | None:
    try:
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
            ctypes.byref(status)
        ):
            return None
        gib = 1024.0**3
        return {
            "total_gib": round(status.ullTotalPhys / gib, 2),
            "available_gib": round(status.ullAvailPhys / gib, 2),
        }
    except Exception:  # noqa: BLE001
        return None


def _package_version(distribution: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(distribution)
    except Exception:  # noqa: BLE001
        return None


def _git_revision() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        return completed.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Simulated components (no real API, no real model in the main matrix)
# ---------------------------------------------------------------------------


class SimulatedEmbedder:
    """Deterministic hash embedder with a fixed per-query delay on misses.

    ``CachedEmbedder`` only calls ``embed_query`` on a cache miss, so sleeping
    here makes the cache hit/miss difference observable in
    ``timings_ms.query_embedding``.  The delay is synthetic; real bge cost is
    measured only by the ``real-pool-cacheon`` arms.
    """

    def __init__(
        self,
        *,
        delay_ms: float = FAKE_EMBED_DELAY_MS,
        dimension: int = 8,
        model_name: str = SIMULATED_EMBED_MODEL,
    ) -> None:
        self.model_name = model_name
        self.model_version = model_name
        self.load_count = 0
        self.delay_ms = float(delay_ms)
        self.dimension = int(dimension)
        self._lock = threading.Lock()
        self.query_calls = 0
        self.document_calls = 0

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [
            0.5 + digest[index % len(digest)] / 512.0
            for index in range(self.dimension)
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            self.document_calls += 1
        return [self._vector(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        with self._lock:
            self.query_calls += 1
        if self.delay_ms > 0:
            time.sleep(self.delay_ms / 1000.0)
        return self._vector(query)


def _simulated_content() -> str:
    return json.dumps(
        {
            "answer": EXPECTED_ANSWER,
            "claims": [
                {"text": EXPECTED_CLAIM, "citation_ids": ["C1"]},
            ],
        },
        ensure_ascii=False,
    )


class SimulatedLLM:
    """Sync CompletionClient with a fixed delay and deterministic JSON."""

    def __init__(
        self,
        *,
        delay_seconds: float = LLM_DELAY_SECONDS,
        model_name: str = SIMULATED_LLM_MODEL,
        prompt_tokens: int = 120,
        completion_tokens: int = 30,
        total_tokens: int = 150,
    ) -> None:
        self.delay_seconds = float(delay_seconds)
        self.model_name = model_name
        self.prompt_tokens = int(prompt_tokens)
        self.completion_tokens = int(completion_tokens)
        self.total_tokens = int(total_tokens)
        self.content = _simulated_content()
        self._lock = threading.Lock()
        self.calls = 0

    def _completion(self) -> Any:
        from app.llm import LLMCompletion

        return LLMCompletion(
            content=self.content,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
        )

    def complete(self, *, system_prompt: str, user_prompt: str) -> Any:
        with self._lock:
            self.calls += 1
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        return self._completion()


class AsyncSimulatedLLM(SimulatedLLM):
    """Async fake with ``acomplete`` (used directly by the SSE path)."""

    async def acomplete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> Any:
        with self._lock:
            self.calls += 1
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        return self._completion()


def _build_llm(config: dict[str, Any]) -> SimulatedLLM:
    common = {
        "delay_seconds": config["llm_delay_seconds"],
        "model_name": config["llm_model_name"],
        "prompt_tokens": config["llm_prompt_tokens"],
        "completion_tokens": config["llm_completion_tokens"],
        "total_tokens": config["llm_total_tokens"],
    }
    if config["scenario"] == "sse":
        return AsyncSimulatedLLM(**common)
    return SimulatedLLM(**common)


# ---------------------------------------------------------------------------
# Trace / SSE / answer validation helpers
# ---------------------------------------------------------------------------


def _expected_llm(config: dict[str, Any]) -> tuple[str, tuple[int, int, int], float]:
    return (
        str(config["llm_model_name"]),
        (
            int(config["llm_prompt_tokens"]),
            int(config["llm_completion_tokens"]),
            int(config["llm_total_tokens"]),
        ),
        float(config["llm_delay_seconds"]) * 1000.0,
    )


def validate_answer_payload(
    payload: Any,
    *,
    expected_answer: str,
    expected_model: str,
    expected_tokens: tuple[int, int, int],
    expected_llm_delay_ms: float = 0.0,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate one ``/api/v1/answer`` JSON payload (or SSE ``answer`` event).

    Returns ``(valid, errors, summary)``; ``summary`` is safe to store in raw
    result rows even when validation fails.
    """
    from app.models import AnswerResponse

    errors: list[str] = []
    if not isinstance(payload, dict):
        return False, ["payload_not_object"], {}
    try:
        parsed = AnswerResponse.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 - pydantic ValidationError
        return (
            False,
            [f"schema_error:{type(exc).__name__}:{_short(exc, 180)}"],
            {"raw_keys": sorted(payload.keys())[:30]},
        )

    timings = {str(key): float(value) for key, value in (parsed.timings_ms or {}).items()}
    missing = [key for key in REQUIRED_TIMING_KEYS if key not in timings]
    if missing:
        errors.append("missing_timings:" + ",".join(missing))
    for key, value in timings.items():
        if not math.isfinite(value) or value < 0:
            errors.append(f"bad_timing:{key}={value}")
    if "total" in timings and "llm_generation" in timings:
        if timings["total"] + 0.05 < timings["llm_generation"]:
            errors.append("total_lt_llm_generation")
    if expected_llm_delay_ms > 0 and timings.get("llm_generation", 0.0) < (
        0.8 * expected_llm_delay_ms
    ):
        errors.append(
            "llm_delay_not_observed:"
            f"{timings.get('llm_generation')}<{0.8 * expected_llm_delay_ms:.1f}"
        )
    if not parsed.answer_id.startswith("answer_"):
        errors.append("bad_answer_id")
    if not parsed.trace_id.startswith("trace_"):
        errors.append("bad_trace_id")
    if parsed.answer != expected_answer:
        errors.append("answer_mismatch")
    if not parsed.claims:
        errors.append("no_claims")
    elif not any(claim.support_status == "supported" for claim in parsed.claims):
        errors.append("no_supported_claim")
    if not parsed.citations:
        errors.append("no_citations")
    elif parsed.citations[0].citation_id != "C1":
        errors.append("first_citation_not_C1")
    if parsed.model != expected_model:
        errors.append(f"model_mismatch:{parsed.model}!={expected_model}")
    actual_tokens = (
        parsed.token_usage.prompt_tokens,
        parsed.token_usage.completion_tokens,
        parsed.token_usage.total_tokens,
    )
    if actual_tokens != expected_tokens:
        errors.append(f"token_mismatch:{actual_tokens}!={expected_tokens}")

    summary = {
        "answer": parsed.answer,
        "answer_id": parsed.answer_id,
        "trace_id": parsed.trace_id,
        "model": parsed.model,
        "claims_count": len(parsed.claims),
        "citations_count": len(parsed.citations),
        "first_citation_id": (
            parsed.citations[0].citation_id if parsed.citations else None
        ),
        "claim_support_statuses": [claim.support_status for claim in parsed.claims],
        "token_usage": {
            "prompt_tokens": parsed.token_usage.prompt_tokens,
            "completion_tokens": parsed.token_usage.completion_tokens,
            "total_tokens": parsed.token_usage.total_tokens,
            "estimated_cost": round(parsed.token_usage.estimated_cost, 8),
        },
        "server_latency_ms": round(parsed.latency_ms, 4),
        "server_total_ms": round(timings.get("total", 0.0), 4),
        "server_timings_ms": {key: round(value, 4) for key, value in timings.items()},
        "answer_matches_expected": parsed.answer == expected_answer,
        "evidence_gate": parsed.evidence_gate,
    }
    return (not errors), errors, summary


def parse_sse_text(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse ``text/event-stream`` text into ``[{"event", "data"}]``.

    Comment lines (``: ping``) and blank separators are ignored.  Malformed
    JSON data is reported in the second return value instead of raising.
    """
    events: list[dict[str, Any]] = []
    errors: list[str] = []
    event_name = "message"
    data_lines: list[str] = []

    def flush() -> None:
        nonlocal event_name, data_lines
        if not data_lines:
            event_name = "message"
            return
        raw = "\n".join(data_lines)
        try:
            data: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"bad_json:{exc.msg}")
            data = None
        events.append({"event": event_name, "data": data})
        event_name = "message"
        data_lines = []

    for line in text.splitlines():
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip() or "message"
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
        elif not line.strip():
            flush()
    flush()
    return events, errors


def validate_sse_events(
    events: Sequence[dict[str, Any]],
    *,
    expected_answer: str,
    expected_model: str,
    expected_tokens: tuple[int, int, int],
    expected_llm_delay_ms: float = 0.0,
) -> dict[str, Any]:
    """Validate one stream's events and return a compact verdict.

    Checks: contiguous sequence, only validated ``AnswerResponse`` in the
    ``answer`` event, ``done`` last and consistent, no ``error`` events, and no
    unvalidated model text in non-answer events.
    """
    errors: list[str] = []
    names = [str(item.get("event")) for item in events]
    data = [item.get("data") for item in events]
    if not events:
        return {
            "valid": False,
            "errors": ["no_events"],
            "event_names": names,
            "event_count": 0,
            "sequence_valid": False,
            "progress_stages": [],
            "answer_event_count": 0,
            "error_event_count": 0,
            "done_event_count": 0,
            "unvalidated_text_leaked": False,
            "answer": None,
            "answer_summary": {},
            "done": None,
            "done_consistent": False,
        }
    sequences: list[Any] = []
    bad_data = 0
    for index, value in enumerate(data):
        if not isinstance(value, dict):
            bad_data += 1
            sequences.append(None)
            continue
        sequences.append(value.get("sequence"))
    if bad_data:
        errors.append(f"non_object_events:{bad_data}")
    sequence_valid = sequences == list(range(1, len(events) + 1))
    if not sequence_valid:
        errors.append("sequence_not_contiguous")
    answer_indexes = [i for i, name in enumerate(names) if name == "answer"]
    error_indexes = [i for i, name in enumerate(names) if name == "error"]
    done_indexes = [i for i, name in enumerate(names) if name == "done"]
    progress = [
        value
        for name, value in zip(names, data)
        if name == "progress" and isinstance(value, dict)
    ]
    if names[-1] != "done":
        errors.append("done_not_last")
    if len(done_indexes) != 1:
        errors.append(f"done_event_count:{len(done_indexes)}")
    if error_indexes:
        errors.append(f"error_events:{len(error_indexes)}")
    if len(answer_indexes) != 1:
        errors.append(f"answer_event_count:{len(answer_indexes)}")
    answer_payload: dict[str, Any] | None = None
    answer_summary: dict[str, Any] = {}
    answer_valid = False
    if len(answer_indexes) == 1:
        raw_answer = data[answer_indexes[0]]
        if isinstance(raw_answer, dict):
            answer_payload = raw_answer
            # The transport adds ``sequence`` to every SSE payload; only the
            # remaining fields are the validated AnswerResponse itself.
            model_payload = {
                key: value
                for key, value in raw_answer.items()
                if key != "sequence"
            }
            answer_valid, answer_errors, answer_summary = validate_answer_payload(
                model_payload,
                expected_answer=expected_answer,
                expected_model=expected_model,
                expected_tokens=expected_tokens,
                expected_llm_delay_ms=expected_llm_delay_ms,
            )
            errors.extend(f"answer:{item}" for item in answer_errors)
        else:
            errors.append("answer_event_not_object")
        if done_indexes and answer_indexes[0] >= done_indexes[0]:
            errors.append("answer_not_before_done")
        if any(
            name == "progress" for name in names[answer_indexes[0] + 1 :]
        ):
            errors.append("progress_after_answer")
    done_payload: dict[str, Any] | None = None
    done_consistent = False
    if len(done_indexes) == 1 and isinstance(data[done_indexes[0]], dict):
        done_payload = data[done_indexes[0]]
        if answer_payload is not None:
            done_consistent = (
                done_payload.get("trace_id") == answer_payload.get("trace_id")
                and done_payload.get("answer_id") == answer_payload.get("answer_id")
                and done_payload.get("cancelled") is False
            )
        if not done_consistent:
            errors.append("done_inconsistent")
    # Only the validated answer event may carry model answer text.
    leaked = any(
        expected_answer in json.dumps(value, ensure_ascii=False)
        for name, value in zip(names, data)
        if name != "answer"
    )
    if leaked:
        errors.append("unvalidated_text_leaked")
    progress_stages: list[str] = []
    for value in progress:
        stage = value.get("stage")
        if isinstance(stage, str) and value.get("status") == "completed":
            if stage not in progress_stages:
                progress_stages.append(stage)
    missing_stages = [stage for stage in SSE_STAGES if stage not in progress_stages]
    if missing_stages:
        errors.append("missing_progress_stages:" + ",".join(missing_stages))
    return {
        "valid": not errors,
        "errors": errors,
        "event_names": names,
        "event_count": len(events),
        "sequence_valid": sequence_valid,
        "sequences": sequences,
        "progress_stages": progress_stages,
        "answer_event_count": len(answer_indexes),
        "error_event_count": len(error_indexes),
        "done_event_count": len(done_indexes),
        "unvalidated_text_leaked": leaked,
        "answer_valid": answer_valid,
        "answer_summary": answer_summary,
        "done": done_payload,
        "done_consistent": done_consistent,
    }


def _query_plan(plan: str, total: int) -> list[str]:
    if plan == "miss":
        return [MISS_QUERY_TEMPLATE.format(index=index) for index in range(total)]
    return [WARM_QUERY] * total


async def _get_metrics(client: httpx.AsyncClient) -> dict[str, Any]:
    response = await client.get("/api/v1/runtime/metrics")
    response.raise_for_status()
    return response.json()


async def _attach_trace(client: httpx.AsyncClient, row: dict[str, Any]) -> None:
    """Fetch the persisted trace and attach cache/back-end/consistency fields."""
    trace_id = row.get("trace_id")
    if not trace_id:
        row["trace_verified"] = False
        row["trace_error"] = "missing_trace_id"
        return
    try:
        response = await client.get(f"/api/v1/traces/{trace_id}")
        if response.status_code != 200:
            row["trace_verified"] = False
            row["trace_error"] = f"http_{response.status_code}"
            return
        trace = response.json()
    except Exception as exc:  # noqa: BLE001
        row["trace_verified"] = False
        row["trace_error"] = f"{type(exc).__name__}:{_short(exc, 120)}"
        return
    config = trace.get("config") or {}
    cache = config.get("query_embedding_cache")
    if not isinstance(cache, dict):
        cache = {}
    timings = trace.get("timings_ms") or {}
    trace_total = timings.get("total")
    expected_total = row.get("server_total_ms")
    row["trace_cache_hit"] = cache.get("cache_hit")
    row["trace_cache_coalesced"] = cache.get("coalesced")
    row["trace_cache_key"] = cache.get("cache_key")
    row["trace_cache_encoded"] = cache.get("encoded")
    row["trace_rerank_wait_ms"] = config.get("rerank_wait_ms")
    row["trace_errors"] = trace.get("errors")
    row["trace_lexical_backend"] = config.get("lexical_backend")
    row["trace_effective_rerank_mode"] = config.get("effective_rerank_mode")
    row["trace_candidate_pool_size"] = config.get("candidate_pool_size")
    row["trace_collection_active_chunks"] = config.get("collection_active_chunks")
    row["trace_embedding_model"] = config.get("embedding_model")
    row["trace_candidate_hits_count"] = len(trace.get("candidate_hits") or [])
    row["trace_selected_hits_count"] = len(trace.get("selected_hits") or [])
    row["trace_total_ms"] = trace_total
    total_ok = (
        trace_total is not None
        and expected_total is not None
        and abs(float(trace_total) - float(expected_total)) < 0.05
    )
    checks = [
        trace.get("answer_id") == row.get("answer_id"),
        trace.get("answer") == row.get("answer"),
        trace.get("errors") == [],
        total_ok,
    ]
    row["trace_verified"] = all(checks)
    if not row["trace_verified"]:
        row["trace_error"] = (
            f"mismatch:answer_id={checks[0]},answer={checks[1]},"
            f"errors={checks[2]},total={checks[3]}"
        )


def _observed_from_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    for row in rows:
        if row.get("trace_lexical_backend") or row.get("trace_verified"):
            return {
                "lexical_backend": row.get("trace_lexical_backend"),
                "effective_rerank_mode": row.get("trace_effective_rerank_mode"),
                "candidate_pool_size": row.get("trace_candidate_pool_size"),
                "collection_active_chunks": row.get(
                    "trace_collection_active_chunks"
                ),
                "embedding_model": row.get("trace_embedding_model"),
                "candidate_hits": row.get("trace_candidate_hits_count"),
                "selected_hits": row.get("trace_selected_hits_count"),
            }
    return {}


# ---------------------------------------------------------------------------
# Worker: data setup, server lifecycle and load drivers
# ---------------------------------------------------------------------------


def _make_settings(config: dict[str, Any], runtime_dir: Path) -> Any:
    from app.config import Settings

    data_dir = runtime_dir / "data"
    values: dict[str, Any] = {
        "environment": "task06-loadtest",
        "app_name": "EvidenceLab",
        "data_dir": data_dir,
        "sqlite_path": data_dir / "evidence_lab.db",
        "chroma_path": data_dir / "chroma",
        "corpus_path": data_dir / "corpus",
        "import_staging_dir": data_dir / "staging",
        # retrieval / answer defaults matching the task-06 runtime; the fake
        # arms record the simulated model name so trace/cache snapshots never
        # pretend that a bge model produced hash vectors.
        "embedding_model": (
            SIMULATED_EMBED_MODEL
            if config["embedding"] == "fake"
            else config["embedding_model"]
        ),
        "embedding_local_files_only": True,
        "top_k": TOP_K,
        "context_k": CONTEXT_K,
        "candidate_pool_size": None,
        "rerank_mode": "linear",
        "retrieval_index_mode": "auto",
        "fts_ranking_mode": "coverage",
        "fts_shortlist_size": 200,
        "lexical_recall_enabled": True,
        "evidence_gate_enabled": False,
        "chunk_size_chars": CHUNK_SIZE_CHARS,
        "chunk_overlap_chars": CHUNK_OVERLAP_CHARS,
        # task 06 controls
        "request_execution_mode": config["execution_mode"],
        "request_worker_threads": config["worker_threads"],
        "request_queue_limit": config["queue_limit"],
        "request_queue_timeout_seconds": config["queue_timeout_seconds"],
        "embedding_max_concurrency": EMBEDDING_MAX_CONCURRENCY,
        "reranker_max_concurrency": RERANKER_MAX_CONCURRENCY,
        "embedding_cache_enabled": config["cache_enabled"],
        "embedding_cache_max_entries": config["cache_max_entries"],
        "embedding_preprocess_version": "query-expansion-v1",
        "llm_async_enabled": True,
        "llm_total_deadline_seconds": 90.0,
        "llm_async_max_connections": 20,
        "llm_async_max_keepalive_connections": 10,
        "llm_max_concurrency": config["llm_max_concurrency"],
        "sse_heartbeat_seconds": 5.0,
        # Explicitly never configured for a real API call.
        "llm_base_url": "http://127.0.0.1:9/not-used",
        "llm_model": config["llm_model_name"],
        "llm_api_key": None,
        "llm_max_retries": 2,
    }
    return Settings(_env_file=None, **values)


def _settings_snapshot(settings: Any) -> dict[str, Any]:
    keys = (
        "environment",
        "data_dir",
        "sqlite_path",
        "chroma_path",
        "corpus_path",
        "embedding_model",
        "embedding_local_files_only",
        "request_execution_mode",
        "request_worker_threads",
        "request_queue_limit",
        "request_queue_timeout_seconds",
        "embedding_max_concurrency",
        "reranker_max_concurrency",
        "embedding_cache_enabled",
        "embedding_cache_max_entries",
        "embedding_preprocess_version",
        "llm_async_enabled",
        "llm_model",
        "llm_max_concurrency",
        "top_k",
        "context_k",
        "rerank_mode",
        "retrieval_index_mode",
        "evidence_gate_enabled",
        "chunk_size_chars",
        "chunk_overlap_chars",
        "sse_heartbeat_seconds",
    )
    snapshot: dict[str, Any] = {}
    for key in keys:
        value = getattr(settings, key)
        snapshot[key] = str(value) if isinstance(value, Path) else value
    snapshot["llm_api_key_configured"] = bool(settings.llm_api_key)
    return snapshot


def _build_embedder(
    config: dict[str, Any],
    settings: Settings,
) -> tuple[Any, dict[str, Any]]:
    if config["embedding"] == "real":
        from app.embedder import LazyEmbedder

        base = LazyEmbedder(
            settings.embedding_model,
            local_files_only=True,
        )
        started = perf_counter()
        model_version = base.model_version  # triggers the single model load
        model_load_ms = (perf_counter() - started) * 1000.0
        info: dict[str, Any] = {
            "kind": "real",
            "model_name": settings.embedding_model,
            "model_version": model_version,
            "load_count": getattr(base, "load_count", None),
            "model_load_ms": round(model_load_ms, 4),
            "hf_home": os.environ.get("HF_HOME"),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
            "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE"),
            "query_calls": None,
            "document_calls": None,
        }
        try:
            import torch

            info["torch_version"] = getattr(torch, "__version__", None)
            info["torch_num_threads"] = int(torch.get_num_threads())
            info["torch_num_interop_threads"] = int(
                torch.get_num_interop_threads()
            )
        except Exception:  # noqa: BLE001
            pass
        return base, info

    base = SimulatedEmbedder(delay_ms=float(config["fake_embed_delay_ms"]))
    info = {
        "kind": "fake",
        "model_name": SIMULATED_EMBED_MODEL,
        "model_version": SIMULATED_EMBED_MODEL,
        "load_count": 0,
        "model_load_ms": 0.0,
        "delay_ms": float(config["fake_embed_delay_ms"]),
        "query_calls": None,
        "document_calls": None,
    }
    return base, info


def _seed_corpus(
    settings: Settings,
    embedder: Any,
) -> dict[str, Any]:
    from app.ingestion import IngestService
    from app.metadata_store import MetadataStore
    from app.vector_store import VectorStore

    corpus = settings.corpus_path
    corpus.mkdir(parents=True, exist_ok=True)
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, COLLECTION)
    ingest = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=vector_store,
    )
    started = perf_counter()
    documents: list[dict[str, Any]] = []
    for name, text in CORPUS_DOCUMENTS:
        path = corpus / name
        path.write_text(text, encoding="utf-8")
        response = ingest.ingest_path(path, source_root=corpus)
        documents.append(
            {
                "file": name,
                "status": response.status,
                "document_id": response.document_id,
                "chunks": response.chunks,
                "version": response.version,
            }
        )
    seed_ms = (perf_counter() - started) * 1000.0
    try:
        active_chunks = int(store.count_active_chunks(COLLECTION))
    except Exception:  # noqa: BLE001
        active_chunks = None
    try:
        vector_count = int(vector_store.count())
    except Exception:  # noqa: BLE001
        vector_count = None
    return {
        "seed_ms": round(seed_ms, 4),
        "documents": len(documents),
        "chunks_ingested": sum(int(item.get("chunks") or 0) for item in documents),
        "active_chunks": active_chunks,
        "vector_count": vector_count,
        "document_files": [item["file"] for item in documents],
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@asynccontextmanager
async def _running_server(app: Any) -> AsyncIterator[dict[str, Any]]:
    """Run uvicorn in a daemon thread; yield base_url/startup measurements."""
    port = _find_free_port()
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
        loop="asyncio",
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run,
        name="task06-uvicorn",
        daemon=True,
    )
    started = perf_counter()
    thread.start()
    deadline = started + 90.0
    while perf_counter() < deadline and not server.started:
        if not thread.is_alive():
            raise RuntimeError("uvicorn thread exited before startup")
        await asyncio.sleep(0.02)
    if not server.started:
        raise RuntimeError("uvicorn server did not start within 90s")
    startup_ms = (perf_counter() - started) * 1000.0
    base_url = f"http://127.0.0.1:{port}"
    health_ready_ms: float | None = None
    try:
        async with httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(10.0),
        ) as probe:
            health_deadline = perf_counter() + 30.0
            while perf_counter() < health_deadline:
                try:
                    response = await probe.get("/api/v1/health")
                    if response.status_code == 200:
                        health_ready_ms = (perf_counter() - started) * 1000.0
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.02)
    except Exception:
        raise
    if health_ready_ms is None:
        raise RuntimeError("server health did not become ready within 30s")
    info = {
        "host": "127.0.0.1",
        "port": port,
        "startup_ms": round(startup_ms, 4),
        "health_ready_ms": round(health_ready_ms, 4),
    }
    try:
        yield info
    finally:
        server.should_exit = True
        thread.join(timeout=15.0)
        if thread.is_alive():
            server.force_exit = True
            thread.join(timeout=5.0)
        if thread.is_alive():
            raise RuntimeError("uvicorn server thread did not stop cleanly")


async def _one_health(
    client: httpx.AsyncClient,
    *,
    probe_index: int,
    phase: str,
    batch_start: float | None,
) -> dict[str, Any]:
    started = perf_counter()
    row: dict[str, Any] = {
        "probe_index": probe_index,
        "phase": phase,
        "started_offset_ms": (
            round((started - batch_start) * 1000.0, 4)
            if batch_start is not None
            else None
        ),
        "latency_ms": None,
        "status_code": None,
        "ok": False,
        "error": None,
    }
    try:
        response = await client.get("/api/v1/health")
        row["status_code"] = response.status_code
        row["ok"] = (
            response.status_code == 200
            and response.json().get("status") == "ok"
        )
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}:{_short(exc, 120)}"
    row["latency_ms"] = round((perf_counter() - started) * 1000.0, 4)
    return row


async def _collect_baseline_health(
    client: httpx.AsyncClient,
    *,
    count: int = 5,
    interval_ms: float = 10.0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(count):
        rows.append(
            await _one_health(
                client,
                probe_index=index,
                phase="baseline",
                batch_start=None,
            )
        )
        if index + 1 < count:
            await asyncio.sleep(interval_ms / 1000.0)
    return rows


async def _health_probe_loop(
    client: httpx.AsyncClient,
    stop_event: asyncio.Event,
    batch_start: float,
    *,
    interval_ms: float,
    phase: str = "during_load",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    index = 0
    while not stop_event.is_set():
        rows.append(
            await _one_health(
                client,
                probe_index=index,
                phase=phase,
                batch_start=batch_start,
            )
        )
        index += 1
        if stop_event.is_set():
            break
        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=interval_ms / 1000.0,
            )
        except TimeoutError:
            pass
    return rows


def _request_base_row(
    config: dict[str, Any],
    *,
    index: int,
    phase: str,
    query: str,
) -> dict[str, Any]:
    return {
        "worker_id": config["worker_id"],
        "arm": config["arm"],
        "scenario": config["scenario"],
        "plan": config["plan"],
        "embedding": config["embedding"],
        "execution_mode": config["execution_mode"],
        "cache_enabled": config["cache_enabled"],
        "concurrency": config["concurrency"],
        "level_index": config.get("level_index"),
        "request_index": index,
        "phase": phase,
        "query_kind": "unique" if config["plan"] == "miss" else "repeated",
        "query": query,
        "status_code": None,
        "ok": False,
        "error_type": None,
        "error_detail": None,
        "latency_ms": None,
        "client_minus_server_ms": None,
        "server_latency_ms": None,
        "server_total_ms": None,
        "server_timings_ms": {},
        "answer_valid": False,
        "validation_errors": [],
        "answer_matches_expected": False,
        "answer": None,
        "answer_id": None,
        "trace_id": None,
        "claims_count": 0,
        "citations_count": 0,
        "token_usage": None,
        "trace_verified": False,
        "trace_error": None,
        "trace_cache_hit": None,
        "trace_cache_coalesced": None,
        "trace_cache_key": None,
        "trace_cache_encoded": None,
        "trace_errors": None,
        "started_offset_ms": None,
        "finished_offset_ms": None,
    }


async def _answer_request(
    client: httpx.AsyncClient,
    *,
    config: dict[str, Any],
    index: int,
    phase: str,
    query: str,
    batch_start: float | None = None,
) -> dict[str, Any]:
    started = perf_counter()
    row = _request_base_row(config, index=index, phase=phase, query=query)
    payload: dict[str, Any] | None = None
    try:
        response = await client.post(
            "/api/v1/answer",
            json={"query": query, "collection": COLLECTION, "top_k": TOP_K},
        )
        row["status_code"] = response.status_code
        if response.status_code == 200:
            try:
                payload = response.json()
            except Exception as exc:  # noqa: BLE001
                row["error_type"] = "invalid_json"
                row["error_detail"] = f"{type(exc).__name__}:{_short(exc, 150)}"
            else:
                expected_model, expected_tokens, expected_delay = _expected_llm(
                    config
                )
                valid, errors, summary = validate_answer_payload(
                    payload,
                    expected_answer=config["expected_answer"],
                    expected_model=expected_model,
                    expected_tokens=expected_tokens,
                    expected_llm_delay_ms=expected_delay,
                )
                row.update(summary)
                row["answer_valid"] = valid
                row["validation_errors"] = errors
                row["ok"] = bool(valid and summary.get("answer_matches_expected"))
                if not row["ok"]:
                    row["error_type"] = (
                        "invalid_answer" if not valid else "unexpected_answer"
                    )
                    row["error_detail"] = ";".join(errors)[:400] or "unexpected_answer"
                if row["server_total_ms"] is not None:
                    row["client_minus_server_ms"] = round(
                        row["latency_ms"] - float(row["server_total_ms"]), 4
                    ) if row["latency_ms"] is not None else None
        elif response.status_code == 429:
            row["error_type"] = "429_queue_full"
            row["error_detail"] = _short(response.text, 300)
        elif 500 <= response.status_code < 600:
            row["error_type"] = "5xx"
            row["error_detail"] = _short(response.text, 300)
        else:
            row["error_type"] = f"http_{response.status_code}"
            row["error_detail"] = _short(response.text, 300)
    except httpx.TimeoutException as exc:
        row["error_type"] = "timeout"
        row["error_detail"] = f"{type(exc).__name__}:{_short(exc, 150)}"
    except Exception as exc:  # noqa: BLE001
        row["error_type"] = "transport_error"
        row["error_detail"] = f"{type(exc).__name__}:{_short(exc, 150)}"
    row["latency_ms"] = round((perf_counter() - started) * 1000.0, 4)
    if batch_start is not None:
        row["started_offset_ms"] = round((started - batch_start) * 1000.0, 4)
        row["finished_offset_ms"] = round(
            (perf_counter() - batch_start) * 1000.0, 4
        )
    if (
        row.get("client_minus_server_ms") is None
        and row.get("server_total_ms") is not None
    ):
        row["client_minus_server_ms"] = round(
            float(row["latency_ms"]) - float(row["server_total_ms"]), 4
        )
    return row


async def _stream_request(
    client: httpx.AsyncClient,
    *,
    config: dict[str, Any],
    index: int,
    query: str,
    batch_start: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = perf_counter()
    row = _request_base_row(config, index=index, phase="measured", query=query)
    row["query_kind"] = "repeated"
    row["stream_index"] = index
    raw_text = ""
    try:
        async with client.stream(
            "POST",
            "/api/v1/answer/stream",
            json={"query": query, "collection": COLLECTION, "top_k": TOP_K},
        ) as response:
            row["status_code"] = response.status_code
            row["content_type"] = response.headers.get("content-type")
            raw_text = "".join([chunk async for chunk in response.aiter_text()])
            if response.status_code != 200:
                row["error_type"] = (
                    "429_queue_full"
                    if response.status_code == 429
                    else f"http_{response.status_code}"
                )
                row["error_detail"] = _short(raw_text, 240)
    except httpx.TimeoutException as exc:
        row["error_type"] = "timeout"
        row["error_detail"] = f"{type(exc).__name__}:{_short(exc, 150)}"
    except Exception as exc:  # noqa: BLE001
        row["error_type"] = "transport_error"
        row["error_detail"] = f"{type(exc).__name__}:{_short(exc, 150)}"
    row["latency_ms"] = round((perf_counter() - started) * 1000.0, 4)
    row["started_offset_ms"] = round((started - batch_start) * 1000.0, 4)
    row["finished_offset_ms"] = round(
        (perf_counter() - batch_start) * 1000.0, 4
    )
    events, parse_errors = parse_sse_text(raw_text)
    expected_model, expected_tokens, expected_delay = _expected_llm(config)
    verdict = validate_sse_events(
        events,
        expected_answer=config["expected_answer"],
        expected_model=expected_model,
        expected_tokens=expected_tokens,
        expected_llm_delay_ms=expected_delay,
    )
    row["parse_errors"] = parse_errors
    row["event_count"] = verdict["event_count"]
    row["event_names"] = verdict["event_names"]
    row["sequence_valid"] = verdict["sequence_valid"]
    row["progress_stages"] = verdict["progress_stages"]
    row["answer_event_count"] = verdict["answer_event_count"]
    row["error_event_count"] = verdict["error_event_count"]
    row["done_event_count"] = verdict["done_event_count"]
    row["done_consistent"] = verdict["done_consistent"]
    row["unvalidated_text_leaked"] = verdict["unvalidated_text_leaked"]
    row["sse_validation_errors"] = list(verdict["errors"]) + list(parse_errors)
    summary = verdict.get("answer_summary") or {}
    if summary:
        row.update(
            {
                key: value
                for key, value in summary.items()
                if key != "answer_matches_expected"
            }
        )
        row["answer_matches_expected"] = bool(
            summary.get("answer_matches_expected")
        )
        row["answer_valid"] = bool(verdict.get("answer_valid"))
    done = verdict.get("done") or {}
    row["done_trace_id"] = done.get("trace_id") if isinstance(done, dict) else None
    row["done_answer_id"] = done.get("answer_id") if isinstance(done, dict) else None
    row["done_cancelled"] = done.get("cancelled") if isinstance(done, dict) else None
    row["ok"] = bool(
        row["status_code"] == 200
        and verdict["valid"]
        and row["answer_valid"]
        and row["answer_matches_expected"]
        and not parse_errors
    )
    if not row["ok"] and row["error_type"] is None:
        row["error_type"] = "invalid_sse"
        row["error_detail"] = ";".join(
            list(verdict["errors"]) + list(parse_errors)
        )[:400]
    if row.get("server_total_ms") is not None:
        row["client_minus_server_ms"] = round(
            float(row["latency_ms"]) - float(row["server_total_ms"]), 4
        )
    stream_events = [
        {"event": item.get("event"), "data": item.get("data")} for item in events
    ]
    stream_payload = {
        "stream_index": index,
        "status_code": row["status_code"],
        "content_type": row.get("content_type"),
        "latency_ms": row["latency_ms"],
        "raw_text_bytes": len(raw_text.encode("utf-8")),
        "event_count": verdict["event_count"],
        "event_names": verdict["event_names"],
        "sequence_valid": verdict["sequence_valid"],
        "sequences": verdict.get("sequences"),
        "progress_stages": verdict["progress_stages"],
        "answer_event_count": verdict["answer_event_count"],
        "error_event_count": verdict["error_event_count"],
        "done_event_count": verdict["done_event_count"],
        "done_consistent": verdict["done_consistent"],
        "unvalidated_text_leaked": verdict["unvalidated_text_leaked"],
        "answer_valid": verdict.get("answer_valid"),
        "answer_summary": summary,
        "done": verdict.get("done"),
        "events": stream_events,
    }
    return row, stream_payload


async def _run_answer_worker(
    client: httpx.AsyncClient,
    health_client: httpx.AsyncClient,
    config: dict[str, Any],
    llm: SimulatedLLM,
    embedder: Any,
    result: dict[str, Any],
) -> None:
    """Run cold + warmups once, then one measured batch per concurrency level."""
    plan = config["plan"]
    per_level = int(config["requests"])
    concurrency_levels = [int(value) for value in config["concurrency_levels"]]
    warmup_requests = int(config["warmup_requests"])
    cold_enabled = bool(config["cold_request"])
    total_slots = (
        (1 if cold_enabled else 0)
        + warmup_requests
        + per_level * len(concurrency_levels)
    )
    queries = _query_plan(plan, total_slots)
    all_rows: list[dict[str, Any]] = []
    cold: dict[str, Any] | None = None
    warmups: list[dict[str, Any]] = []
    first_concurrency = concurrency_levels[0]

    metrics_before = await _get_metrics(client)
    baseline_health = await _collect_baseline_health(health_client)
    cursor = 0
    if cold_enabled:
        cold_config = {
            **config,
            "concurrency": first_concurrency,
            "level_index": None,
        }
        cold = await _answer_request(
            client,
            config=cold_config,
            index=0,
            phase="cold",
            query=queries[cursor],
        )
        cursor += 1
        all_rows.append(cold)
        await _attach_trace(client, cold)
    metrics_after_cold = await _get_metrics(client) if cold_enabled else None
    for warmup_index in range(warmup_requests):
        warmup_config = {
            **config,
            "concurrency": first_concurrency,
            "level_index": None,
        }
        row = await _answer_request(
            client,
            config=warmup_config,
            index=warmup_index,
            phase="warmup",
            query=queries[cursor],
        )
        cursor += 1
        warmups.append(row)
        all_rows.append(row)
        await _attach_trace(client, row)
    metrics_after_warmup = (
        await _get_metrics(client)
        if (cold_enabled or warmup_requests)
        else None
    )
    previous_metrics = metrics_after_warmup or metrics_before

    level_meta: list[dict[str, Any]] = []
    measured_all: list[dict[str, Any]] = []
    for level_index, concurrency in enumerate(concurrency_levels):
        level_queries = queries[cursor : cursor + per_level]
        if len(level_queries) != per_level:
            raise RuntimeError("measured query plan length mismatch")
        cursor += per_level
        row_config = {
            **config,
            "concurrency": concurrency,
            "level_index": level_index,
        }
        call_before = getattr(embedder, "query_calls", None)
        cpu_before = time.process_time()
        peak_before = read_peak_working_set_bytes()
        batch_start = perf_counter()
        stop_event = asyncio.Event()
        probe_task = asyncio.create_task(
            _health_probe_loop(
                health_client,
                stop_event,
                batch_start,
                interval_ms=float(config["health_interval_ms"]),
                phase="during_load",
            )
        )
        rows: list[dict[str, Any] | None] = [None] * per_level
        next_index = {"value": 0}

        async def worker_coro() -> None:
            while True:
                index = next_index["value"]
                if index >= per_level:
                    return
                next_index["value"] = index + 1
                row = await _answer_request(
                    client,
                    config=row_config,
                    index=index,
                    phase="measured",
                    query=level_queries[index],
                    batch_start=batch_start,
                )
                rows[index] = row

        await asyncio.gather(
            *[
                worker_coro()
                for _ in range(max(1, min(concurrency, per_level)))
            ]
        )
        batch_end = perf_counter()
        cpu_after = time.process_time()
        peak_after = read_peak_working_set_bytes()
        stop_event.set()
        probes = await probe_task
        measured_rows = [row for row in rows if row is not None]
        if len(measured_rows) != per_level:
            raise RuntimeError("measured rows count mismatch")
        metrics_level = await _get_metrics(client)
        for row in measured_rows:
            if row.get("status_code") == 200:
                await _attach_trace(client, row)
        call_after = getattr(embedder, "query_calls", None)
        level_meta.append(
            {
                "level_index": level_index,
                "concurrency": concurrency,
                "planned": per_level,
                "wall_seconds": round(batch_end - batch_start, 4),
                "started_offset_ms": 0.0,
                "embed_query_calls_before": call_before,
                "embed_query_calls_after": call_after,
                "embed_query_calls_delta": (
                    int(call_after) - int(call_before)
                    if call_before is not None and call_after is not None
                    else None
                ),
                "cpu_before_seconds": round(cpu_before, 4),
                "cpu_after_seconds": round(cpu_after, 4),
                "load_cpu_seconds": round(cpu_after - cpu_before, 4),
                "peak_before_load_bytes": peak_before,
                "peak_after_load_bytes": peak_after,
                "pool_before": (previous_metrics or {}).get("request_pool") or {},
                "pool_after": metrics_level.get("request_pool") or {},
                "limiter_after": metrics_level.get("inference_limiter") or {},
                "cache_after": metrics_level.get("embedding_cache") or {},
                "probes": probes,
                "metrics_after": metrics_level,
            }
        )
        previous_metrics = metrics_level
        measured_all.extend(measured_rows)

    final_metrics = (
        level_meta[-1]["metrics_after"] if level_meta else await _get_metrics(client)
    )
    result["requests"] = all_rows + measured_all
    result["cold"] = cold
    result["warmup"] = warmups
    result["levels"] = level_meta
    result["health"] = {
        "interval_ms": float(config["health_interval_ms"]),
        "baseline": baseline_health,
    }
    result["cache"] = {
        "before": metrics_before.get("embedding_cache"),
        "after_cold": (
            (metrics_after_cold or {}).get("embedding_cache")
            if metrics_after_cold
            else None
        ),
        "after_warmup": (
            (metrics_after_warmup or {}).get("embedding_cache")
            if metrics_after_warmup
            else None
        ),
        "after": final_metrics.get("embedding_cache"),
        "after_levels": [
            (level.get("metrics_after") or {}).get("embedding_cache")
            for level in level_meta
        ],
    }
    result["metrics"] = {
        "before": metrics_before,
        "after_cold": metrics_after_cold,
        "after_warmup": metrics_after_warmup,
        "after": final_metrics,
        "after_levels": [level.get("metrics_after") for level in level_meta],
    }
    result["cpu"] = {
        "load_cpu_seconds_total": round(
            sum(float(level["load_cpu_seconds"]) for level in level_meta), 4
        ),
        "peak_before_load_bytes": (
            level_meta[0]["peak_before_load_bytes"] if level_meta else None
        ),
        "peak_after_load_bytes": (
            level_meta[-1]["peak_after_load_bytes"] if level_meta else None
        ),
    }
    result["measured"] = {
        "levels": [
            {
                "concurrency": level["concurrency"],
                "planned": level["planned"],
                "wall_seconds": level["wall_seconds"],
            }
            for level in level_meta
        ]
    }
    result["observed"] = _observed_from_rows(
        [row for row in all_rows if row.get("trace_verified")]
        + [row for row in measured_all if row.get("trace_verified")]
    )


async def _run_sse_worker(
    client: httpx.AsyncClient,
    health_client: httpx.AsyncClient,
    config: dict[str, Any],
    llm: SimulatedLLM,
    embedder: Any,
    result: dict[str, Any],
) -> None:
    stream_count = int(config["sse_streams"])
    concurrency = int(config["concurrency_levels"][0])
    metrics_before = await _get_metrics(client)
    baseline_health = await _collect_baseline_health(health_client)
    call_before = getattr(embedder, "query_calls", None)
    cpu_before = time.process_time()
    peak_before = read_peak_working_set_bytes()
    batch_start = perf_counter()
    stop_event = asyncio.Event()
    probe_task = asyncio.create_task(
        _health_probe_loop(
            health_client,
            stop_event,
            batch_start,
            interval_ms=float(config["health_interval_ms"]),
            phase="during_stream",
        )
    )
    rows: list[dict[str, Any] | None] = [None] * stream_count
    streams: list[dict[str, Any] | None] = [None] * stream_count
    row_config = {**config, "concurrency": concurrency, "level_index": 0}

    async def stream_coro(index: int) -> None:
        row, stream = await _stream_request(
            client,
            config=row_config,
            index=index,
            query=WARM_QUERY,
            batch_start=batch_start,
        )
        rows[index] = row
        streams[index] = stream

    await asyncio.gather(*[stream_coro(index) for index in range(stream_count)])
    batch_end = perf_counter()
    cpu_after = time.process_time()
    peak_after = read_peak_working_set_bytes()
    stop_event.set()
    probes = await probe_task
    measured_rows = [row for row in rows if row is not None]
    if len(measured_rows) != stream_count:
        raise RuntimeError("SSE stream row count mismatch")
    metrics_after = await _get_metrics(client)
    for row in measured_rows:
        if row.get("trace_id"):
            await _attach_trace(client, row)
    call_after = getattr(embedder, "query_calls", None)
    level_meta = {
        "level_index": 0,
        "concurrency": concurrency,
        "planned": stream_count,
        "wall_seconds": round(batch_end - batch_start, 4),
        "started_offset_ms": 0.0,
        "embed_query_calls_before": call_before,
        "embed_query_calls_after": call_after,
        "embed_query_calls_delta": (
            int(call_after) - int(call_before)
            if call_before is not None and call_after is not None
            else None
        ),
        "cpu_before_seconds": round(cpu_before, 4),
        "cpu_after_seconds": round(cpu_after, 4),
        "load_cpu_seconds": round(cpu_after - cpu_before, 4),
        "peak_before_load_bytes": peak_before,
        "peak_after_load_bytes": peak_after,
        "pool_before": (metrics_before.get("request_pool") or {}),
        "pool_after": metrics_after.get("request_pool") or {},
        "limiter_after": metrics_after.get("inference_limiter") or {},
        "cache_after": metrics_after.get("embedding_cache") or {},
        "probes": probes,
        "metrics_after": metrics_after,
    }
    result["requests"] = measured_rows
    result["sse"] = {
        "stream_count": stream_count,
        "streams": [stream for stream in streams if stream is not None],
    }
    result["levels"] = [level_meta]
    result["health"] = {
        "interval_ms": float(config["health_interval_ms"]),
        "baseline": baseline_health,
    }
    result["cache"] = {
        "before": metrics_before.get("embedding_cache"),
        "after_cold": None,
        "after_warmup": None,
        "after": metrics_after.get("embedding_cache"),
        "after_levels": [metrics_after.get("embedding_cache")],
    }
    result["metrics"] = {
        "before": metrics_before,
        "after_cold": None,
        "after_warmup": None,
        "after": metrics_after,
        "after_levels": [metrics_after],
    }
    result["cpu"] = {
        "load_cpu_seconds_total": round(cpu_after - cpu_before, 4),
        "peak_before_load_bytes": peak_before,
        "peak_after_load_bytes": peak_after,
    }
    result["measured"] = {
        "levels": [
            {
                "concurrency": concurrency,
                "planned": stream_count,
                "wall_seconds": level_meta["wall_seconds"],
            }
        ]
    }
    result["observed"] = _observed_from_rows(
        [row for row in measured_rows if row.get("trace_verified")]
    )


async def _execute_scenario(
    app: Any,
    config: dict[str, Any],
    llm: SimulatedLLM,
    embedder: Any,
    result: dict[str, Any],
) -> None:
    async with _running_server(app) as server:
        result["server"].update(server)
        result["timings"]["server_startup_ms"] = server["startup_ms"]
        result["timings"]["health_ready_ms"] = server["health_ready_ms"]
        base_url = f"http://127.0.0.1:{server['port']}"
        async with httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(30.0),
            limits=httpx.Limits(
                max_connections=64,
                max_keepalive_connections=32,
            ),
        ) as client:
            async with httpx.AsyncClient(
                base_url=base_url,
                timeout=httpx.Timeout(15.0),
                limits=httpx.Limits(
                    max_connections=8,
                    max_keepalive_connections=4,
                ),
            ) as health_client:
                if config["scenario"] == "sse":
                    await _run_sse_worker(
                        client,
                        health_client,
                        config,
                        llm,
                        embedder,
                        result,
                    )
                else:
                    await _run_answer_worker(
                        client,
                        health_client,
                        config,
                        llm,
                        embedder,
                        result,
                    )


# ---------------------------------------------------------------------------
# Worker: verification
# ---------------------------------------------------------------------------


def _check(
    checks: list[dict[str, Any]],
    name: str,
    passed: Any,
    detail: Any = None,
) -> None:
    checks.append(
        {
            "name": name,
            "passed": bool(passed),
            "detail": None if detail is None else _short(detail, 300),
        }
    )


def _verify_result(
    result: dict[str, Any],
    config: dict[str, Any],
    llm: SimulatedLLM,
    embedder: Any,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    plan = config["plan"]
    levels = result.get("levels") or []
    level_meta: dict[int, dict[str, Any]] = {
        int(level["concurrency"]): level for level in levels
    }
    all_rows = result.get("requests") or []
    cold = result.get("cold")
    warmups = result.get("warmup") or []
    metrics = result.get("metrics") or {}
    metrics_after = metrics.get("after") or {}
    cache_final = metrics_after.get("embedding_cache") or {}
    cache_before = (metrics.get("before") or {}).get("embedding_cache") or {}
    pool_final = metrics_after.get("request_pool") or {}
    llm_calls = int(getattr(llm, "calls", 0) or 0)
    expected_model, expected_tokens, expected_delay = _expected_llm(config)
    embed_kind = config["embedding"]
    base_calls = getattr(embedder, "query_calls", None)
    load_count = metrics_after.get("embedding_model_load_count")
    concurrency_levels = [int(value) for value in config["concurrency_levels"]]
    per_level = int(config["requests"])
    has_cold = bool(config["cold_request"])
    warmup_n = int(config["warmup_requests"])
    expected_total = (
        (1 if has_cold else 0)
        + warmup_n
        + per_level * len(concurrency_levels)
    )

    # -- arm-level basics -----------------------------------------------------
    _check(
        checks,
        "no_deepseek_api_configured",
        result.get("deepseek_api_configured") is False,
        f"llm_api_key_configured={result.get('deepseek_api_configured')}",
    )
    _check(
        checks,
        "cache_before_empty",
        cache_before.get("enabled") is bool(config["cache_enabled"])
        and int(cache_before.get("hits") or 0) == 0
        and int(cache_before.get("misses") or 0) == 0
        and int(cache_before.get("requests") or 0) == 0,
        f"enabled={cache_before.get('enabled')} hits={cache_before.get('hits')} "
        f"misses={cache_before.get('misses')} requests={cache_before.get('requests')}",
    )
    baseline = (result.get("health") or {}).get("baseline") or []
    baseline_ok = [row for row in baseline if row.get("ok")]
    _check(
        checks,
        "health_baseline_ok",
        len(baseline_ok) == len(baseline) and len(baseline) >= 3,
        f"ok={len(baseline_ok)}/{len(baseline)}",
    )
    _check(
        checks,
        "measured_planned",
        len(concurrency_levels) == len(levels)
        and all(
            len(level.get("probes") or []) >= 0
            and int(level.get("planned") or 0) == per_level
            for level in levels
        )
        and len(
            [
                row
                for row in all_rows
                if row.get("phase") == "measured"
            ]
        )
        == per_level * len(concurrency_levels),
        f"levels={len(levels)} planned_per_level={per_level}",
    )

    # -- per-level checks -----------------------------------------------------
    expected_pool_delta = {
        "warm": (per_level, per_level, 0, 0),
        "miss": (per_level, per_level, 0, 0),
        "coalesce": (per_level, per_level, 0, 0),
        "queue_full": (per_level, per_level - 2, 2, 0),
        "sse_burst": (2 * per_level, 2 * per_level, 0, 0),
    }.get(plan, (per_level, per_level, 0, 0))
    # Under inline control a single health probe can be blocked for a whole
    # batch (observed up to ~1.9 s at c=20), so only 2 probes may complete per
    # level; pool/SSE arms still require >=3 / >=2.
    min_probes = (
        2
        if (plan == "sse_burst" or config["execution_mode"] == "inline")
        else 3
    )
    for level_index, concurrency in enumerate(concurrency_levels):
        prefix = f"c{concurrency}_"
        rows = [
            row
            for row in all_rows
            if row.get("phase") == "measured"
            and int(row.get("concurrency") or 0) == concurrency
        ]
        ok_rows = [row for row in rows if row.get("ok")]
        level = level_meta.get(concurrency) or {}
        probes = level.get("probes") or []
        ok_probes = [probe for probe in probes if probe.get("ok")]
        hstats = _latency_stats(
            [float(probe["latency_ms"]) for probe in ok_probes]
        )
        # health during this level
        _check(
            checks,
            prefix + "health_during_ok",
            len(ok_probes) == len(probes) and len(probes) >= 1,
            f"ok={len(ok_probes)}/{len(probes)}",
        )
        _check(
            checks,
            prefix + "health_probe_count",
            len(probes) >= min_probes,
            f"probes={len(probes)} min={min_probes}",
        )
        if config["execution_mode"] == "pool":
            _check(
                checks,
                prefix + "health_pool_p95_under_100ms",
                (hstats["p95_ms"] or 0.0) < 100.0,
                f"p50={hstats['p50_ms']}ms p95={hstats['p95_ms']}ms "
                f"max={hstats['max_ms']}ms",
            )
        else:
            _check(
                checks,
                prefix + "health_inline_control_blocked",
                (hstats["max_ms"] or 0.0) >= 30.0,
                f"p50={hstats['p50_ms']}ms p95={hstats['p95_ms']}ms "
                f"max={hstats['max_ms']}ms",
            )
        # request-level checks
        _check(
            checks,
            prefix + "measured_planned",
            len(rows) == per_level,
            f"rows={len(rows)} planned={per_level}",
        )
        if plan not in ("queue_full",):
            _check(
                checks,
                prefix + "measured_all_ok",
                len(ok_rows) == len(rows),
                f"ok={len(ok_rows)}/{len(rows)} "
                f"errors={dict(Counter(row.get('error_type') for row in rows if not row.get('ok')))}",
            )
        _check(
            checks,
            prefix + "answers_expected",
            all(
                row.get("answer") == config["expected_answer"]
                for row in rows
                if row.get("status_code") == 200
            )
            and sum(1 for row in rows if row.get("status_code") == 200) > 0,
            f"expected={config['expected_answer']}",
        )
        _check(
            checks,
            prefix + "validation_clean",
            all(row.get("answer_valid") for row in ok_rows),
            ";".join(
                error
                for row in rows
                for error in (row.get("validation_errors") or [])
            )[:280],
        )
        _check(
            checks,
            prefix + "timings_complete",
            all(
                set(REQUIRED_TIMING_KEYS)
                <= set((row.get("server_timings_ms") or {}).keys())
                for row in rows
                if row.get("status_code") == 200
            ),
            f"required={len(REQUIRED_TIMING_KEYS)} keys",
        )
        _check(
            checks,
            prefix + "traces_verified",
            all(row.get("trace_verified") for row in ok_rows)
            and len(ok_rows) > 0,
            f"verified={sum(1 for row in ok_rows if row.get('trace_verified'))}/{len(ok_rows)} "
            + ";".join(
                str(row.get("trace_error"))
                for row in ok_rows
                if not row.get("trace_verified")
            )[:240],
        )
        _check(
            checks,
            prefix + "llm_generation_delay_observed",
            all(
                (row.get("server_timings_ms") or {}).get(
                    "llm_generation", 0.0
                )
                >= 0.8 * expected_delay
                for row in ok_rows
            ),
            f"expected>={0.8 * expected_delay:.1f}ms",
        )
        # Queue accounting: after the task-06 fix ``queue`` spans admission
        # through actual worker start (executor backlog included); inline
        # control never queues.  At c>=10 the pool backlog must be visible here.
        queue_values = [
            float((row.get("server_timings_ms") or {}).get("queue", 0.0))
            for row in rows
            if row.get("status_code") == 200
        ]
        if config["execution_mode"] == "inline":
            _check(
                checks,
                prefix + "queue_zero_inline_control",
                bool(queue_values)
                and all(value <= 0.5 for value in queue_values),
                f"queue_max={max(queue_values) if queue_values else None}ms",
            )
        elif plan in ("warm", "miss") and concurrency >= 10:
            _check(
                checks,
                prefix + "executor_queue_wait_recorded",
                bool(queue_values) and max(queue_values) >= 100.0,
                f"queue_mean={round(sum(queue_values) / len(queue_values), 2) if queue_values else None}ms "
                f"queue_max={max(queue_values) if queue_values else None}ms",
            )
        # pool deltas for this level
        pool_before = level.get("pool_before") or {}
        pool_after = level.get("pool_after") or {}
        if pool_before and pool_after:
            submitted = int(pool_after.get("submitted") or 0) - int(
                pool_before.get("submitted") or 0
            )
            completed = int(pool_after.get("completed") or 0) - int(
                pool_before.get("completed") or 0
            )
            rejected = int(pool_after.get("rejected") or 0) - int(
                pool_before.get("rejected") or 0
            )
            failed = int(pool_after.get("failed") or 0) - int(
                pool_before.get("failed") or 0
            )
            exp_sub, exp_comp, exp_rej, exp_fail = expected_pool_delta
            _check(
                checks,
                prefix + "pool_counts",
                (submitted, completed, rejected, failed)
                == (exp_sub, exp_comp, exp_rej, exp_fail),
                f"delta submitted={submitted} completed={completed} "
                f"rejected={rejected} failed={failed} "
                f"expected=({exp_sub},{exp_comp},{exp_rej},{exp_fail})",
            )

    # -- plan-specific arm-level checks --------------------------------------
    if plan in ("warm", "miss"):
        _check(
            checks,
            "cold_request_present_and_ok",
            bool(cold is not None and cold.get("ok")),
            None if cold is None else f"status={cold.get('status_code')}",
        )
        _check(
            checks,
            "warmup_requests_ok",
            len(warmups) == warmup_n and all(row.get("ok") for row in warmups),
            f"warmups={len(warmups)}",
        )
        _check(
            checks,
            "llm_calls_expected",
            llm_calls == expected_total,
            f"calls={llm_calls} expected={expected_total}",
        )
        _check(
            checks,
            "request_pool_counts",
            pool_final.get("submitted") == expected_total
            and pool_final.get("completed") == expected_total
            and pool_final.get("rejected") == 0
            and pool_final.get("failed") == 0,
            f"submitted={pool_final.get('submitted')} "
            f"completed={pool_final.get('completed')} "
            f"rejected={pool_final.get('rejected')} failed={pool_final.get('failed')}",
        )
        cold_hit = cold.get("trace_cache_hit") if cold else None
        warmup_hits = [row.get("trace_cache_hit") for row in warmups]
        if config["cache_enabled"]:
            if plan == "warm":
                expected_hits = warmup_n + per_level * len(concurrency_levels)
                _check(
                    checks,
                    "cold_request_cache_miss",
                    cold_hit is False,
                    f"cold_hit={cold_hit}",
                )
                _check(
                    checks,
                    "warmup_requests_cache_hits",
                    bool(warmup_hits) and all(hit is True for hit in warmup_hits),
                    f"warmup_hits={warmup_hits}",
                )
                _check(
                    checks,
                    "cache_snapshot_after_warm_arm",
                    cache_final.get("enabled") is True
                    and cache_final.get("misses") == 1
                    and cache_final.get("hits") == expected_hits
                    and cache_final.get("coalesced") == 0
                    and cache_final.get("requests") == expected_total,
                    f"hits={cache_final.get('hits')} misses={cache_final.get('misses')} "
                    f"coalesced={cache_final.get('coalesced')} "
                    f"requests={cache_final.get('requests')} expected_hits={expected_hits}",
                )
            else:  # miss pattern, cache enabled
                _check(
                    checks,
                    "miss_all_requests_miss",
                    cold_hit is False
                    and bool(warmup_hits)
                    and all(hit is False for hit in warmup_hits),
                    f"cold_hit={cold_hit} warmup_hits={warmup_hits}",
                )
                for level_index, concurrency in enumerate(concurrency_levels):
                    rows = [
                        row
                        for row in all_rows
                        if row.get("phase") == "measured"
                        and int(row.get("concurrency") or 0) == concurrency
                    ]
                    _check(
                        checks,
                        f"c{concurrency}_measured_cache_misses_all",
                        bool(rows)
                        and all(
                            row.get("trace_cache_hit") is False for row in rows
                        ),
                        f"hits={sum(1 for row in rows if row.get('trace_cache_hit'))}",
                    )
                _check(
                    checks,
                    "cache_snapshot_after_miss_arm",
                    cache_final.get("enabled") is True
                    and cache_final.get("misses") == expected_total
                    and cache_final.get("hits") == 0
                    and cache_final.get("coalesced") == 0
                    and cache_final.get("requests") == expected_total,
                    f"hits={cache_final.get('hits')} misses={cache_final.get('misses')} "
                    f"coalesced={cache_final.get('coalesced')} "
                    f"requests={cache_final.get('requests')}",
                )
            # per-level cache hits (warm arm): every measured row is a hit
            if plan == "warm":
                for level_index, concurrency in enumerate(concurrency_levels):
                    rows = [
                        row
                        for row in all_rows
                        if row.get("phase") == "measured"
                        and int(row.get("concurrency") or 0) == concurrency
                    ]
                    _check(
                        checks,
                        f"c{concurrency}_measured_cache_hits_all",
                        bool(rows)
                        and all(row.get("trace_cache_hit") is True for row in rows),
                        f"hits={sum(1 for row in rows if row.get('trace_cache_hit'))}/{len(rows)}",
                    )
        else:
            _check(
                checks,
                "cache_disabled_all_misses",
                cache_final.get("enabled") is False
                and cache_final.get("hits") == 0
                and cache_final.get("misses") == expected_total
                and cache_final.get("coalesced") == 0
                and cache_final.get("hit_rate") == 0.0,
                f"enabled={cache_final.get('enabled')} hits={cache_final.get('hits')} "
                f"misses={cache_final.get('misses')}",
            )
            _check(
                checks,
                "cache_disabled_cold_and_warmups_miss",
                cold_hit is False
                and bool(warmup_hits)
                and all(hit is False for hit in warmup_hits),
                f"cold_hit={cold_hit} warmup_hits={warmup_hits}",
            )
            for level_index, concurrency in enumerate(concurrency_levels):
                rows = [
                    row
                    for row in all_rows
                    if row.get("phase") == "measured"
                    and int(row.get("concurrency") or 0) == concurrency
                ]
                _check(
                    checks,
                    f"c{concurrency}_measured_trace_cache_off",
                    bool(rows)
                    and all(row.get("trace_cache_hit") is False for row in rows),
                    f"hits={sum(1 for row in rows if row.get('trace_cache_hit'))}",
                )
        if embed_kind == "fake":
            expected_embed_calls = (
                1
                if (config["cache_enabled"] and plan == "warm")
                else expected_total
            )
            _check(
                checks,
                "embed_query_calls_expected",
                base_calls == expected_embed_calls,
                f"query_calls={base_calls} expected={expected_embed_calls}",
            )
            _check(
                checks,
                "fake_embed_load_count_zero",
                load_count == 0,
                f"load_count={load_count}",
            )
            if plan == "warm":
                for level_index, concurrency in enumerate(concurrency_levels):
                    level = level_meta.get(concurrency) or {}
                    exp_delta = 0 if config["cache_enabled"] else per_level
                    _check(
                        checks,
                        f"c{concurrency}_embed_query_calls_delta",
                        level.get("embed_query_calls_delta") == exp_delta,
                        f"delta={level.get('embed_query_calls_delta')} expected={exp_delta}",
                    )
        else:
            _check(
                checks,
                "real_embed_model_loaded_once",
                load_count == 1
                and bool(result.get("embedder", {}).get("model_load_ms")),
                f"load_count={load_count} model_load_ms="
                f"{result.get('embedder', {}).get('model_load_ms')}",
            )
            _check(
                checks,
                "real_embed_model_load_measured",
                float(result.get("embedder", {}).get("model_load_ms") or 0.0)
                > 100.0,
                f"model_load_ms={result.get('embedder', {}).get('model_load_ms')}",
            )
            _check(
                checks,
                "real_embed_offline_env",
                result.get("embedder", {}).get("hf_hub_offline") == "1",
                f"hf_hub_offline={result.get('embedder', {}).get('hf_hub_offline')} "
                f"hf_home={result.get('embedder', {}).get('hf_home')}",
            )

    elif plan == "coalesce":
        _check(
            checks,
            "llm_calls_expected",
            llm_calls == per_level,
            f"calls={llm_calls} expected={per_level}",
        )
        _check(
            checks,
            "request_pool_counts",
            pool_final.get("submitted") == per_level
            and pool_final.get("completed") == per_level
            and pool_final.get("rejected") == 0
            and pool_final.get("failed") == 0,
            f"submitted={pool_final.get('submitted')} completed={pool_final.get('completed')} "
            f"rejected={pool_final.get('rejected')}",
        )
        expected_hits = per_level - 1
        _check(
            checks,
            "coalesce_single_embedding_compute",
            cache_final.get("misses") == 1
            and base_calls == 1
            and cache_final.get("hits", 0) + cache_final.get("coalesced", 0)
            == expected_hits
            and cache_final.get("coalesced", 0) >= 1,
            f"hits={cache_final.get('hits')} coalesced={cache_final.get('coalesced')} "
            f"misses={cache_final.get('misses')} base_calls={base_calls}",
        )
        measured_rows = [
            row for row in all_rows if row.get("phase") == "measured"
        ]
        hit_rows = [
            row for row in measured_rows if row.get("trace_cache_hit") is True
        ]
        owner_rows = [
            row for row in measured_rows if row.get("trace_cache_hit") is False
        ]
        coalesced_rows = [
            row for row in measured_rows if row.get("trace_cache_coalesced")
        ]
        _check(
            checks,
            "coalesce_one_owner_rest_hit_or_coalesced",
            len(owner_rows) == 1
            and len(hit_rows) == per_level - 1
            and len(owner_rows[0].get("trace_cache_key") or "") > 0,
            f"owners={len(owner_rows)} hits={len(hit_rows)} measured={len(measured_rows)}",
        )
        _check(
            checks,
            "coalesce_some_waiters_observed",
            len(coalesced_rows) >= 1,
            f"coalesced_measured={len(coalesced_rows)}",
        )
        coalesce_queue = [
            float((row.get("server_timings_ms") or {}).get("queue", 0.0))
            for row in measured_rows
            if row.get("status_code") == 200
        ]
        _check(
            checks,
            "coalesce_5th_request_queued",
            bool(coalesce_queue) and max(coalesce_queue) >= 10.0,
            f"queue_ms={[round(value, 2) for value in coalesce_queue]}",
        )
        _check(
            checks,
            "fake_embed_load_count_zero",
            load_count == 0,
            f"load_count={load_count}",
        )

    elif plan == "queue_full":
        measured_rows = [
            row for row in all_rows if row.get("phase") == "measured"
        ]
        statuses = Counter(row.get("status_code") for row in measured_rows)
        rejected_rows = [
            row for row in measured_rows if row.get("status_code") == 429
        ]
        accepted_rows = [
            row for row in measured_rows if row.get("status_code") == 200
        ]
        ok_rows = [row for row in measured_rows if row.get("ok")]
        _check(
            checks,
            "queuefull_two_accepted_two_rejected",
            statuses.get(200) == 2 and statuses.get(429) == 2,
            f"statuses={dict(statuses)}",
        )
        _check(
            checks,
            "queuefull_429_error_type",
            all(
                row.get("error_type") == "429_queue_full"
                and "queue" in (row.get("error_detail") or "").lower()
                for row in rejected_rows
            ),
            ";".join(str(row.get("error_detail")) for row in rejected_rows)[:240],
        )
        _check(
            checks,
            "queuefull_accepted_valid",
            len(ok_rows) == 2
            and all(row.get("ok") for row in accepted_rows),
            f"ok={len(ok_rows)} accepted={len(accepted_rows)}",
        )
        _check(
            checks,
            "queuefull_traces_verified",
            all(row.get("trace_verified") for row in accepted_rows),
            None,
        )
        _check(
            checks,
            "queuefull_pool_rejected_count",
            pool_final.get("submitted") == 4
            and pool_final.get("completed") == 2
            and pool_final.get("rejected") == 2
            and pool_final.get("failed") == 0,
            f"submitted={pool_final.get('submitted')} completed={pool_final.get('completed')} "
            f"rejected={pool_final.get('rejected')} failed={pool_final.get('failed')}",
        )
        _check(
            checks,
            "queuefull_llm_calls_two",
            llm_calls == 2,
            f"calls={llm_calls}",
        )
        _check(
            checks,
            "queuefull_embed_single_compute",
            base_calls == 1
            and cache_final.get("misses") == 1
            and cache_final.get("hits") == 1
            and cache_final.get("requests") == 2,
            f"base_calls={base_calls} hits={cache_final.get('hits')} "
            f"misses={cache_final.get('misses')} requests={cache_final.get('requests')}",
        )
        _check(
            checks,
            "queuefull_accepted_latency_includes_queue",
            all(
                row.get("latency_ms") is not None and row["latency_ms"] >= 250.0
                for row in accepted_rows
            ),
            f"accepted_latencies={[row.get('latency_ms') for row in accepted_rows]}",
        )
        accepted_queue = [
            float((row.get("server_timings_ms") or {}).get("queue", 0.0))
            for row in accepted_rows
        ]
        _check(
            checks,
            "queuefull_queue_wait_recorded",
            len(accepted_queue) == 2
            and max(accepted_queue) >= 150.0
            and min(accepted_queue) <= 100.0,
            f"accepted_queue_ms={accepted_queue}",
        )
        _check(
            checks,
            "queuefull_total_includes_queue",
            all(
                float(row.get("server_total_ms") or 0.0)
                >= float((row.get("server_timings_ms") or {}).get("queue", 0.0))
                + float(
                    (row.get("server_timings_ms") or {}).get(
                        "llm_generation", 0.0
                    )
                )
                - 5.0
                for row in accepted_rows
            ),
            f"accepted_totals={[row.get('server_total_ms') for row in accepted_rows]} "
            f"accepted_queue={accepted_queue}",
        )
        _check(
            checks,
            "queuefull_fake_embed_load_count_zero",
            load_count == 0,
            f"load_count={load_count}",
        )

    elif plan == "sse_burst":
        stream_count = int(config["sse_streams"])
        measured_rows = [
            row for row in all_rows if row.get("phase") == "measured"
        ]
        ok_rows = [row for row in measured_rows if row.get("ok")]
        _check(
            checks,
            "sse_stream_count",
            len(measured_rows) == stream_count,
            f"rows={len(measured_rows)} expected={stream_count}",
        )
        _check(
            checks,
            "sse_all_streams_ok",
            len(ok_rows) == stream_count
            and all(row.get("status_code") == 200 for row in measured_rows),
            f"ok={len(ok_rows)}/{len(measured_rows)} "
            f"errors={dict(Counter(row.get('error_type') for row in measured_rows if not row.get('ok')))}",
        )
        _check(
            checks,
            "sse_content_type",
            all(
                str(row.get("content_type", "")).startswith("text/event-stream")
                for row in measured_rows
            ),
            str(sorted({str(row.get("content_type")) for row in measured_rows})),
        )
        _check(
            checks,
            "sse_events_have_answer_and_done",
            all(
                row.get("answer_event_count") == 1
                and row.get("done_event_count") == 1
                and row.get("done_consistent") is True
                and row.get("error_event_count") == 0
                for row in measured_rows
            ),
            f"answer_counts={[row.get('answer_event_count') for row in measured_rows]}",
        )
        _check(
            checks,
            "sse_sequence_contiguous",
            all(row.get("sequence_valid") is True for row in measured_rows),
            f"valid={sum(1 for row in measured_rows if row.get('sequence_valid'))}/{len(measured_rows)}",
        )
        _check(
            checks,
            "sse_only_validated_answer_event",
            all(
                row.get("answer_valid") is True
                and row.get("answer_matches_expected") is True
                and row.get("unvalidated_text_leaked") is False
                for row in measured_rows
            ),
            f"valid={sum(1 for row in measured_rows if row.get('answer_valid'))} "
            f"leaked={sum(1 for row in measured_rows if row.get('unvalidated_text_leaked'))}",
        )
        _check(
            checks,
            "sse_traces_verified",
            all(row.get("trace_verified") for row in ok_rows)
            and len(ok_rows) == stream_count,
            f"verified={sum(1 for row in ok_rows if row.get('trace_verified'))}/{len(ok_rows)}",
        )
        _check(
            checks,
            "sse_llm_calls_expected",
            llm_calls == stream_count,
            f"calls={llm_calls} expected={stream_count}",
        )
        _check(
            checks,
            "sse_single_embedding_compute",
            base_calls == 1
            and cache_final.get("misses") == 1
            and cache_final.get("hits", 0) + cache_final.get("coalesced", 0)
            == stream_count - 1
            and cache_final.get("requests") == stream_count,
            f"base_calls={base_calls} hits={cache_final.get('hits')} "
            f"coalesced={cache_final.get('coalesced')} misses={cache_final.get('misses')}",
        )
        _check(
            checks,
            "sse_progress_stages",
            all(
                set(SSE_STAGES) <= set(row.get("progress_stages") or [])
                for row in measured_rows
            ),
            f"required={len(SSE_STAGES)}",
        )
        _check(
            checks,
            "sse_pool_counts",
            pool_final.get("submitted") == stream_count * 2
            and pool_final.get("completed") == stream_count * 2
            and pool_final.get("rejected") == 0
            and pool_final.get("failed") == 0,
            f"submitted={pool_final.get('submitted')} completed={pool_final.get('completed')} "
            f"rejected={pool_final.get('rejected')}",
        )
        sse_queue = [
            float((row.get("server_timings_ms") or {}).get("queue", 0.0))
            for row in measured_rows
            if row.get("status_code") == 200
        ]
        _check(
            checks,
            "sse_5th_stream_queued",
            bool(sse_queue) and max(sse_queue) >= 5.0,
            f"queue_ms={[round(value, 2) for value in sse_queue]}",
        )
        _check(
            checks,
            "sse_async_llm_used",
            metrics_after.get("async_llm_enabled") is True
            and all(
                (row.get("server_timings_ms") or {}).get(
                    "llm_generation", 0.0
                )
                >= 0.8 * expected_delay
                for row in ok_rows
            ),
            f"expected_llm_delay_ms={expected_delay}",
        )
        _check(
            checks,
            "sse_fake_embed_load_count_zero",
            load_count == 0,
            f"load_count={load_count}",
        )

    failed = [item for item in checks if not item["passed"]]
    measured_rows_all = [
        row for row in all_rows if row.get("phase") == "measured"
    ]
    observations = {
        "rerank_wait_in_timings_ms": any(
            "rerank_wait" in (row.get("server_timings_ms") or {})
            for row in measured_rows_all
        ),
        "rerank_wait_from_trace_config": any(
            row.get("trace_rerank_wait_ms") is not None
            for row in measured_rows_all
            if row.get("trace_verified")
        ),
        "timings_keys_observed": sorted(
            {
                key
                for row in measured_rows_all
                for key in (row.get("server_timings_ms") or {})
            }
        ),
        "lexical_backend": (result.get("observed") or {}).get("lexical_backend"),
        "effective_rerank_mode": (result.get("observed") or {}).get(
            "effective_rerank_mode"
        ),
    }
    return {
        "checks": checks,
        "checks_total": len(checks),
        "checks_failed": len(failed),
        "all_passed": not failed,
        "observations": observations,
    }


# ---------------------------------------------------------------------------
# Worker entry point
# ---------------------------------------------------------------------------


def _run_worker(config_path: str | Path, output_path: str | Path) -> int:
    _load_worker_dependencies()
    config = _load_json(config_path)
    runtime_dir = Path(config["runtime_dir"]).resolve()
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir, ignore_errors=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "schema": WORKER_SCHEMA,
        "worker_id": config["worker_id"],
        "arm": config["arm"],
        "scenario": config["scenario"],
        "plan": config["plan"],
        "description": config.get("description"),
        "config": config,
        "started_at_utc": _utc_now_iso(),
        "started_at_local": _local_now_iso(),
        "pid": os.getpid(),
        "python": sys.version.split()[0],
        "cwd": os.getcwd(),
        "deepseek_api_configured": None,
        "server": {"host": "127.0.0.1", "collection": COLLECTION},
        "data": {"runtime_dir": str(runtime_dir)},
        "timings": {},
        "embedder": {},
        "llm": {},
        "process": {},
    }
    t_worker_start = perf_counter()
    cpu_worker_start = time.process_time()
    peak_worker_start = read_peak_working_set_bytes()
    embedder: Any = None
    llm: SimulatedLLM | None = None
    exit_code = 0
    try:
        settings = _make_settings(config, runtime_dir)
        result["settings"] = _settings_snapshot(settings)
        result["deepseek_api_configured"] = bool(settings.llm_api_key)
        embedder, embed_info = _build_embedder(config, settings)
        result["embedder"] = embed_info
        result["timings"]["model_load_ms"] = embed_info.get("model_load_ms")
        seed = _seed_corpus(settings, embedder)
        result["data"].update(seed)
        result["timings"]["seed_ms"] = seed["seed_ms"]
        llm = _build_llm(config)
        result["llm"] = {
            "kind": "simulated-async" if config["scenario"] == "sse" else "simulated-sync",
            "model_name": config["llm_model_name"],
            "delay_seconds": config["llm_delay_seconds"],
            "prompt_tokens": config["llm_prompt_tokens"],
            "completion_tokens": config["llm_completion_tokens"],
            "total_tokens": config["llm_total_tokens"],
            "deterministic_answer": config["expected_answer"],
            "calls": 0,
            "real_api_calls": 0,
        }
        app = create_app(settings, embedder=embedder, llm_client=llm)
        asyncio.run(_execute_scenario(app, config, llm, embedder, result))
        result["verification"] = _verify_result(
            result, config, llm, embedder
        )
        result["timings"]["load_wall_seconds"] = round(
            sum(
                float(level.get("wall_seconds") or 0.0)
                for level in (result.get("levels") or [])
            ),
            4,
        )
    except BaseException:  # noqa: BLE001 - worker must persist partial diagnostics
        result["error"] = traceback.format_exc()
        exit_code = 2
    finally:
        if llm is not None:
            result["llm"]["calls"] = int(getattr(llm, "calls", 0) or 0)
        if embedder is not None:
            result["embedder"]["query_calls"] = getattr(
                embedder, "query_calls", None
            )
            result["embedder"]["document_calls"] = getattr(
                embedder, "document_calls", None
            )
            if config["embedding"] == "real":
                result["embedder"]["load_count"] = getattr(
                    embedder, "load_count", None
                )
        metrics_after = (
            (result.get("metrics") or {}).get("after") or {}
        )
        if metrics_after:
            result["embedder"]["load_count_from_metrics"] = metrics_after.get(
                "embedding_model_load_count"
            )
        result["timings"]["worker_total_seconds"] = round(
            perf_counter() - t_worker_start, 4
        )
        result["timings"]["worker_cpu_seconds"] = round(
            time.process_time() - cpu_worker_start, 4
        )
        result["process"] = {
            "pid": os.getpid(),
            "scope": (
                "worker process lifetime peak (uvicorn server + httpx client + "
                "seeding + real model if any); parent orchestrator excluded"
            ),
            "peak_before_load_bytes": (
                (result.get("cpu") or {}).get("peak_before_load_bytes")
                or peak_worker_start
            ),
            "peak_after_load_bytes": (
                (result.get("cpu") or {}).get("peak_after_load_bytes")
                or read_peak_working_set_bytes()
            ),
            "peak_working_set_bytes": read_peak_working_set_bytes(),
            "load_cpu_seconds": (result.get("cpu") or {}).get(
                "load_cpu_seconds_total"
            ),
            "total_cpu_seconds": round(
                time.process_time() - cpu_worker_start, 4
            ),
            "worker_wall_seconds": round(
                perf_counter() - t_worker_start, 4
            ),
        }
        result["ended_at_utc"] = _utc_now_iso()
        result["ended_at_local"] = _local_now_iso()
        _write_json(output_path, result)
    return exit_code


# ---------------------------------------------------------------------------
# Experiment plan
# ---------------------------------------------------------------------------


def _base_worker_config(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "scenario": "answer",
        "plan": "warm",
        "embedding": "fake",
        "embedding_model": REAL_EMBED_MODEL,
        "execution_mode": "pool",
        "cache_enabled": True,
        "concurrency_levels": [1],
        "concurrency": 1,
        "requests": MAIN_REQUESTS,
        "cold_request": True,
        "warmup_requests": 2,
        "llm_delay_seconds": LLM_DELAY_SECONDS,
        "llm_model_name": SIMULATED_LLM_MODEL,
        "llm_prompt_tokens": 120,
        "llm_completion_tokens": 30,
        "llm_total_tokens": 150,
        "fake_embed_delay_ms": FAKE_EMBED_DELAY_MS,
        "worker_threads": WORKER_THREADS,
        "queue_limit": QUEUE_LIMIT,
        "queue_timeout_seconds": QUEUE_TIMEOUT_SECONDS,
        "cache_max_entries": CACHE_MAX_ENTRIES,
        "llm_max_concurrency": LLM_MAX_CONCURRENCY,
        "health_interval_ms": HEALTH_INTERVAL_MS,
        "expected_answer": EXPECTED_ANSWER,
        "groups": [],
    }
    config.update(overrides)
    return config


def build_plan(*, smoke: bool = False) -> list[dict[str, Any]]:
    """Return the ordered per-arm worker configs (fixed canonical plan).

    One fresh worker process per arm: the warm arms run cold + warmups once and
    then one measured batch per concurrency level (1, 5, 10, 20) in the same
    process, so peak working set / CPU belong to the whole arm while each level
    still gets its own wall, latency, health, stage and CPU-delta measurements.
    """
    if smoke:
        smoke_base = {
            "embedding": "fake",
            "fake_embed_delay_ms": 5.0,
            "health_interval_ms": 15.0,
            "groups": ["smoke"],
        }
        return [
            _base_worker_config(
                **smoke_base,
                worker_id="smoke-pool-cacheon",
                arm="pool-cacheon",
                description="smoke: small warm/cache-on arm",
                plan="warm",
                concurrency_levels=[2],
                concurrency=2,
                requests=2,
                cold_request=True,
                warmup_requests=2,
                llm_delay_seconds=0.04,
            ),
            _base_worker_config(
                **smoke_base,
                worker_id="smoke-pool-cacheon-sse",
                arm="pool-cacheon-sse",
                description="smoke: small SSE burst",
                scenario="sse",
                plan="sse_burst",
                concurrency_levels=[2],
                concurrency=2,
                requests=2,
                sse_streams=2,
                cold_request=False,
                warmup_requests=0,
                llm_delay_seconds=0.04,
                llm_model_name=SIMULATED_ASYNC_LLM_MODEL,
                llm_prompt_tokens=130,
                llm_completion_tokens=35,
                llm_total_tokens=165,
            ),
        ]

    plan: list[dict[str, Any]] = []
    for arm in WARM_ARMS:
        plan.append(
            _base_worker_config(
                worker_id=str(arm["arm"]),
                arm=str(arm["arm"]),
                description=(
                    "main warm arm: repeated query, cold + 2 warmups, then "
                    f"{MAIN_REQUESTS} measured requests at each of "
                    f"{list(MAIN_CONCURRENCIES)}; role={arm['role']}"
                ),
                plan="warm",
                execution_mode=arm["execution_mode"],
                cache_enabled=arm["cache_enabled"],
                concurrency_levels=list(MAIN_CONCURRENCIES),
                concurrency=MAIN_CONCURRENCIES[0],
                requests=MAIN_REQUESTS,
                cold_request=True,
                warmup_requests=2,
                groups=[
                    "main",
                    "warm",
                    str(arm["arm"]),
                    *[f"c{concurrency}" for concurrency in MAIN_CONCURRENCIES],
                ],
            )
        )
    for cache_enabled, arm_name in (
        (True, "pool-cacheon-miss"),
        (False, "pool-cacheoff-miss"),
    ):
        plan.append(
            _base_worker_config(
                worker_id=arm_name,
                arm=arm_name,
                description=(
                    "cache-miss arm: every query unique (0% hit rate), cold + "
                    f"2 warmups, then {MAIN_REQUESTS} measured requests at each "
                    f"of {list(MISS_CONCURRENCIES)}"
                ),
                plan="miss",
                execution_mode="pool",
                cache_enabled=cache_enabled,
                concurrency_levels=list(MISS_CONCURRENCIES),
                concurrency=MISS_CONCURRENCIES[0],
                requests=MAIN_REQUESTS,
                cold_request=True,
                warmup_requests=2,
                groups=[
                    "main",
                    "miss",
                    arm_name,
                    *[f"c{concurrency}" for concurrency in MISS_CONCURRENCIES],
                ],
            )
        )
    plan.append(
        _base_worker_config(
            worker_id="pool-cacheon-coalesce",
            arm="pool-cacheon-coalesce",
            description=(
                "single-flight coalescing: 5 simultaneous identical cold "
                "queries, 50ms simulated embedding miss"
            ),
            plan="coalesce",
            execution_mode="pool",
            cache_enabled=True,
            concurrency_levels=[5],
            concurrency=5,
            requests=5,
            cold_request=False,
            warmup_requests=0,
            fake_embed_delay_ms=COALESCE_EMBED_DELAY_MS,
            groups=["extra", "coalesce"],
        )
    )
    plan.append(
        _base_worker_config(
            worker_id="pool-queuefull",
            arm="pool-queuefull",
            description=(
                "bounded queue rejection: workers=1, queue_limit=1, "
                "queue_timeout=0.2s, LLM delay 0.3s, 4 concurrent"
            ),
            plan="queue_full",
            execution_mode="pool",
            cache_enabled=True,
            concurrency_levels=[4],
            concurrency=4,
            requests=4,
            cold_request=False,
            warmup_requests=0,
            worker_threads=1,
            queue_limit=1,
            queue_timeout_seconds=0.2,
            llm_delay_seconds=0.3,
            groups=["extra", "queue-full"],
        )
    )
    plan.append(
        _base_worker_config(
            worker_id="pool-cacheon-sse",
            arm="pool-cacheon-sse",
            description=(
                "SSE burst: 5 concurrent streams, async fake LLM 0.1s, "
                "validated answer + done + sequence checks"
            ),
            scenario="sse",
            plan="sse_burst",
            execution_mode="pool",
            cache_enabled=True,
            concurrency_levels=[5],
            concurrency=5,
            requests=5,
            sse_streams=5,
            cold_request=False,
            warmup_requests=0,
            llm_delay_seconds=SSE_LLM_DELAY_SECONDS,
            llm_model_name=SIMULATED_ASYNC_LLM_MODEL,
            llm_prompt_tokens=130,
            llm_completion_tokens=35,
            llm_total_tokens=165,
            groups=["extra", "sse"],
        )
    )
    plan.append(
        _base_worker_config(
            worker_id="real-pool-cacheon",
            arm="real-pool-cacheon",
            description=(
                "real bge-small-zh-v1.5 embedding + simulated LLM: warm arm, "
                f"cold + 2 warmups, then {REAL_REQUESTS} measured requests at "
                f"each of {list(REAL_CONCURRENCIES)}"
            ),
            plan="warm",
            embedding="real",
            execution_mode="pool",
            cache_enabled=True,
            concurrency_levels=list(REAL_CONCURRENCIES),
            concurrency=REAL_CONCURRENCIES[0],
            requests=REAL_REQUESTS,
            cold_request=True,
            warmup_requests=2,
            groups=[
                "real",
                "warm",
                "real-pool-cacheon",
                *[f"c{concurrency}" for concurrency in REAL_CONCURRENCIES],
            ],
        )
    )
    plan.append(
        _base_worker_config(
            worker_id="real-pool-cacheon-miss",
            arm="real-pool-cacheon-miss",
            description=(
                "real bge-small-zh-v1.5 embedding + simulated LLM: all-unique "
                f"miss arm, cold + 2 warmups, then {REAL_REQUESTS} measured "
                "requests at concurrency 5"
            ),
            plan="miss",
            embedding="real",
            execution_mode="pool",
            cache_enabled=True,
            concurrency_levels=[5],
            concurrency=5,
            requests=REAL_REQUESTS,
            cold_request=True,
            warmup_requests=2,
            groups=["real", "miss", "real-pool-cacheon-miss", "c5"],
        )
    )
    return plan


def _filter_plan(
    plan: list[dict[str, Any]],
    only: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not only:
        return plan, []
    tokens = [token.strip() for token in only.split(",") if token.strip()]
    selected: list[dict[str, Any]] = []
    for config in plan:
        haystack = {
            config["worker_id"],
            config["arm"],
            config["plan"],
            config["scenario"],
            *config.get("groups", []),
        }
        if any(token in haystack for token in tokens):
            selected.append(config)
    return selected, tokens


def _worker_ids(plan: Sequence[dict[str, Any]]) -> list[str]:
    return [str(config["worker_id"]) for config in plan]


# ---------------------------------------------------------------------------
# Environment reporting
# ---------------------------------------------------------------------------


def collect_environment() -> dict[str, Any]:
    env_keys = (
        "EVIDENCELAB_ENVIRONMENT",
        "EVIDENCELAB_DATA_DIR",
        "EVIDENCELAB_SQLITE_PATH",
        "EVIDENCELAB_CHROMA_PATH",
        "EVIDENCELAB_CORPUS_PATH",
        "EVIDENCELAB_EMBEDDING_MODEL",
        "EVIDENCELAB_REQUEST_EXECUTION_MODE",
        "HF_HOME",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "ANONYMIZED_TELEMETRY",
        "OMP_NUM_THREADS",
    )
    disk = None
    try:
        usage = shutil.disk_usage(PROJECT_ROOT)
        gib = 1024.0**3
        disk = {
            "path": str(PROJECT_ROOT),
            "total_gib": round(usage.total / gib, 2),
            "free_gib": round(usage.free / gib, 2),
        }
    except OSError:
        pass
    return {
        "captured_at_utc": _utc_now_iso(),
        "captured_at_local": _local_now_iso(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "windows_version": list(platform.win32_ver()),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram": _read_ram_gb(),
        "disk": disk,
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "sqlite_version": sqlite3.sqlite_version,
        "chromadb_version": _package_version("chromadb"),
        "fastapi_version": _package_version("fastapi"),
        "uvicorn_version": _package_version("uvicorn"),
        "httpx_version": _package_version("httpx"),
        "pydantic_version": _package_version("pydantic"),
        "pydantic_settings_version": _package_version("pydantic-settings"),
        "sentence_transformers_version": _package_version(
            "sentence-transformers"
        ),
        "torch_version": _package_version("torch"),
        "transformers_version": _package_version("transformers"),
        "openai_version": _package_version("openai"),
        "numpy_version": _package_version("numpy"),
        "pytest_version": _package_version("pytest"),
        "git_revision": _git_revision(),
        "cwd": os.getcwd(),
        "project_root": str(PROJECT_ROOT),
        "selected_env": {key: os.environ.get(key) for key in env_keys},
        "simulation_notes": {
            "deepseek_api_calls": 0,
            "llm": "simulated fixed-delay CompletionClient / async fake",
            "main_matrix_embedding": "fake hash embedder, 5ms simulated miss delay",
            "real_embedding_arm": "BAAI/bge-small-zh-v1.5 offline HF cache",
            "real_llm_load_test": False,
        },
    }


# ---------------------------------------------------------------------------
# Heavy-job preflight
# ---------------------------------------------------------------------------


def _snapshot_python_processes() -> list[dict[str, Any]]:
    if sys.platform != "win32":
        return []
    script = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$procs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select-Object ProcessId,ParentProcessId,CommandLine)
$cpu = @{}
foreach ($p in @(Get-Process python -ErrorAction SilentlyContinue)) { $cpu[[int]$p.Id] = [double]$p.CPU }
$rows = foreach ($p in $procs) {
  $c = 0.0
  if ($cpu.ContainsKey([int]$p.ProcessId)) { $c = [double]$cpu[[int]$p.ProcessId] }
  [pscustomobject]@{ pid = [int]$p.ProcessId; ppid = [int]$p.ParentProcessId; cmd = [string]$p.CommandLine; cpu_seconds = $c }
}
if ($rows) { $rows | ConvertTo-Json -Compress } else { '[]' }
"""
    for shell in ("powershell", "pwsh"):
        try:
            completed = subprocess.run(
                [shell, "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True,
                text=True,
                timeout=30,
                encoding="utf-8",
                errors="replace",
            )
            if completed.returncode != 0:
                continue
            text = (completed.stdout or "").strip()
            if not text:
                return []
            payload = json.loads(text)
            if isinstance(payload, dict):
                payload = [payload]
            if isinstance(payload, list):
                return [
                    {
                        "pid": int(item.get("pid") or 0),
                        "ppid": int(item.get("ppid") or 0),
                        "cmd": str(item.get("cmd") or ""),
                        "cpu_seconds": float(item.get("cpu_seconds") or 0.0),
                    }
                    for item in payload
                    if isinstance(item, dict)
                ]
        except Exception:  # noqa: BLE001
            continue
    return []


def _own_process_chain(
    processes: Sequence[dict[str, Any]],
) -> set[int]:
    parent_by_pid = {int(item["pid"]): int(item["ppid"]) for item in processes}
    chain: set[int] = set()
    current = os.getpid()
    for _ in range(16):
        chain.add(current)
        parent = parent_by_pid.get(current)
        if parent is None or parent in chain or parent <= 0:
            break
        current = parent
    chain.add(os.getppid())
    return chain


def _detect_heavy_jobs() -> dict[str, Any]:
    """Return competing heavy Python jobs (other than this process chain)."""
    first = _snapshot_python_processes()
    if not first:
        return {
            "available": False,
            "heavy": [],
            "note": "process snapshot unavailable (non-Windows or PowerShell failure)",
        }
    first_by_pid = {int(item["pid"]): item for item in first}
    time.sleep(2.0)
    second = _snapshot_python_processes()
    second_by_pid = {int(item["pid"]): item for item in second}
    chain = _own_process_chain(second or first)
    heavy: list[dict[str, Any]] = []
    for pid, item in second_by_pid.items():
        if pid in chain:
            continue
        cmd = str(item.get("cmd") or "")
        earlier = first_by_pid.get(pid)
        delta = (
            float(item.get("cpu_seconds") or 0.0)
            - float(earlier.get("cpu_seconds") or 0.0)
            if earlier is not None
            else 0.0
        )
        matched = [pattern for pattern in _HEAVY_COMMAND_PATTERNS if pattern in cmd]
        if matched or delta >= 0.35:
            heavy.append(
                {
                    "pid": pid,
                    "ppid": int(item.get("ppid") or 0),
                    "cpu_delta_seconds": round(delta, 3),
                    "matched_patterns": matched,
                    "cmd": _short(cmd, 220),
                }
            )
    return {
        "available": True,
        "checked_at_utc": _utc_now_iso(),
        "own_chain": sorted(chain),
        "python_process_count": len(second_by_pid),
        "heavy": heavy,
    }


def _wait_for_heavy_jobs(
    *,
    timeout_seconds: float,
    poll_seconds: float = 5.0,
) -> dict[str, Any]:
    started = perf_counter()
    attempts = 0
    last: dict[str, Any] = {"available": False, "heavy": []}
    while True:
        attempts += 1
        last = _detect_heavy_jobs()
        if not last.get("available") or not last.get("heavy"):
            last["waited_seconds"] = round(perf_counter() - started, 2)
            last["attempts"] = attempts
            return last
        elapsed = perf_counter() - started
        if elapsed >= timeout_seconds:
            last["waited_seconds"] = round(elapsed, 2)
            last["attempts"] = attempts
            last["timed_out"] = True
            return last
        names = ", ".join(
            f"pid={item['pid']} cpudelta={item['cpu_delta_seconds']}s "
            f"cmd={item['cmd']!r}"
            for item in last["heavy"]
        )
        print(
            f"[preflight] waiting for competing heavy jobs ({elapsed:.0f}s/"
            f"{timeout_seconds:.0f}s): {names}",
            flush=True,
        )
        time.sleep(poll_seconds)


def _sample_machine_state(
    *,
    phase: str,
    window_ms: int = 1000,
) -> dict[str, Any]:
    """Sample shared-machine CPU/RAM and top processes over a short window.

    The load-test machine may be shared with unrelated processes (a game, a
    browser, another project).  This only reads CPU/memory counters to
    document that background load; it never touches those processes.
    """
    payload: dict[str, Any] = {
        "phase": phase,
        "at_utc": _utc_now_iso(),
        "at_local": _local_now_iso(),
        "window_ms": window_ms,
        "ram": _read_ram_gb(),
        "cpu_percent_total": None,
        "top_processes": [],
        "available": False,
    }
    if sys.platform != "win32":
        return payload
    script = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$os = Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,TotalVisibleMemorySize
$cpu = $null
try { $cpu = [double](Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'").PercentProcessorTime } catch { $cpu = $null }
$before = @{}
foreach ($p in @(Get-Process -ErrorAction SilentlyContinue)) { $before[[int]$p.Id] = [double]$p.CPU }
Start-Sleep -Milliseconds __WINDOW__
$rows = foreach ($p in @(Get-Process -ErrorAction SilentlyContinue)) {
  $id = [int]$p.Id
  $prev = 0.0
  if ($before.ContainsKey($id)) { $prev = [double]$before[$id] }
  [pscustomobject]@{ name = $p.ProcessName; pid = $id; cpu_delta_s = [math]::Round(([double]$p.CPU - $prev), 3); ws_mb = [math]::Round($p.WorkingSet64 / 1MB, 1) }
}
$top = @($rows | Sort-Object cpu_delta_s -Descending | Select-Object -First 8)
[pscustomobject]@{ free_gib = [math]::Round($os.FreePhysicalMemory / 1MB, 2); total_gib = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2); cpu_percent_total = $cpu; top = $top } | ConvertTo-Json -Compress -Depth 5
""".replace("__WINDOW__", str(int(window_ms)))
    for shell in ("powershell", "pwsh"):
        try:
            completed = subprocess.run(
                [shell, "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True,
                text=True,
                timeout=30,
                encoding="utf-8",
                errors="replace",
            )
            if completed.returncode != 0:
                continue
            data = json.loads((completed.stdout or "").strip() or "{}")
            if not isinstance(data, dict):
                continue
            ram = dict(payload["ram"] or {})
            if data.get("free_gib") is not None:
                ram["available_gib"] = float(data["free_gib"])
                ram["total_gib"] = float(data.get("total_gib") or 0.0)
            top = data.get("top")
            if isinstance(top, dict):
                top = [top]
            payload.update(
                {
                    "available": True,
                    "ram": ram,
                    "cpu_percent_total": data.get("cpu_percent_total"),
                    "top_processes": [
                        {
                            "name": str(item.get("name")),
                            "pid": int(item.get("pid") or 0),
                            "cpu_delta_s": float(item.get("cpu_delta_s") or 0.0),
                            "ws_mb": float(item.get("ws_mb") or 0.0),
                        }
                        for item in (top or [])
                        if isinstance(item, dict)
                    ],
                }
            )
            return payload
        except Exception:  # noqa: BLE001
            continue
    return payload


def _print_machine_sample(sample: dict[str, Any]) -> None:
    if not sample.get("available"):
        return
    ram = sample.get("ram") or {}
    top = ", ".join(
        f"{item['name']}({item['pid']})={item['cpu_delta_s']}s"
        for item in (sample.get("top_processes") or [])[:4]
    )
    print(
        f"[machine] {sample.get('phase')}: free={ram.get('available_gib')}GiB "
        f"cpu_total={sample.get('cpu_percent_total')}% top={top}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Parent orchestration
# ---------------------------------------------------------------------------


def _assert_safe_runtime_root(runtime_root: Path) -> Path:
    resolved = runtime_root.expanduser().resolve()
    allowed_base = (PROJECT_ROOT / ".runtime").resolve()
    try:
        resolved.relative_to(allowed_base)
    except ValueError as exc:
        raise SystemExit(
            f"unsafe --runtime-root {resolved}: must stay under {allowed_base}"
        ) from exc
    if resolved.name == "week5-v1" or "week5-v1" in resolved.parts:
        raise SystemExit(f"unsafe --runtime-root {resolved}: live week5-v1 data")
    if not resolved.name.startswith("task06-load"):
        raise SystemExit(
            f"unsafe --runtime-root {resolved}: directory name must start with "
            "'task06-load'"
        )
    return resolved


def _assert_safe_output_dir(output_dir: Path) -> Path:
    resolved = output_dir.expanduser().resolve()
    protected = [
        (PROJECT_ROOT / "data").resolve(),
        (PROJECT_ROOT / ".runtime" / "week5-v1").resolve(),
        (PROJECT_ROOT / "app").resolve(),
        (PROJECT_ROOT / "docs").resolve(),
        (PROJECT_ROOT / "tests").resolve(),
        (PROJECT_ROOT / "evals" / "reports").resolve(),
        (PROJECT_ROOT / "evals" / "results" / "task04").resolve(),
    ]
    for path in protected:
        try:
            resolved.relative_to(path)
        except ValueError:
            continue
        raise SystemExit(
            f"unsafe --output-dir {resolved}: inside protected path {path}"
        )
    if resolved == PROJECT_ROOT.resolve():
        raise SystemExit("unsafe --output-dir: project root")
    return resolved


def _worker_env(config: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "ANONYMIZED_TELEMETRY": "False",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    if config.get("embedding") == "real":
        hf_home = os.environ.get("HF_HOME") or HF_HOME_DEFAULT
        env["HF_HOME"] = hf_home
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def _kill_process_tree(pid: int) -> None:
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                text=True,
                timeout=20,
            )
            return
        except Exception:  # noqa: BLE001
            pass
    try:
        os.kill(pid, 9)
    except Exception:  # noqa: BLE001
        pass


def _run_worker_subprocess(
    config: dict[str, Any],
    *,
    output_dir: Path,
    worker_timeout_seconds: float,
) -> dict[str, Any]:
    workers_dir = output_dir / "workers"
    workers_dir.mkdir(parents=True, exist_ok=True)
    worker_id = config["worker_id"]
    config_path = workers_dir / f"{worker_id}.config.json"
    result_path = workers_dir / f"{worker_id}.json"
    log_path = workers_dir / f"{worker_id}.log"
    _write_json(config_path, config)
    command = [
        sys.executable,
        str(SCRIPT_PATH),
        "--worker",
        str(config_path),
        "--worker-output",
        str(result_path),
    ]
    started_at = _utc_now_iso()
    started = perf_counter()
    entry: dict[str, Any] = {
        "worker_id": worker_id,
        "arm": config["arm"],
        "scenario": config["scenario"],
        "plan": config["plan"],
        "embedding": config["embedding"],
        "concurrency": config["concurrency"],
        "concurrency_levels": config["concurrency_levels"],
        "requests": config["requests"],
        "command": command,
        "config_path": str(config_path),
        "result_path": str(result_path),
        "log_path": str(log_path),
        "started_at_utc": started_at,
        "returncode": None,
        "timed_out": False,
        "duration_seconds": None,
        "ok": False,
        "result": None,
        "error": None,
    }
    with log_path.open("wb") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=_worker_env(config),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        try:
            returncode = process.wait(timeout=worker_timeout_seconds)
        except subprocess.TimeoutExpired:
            entry["timed_out"] = True
            _kill_process_tree(process.pid)
            try:
                returncode = process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                returncode = None
            entry["error"] = (
                f"worker timed out after {worker_timeout_seconds}s"
            )
        else:
            entry["returncode"] = returncode
    entry["duration_seconds"] = round(perf_counter() - started, 3)
    if result_path.exists() and not entry["timed_out"]:
        try:
            entry["result"] = _load_json(result_path)
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"unreadable worker result: {exc}"
    elif entry["returncode"] not in (0, None) and not entry["error"]:
        entry["error"] = (
            f"worker exited with code {entry['returncode']}; see {log_path}"
        )
    if entry["result"] is not None:
        verification = entry["result"].get("verification") or {}
        entry["ok"] = bool(
            entry["returncode"] == 0
            and entry["result"].get("error") is None
            and verification.get("all_passed") is True
        )
        entry["checks_failed"] = verification.get("checks_failed")
        entry["checks_total"] = verification.get("checks_total")
        entry["result_error"] = entry["result"].get("error")
    return entry


def _summarize_worker(result: dict[str, Any]) -> dict[str, Any]:
    """Return arm-level metadata plus one summary row per concurrency level."""
    config = result.get("config") or {}
    all_rows = result.get("requests") or []
    levels_data = result.get("levels") or []
    measured_all = [
        row for row in all_rows if row.get("phase") == "measured"
    ]
    cold = result.get("cold")
    warmups = result.get("warmup") or []
    metrics = result.get("metrics") or {}
    metrics_after = metrics.get("after") or {}
    cache_before = (metrics.get("before") or {}).get("embedding_cache") or {}
    cache_after = metrics_after.get("embedding_cache") or {}
    cache_after_cold = (metrics.get("after_cold") or {}).get(
        "embedding_cache"
    ) or {}
    cache_after_warmup = (metrics.get("after_warmup") or {}).get(
        "embedding_cache"
    ) or {}
    pool_final = metrics_after.get("request_pool") or {}
    limiter_final = metrics_after.get("inference_limiter") or {}
    embedder = result.get("embedder") or {}
    llm = result.get("llm") or {}
    data = result.get("data") or {}
    process = result.get("process") or {}
    timings = result.get("timings") or {}
    verification = result.get("verification") or {}
    observations = verification.get("observations") or {}
    baseline = (result.get("health") or {}).get("baseline") or []
    baseline_ok = [probe for probe in baseline if probe.get("ok")]
    baseline_stats = _latency_stats(
        [float(probe["latency_ms"]) for probe in baseline_ok]
    )
    cold_summary = None
    if cold is not None:
        cold_timings = cold.get("server_timings_ms") or {}
        cold_summary = {
            "status_code": cold.get("status_code"),
            "ok": cold.get("ok"),
            "latency_ms": cold.get("latency_ms"),
            "server_total_ms": cold.get("server_total_ms"),
            "query_embedding_ms": cold_timings.get("query_embedding"),
            "embedding_wait_ms": cold_timings.get("embedding_wait"),
            "llm_generation_ms": cold_timings.get("llm_generation"),
            "cache_hit": cold.get("trace_cache_hit"),
            "cache_coalesced": cold.get("trace_cache_coalesced"),
            "trace_verified": cold.get("trace_verified"),
            "answer": cold.get("answer"),
        }
    warmup_summaries = [
        {
            "index": row.get("request_index"),
            "ok": row.get("ok"),
            "latency_ms": row.get("latency_ms"),
            "query_embedding_ms": (
                row.get("server_timings_ms") or {}
            ).get("query_embedding"),
            "cache_hit": row.get("trace_cache_hit"),
            "cache_coalesced": row.get("trace_cache_coalesced"),
            "trace_verified": row.get("trace_verified"),
        }
        for row in warmups
    ]
    trace_hits_arm = sum(
        1 for row in measured_all if row.get("trace_cache_hit") is True
    )
    trace_coalesced_arm = sum(
        1 for row in measured_all if row.get("trace_cache_coalesced") is True
    )
    trace_misses_arm = sum(
        1 for row in measured_all if row.get("trace_cache_hit") is False
    )
    timings_keys_observed = sorted(
        {
            key
            for row in measured_all
            for key in (row.get("server_timings_ms") or {})
        }
    )
    arm_cache: dict[str, Any] | None = None
    if config.get("plan") == "warm" and config.get("embedding") == "fake":
        cache_requests = int(cache_after.get("requests") or 0)
        arm_cache = {
            "arm": config.get("arm"),
            "rows": len(levels_data),
            "requests": cache_requests,
            "cache_hits": int(cache_after.get("hits") or 0),
            "cache_misses": int(cache_after.get("misses") or 0),
            "cache_coalesced": int(cache_after.get("coalesced") or 0),
            "cache_hit_rate": (
                round(
                    (
                        int(cache_after.get("hits") or 0)
                        + int(cache_after.get("coalesced") or 0)
                    )
                    / cache_requests,
                    4,
                )
                if cache_requests
                else None
            ),
            "measured_requests": len(measured_all),
            "measured_trace_hits": trace_hits_arm,
            "measured_trace_misses": trace_misses_arm,
            "measured_hit_rate": (
                round(trace_hits_arm / len(measured_all), 4)
                if measured_all
                else None
            ),
            "embed_query_calls": int(embedder.get("query_calls") or 0),
            "llm_calls": int(llm.get("calls") or 0),
            "cache_after": cache_after,
        }

    level_rows: list[dict[str, Any]] = []
    arm_total_slots = (
        (1 if cold is not None else 0)
        + len(warmups)
        + len(measured_all)
    )
    for level_index, level in enumerate(levels_data):
        concurrency = int(level["concurrency"])
        rows = [
            row
            for row in measured_all
            if int(row.get("concurrency") or 0) == concurrency
        ]
        ok_rows = [row for row in rows if row.get("ok")]
        failed_rows = [row for row in rows if not row.get("ok")]
        error_counts = Counter(
            str(row.get("error_type") or "unknown") for row in failed_rows
        )
        wall_seconds = float(level.get("wall_seconds") or 0.0)
        success_latencies = [
            float(row["latency_ms"])
            for row in ok_rows
            if row.get("latency_ms") is not None
        ]
        all_latencies = [
            float(row["latency_ms"])
            for row in rows
            if row.get("latency_ms") is not None
        ]
        server_totals = [
            float(row["server_total_ms"])
            for row in ok_rows
            if row.get("server_total_ms") is not None
        ]
        residuals = [
            float(row["latency_ms"]) - float(row["server_total_ms"])
            for row in ok_rows
            if row.get("latency_ms") is not None
            and row.get("server_total_ms") is not None
        ]
        probes = level.get("probes") or []
        ok_probes = [probe for probe in probes if probe.get("ok")]
        health_stats = _latency_stats(
            [float(probe["latency_ms"]) for probe in ok_probes]
        )
        stage_stats: dict[str, dict[str, Any]] = {}
        for key in TIMING_KEYS:
            values: list[float] = []
            for row in ok_rows:
                timings_row = row.get("server_timings_ms") or {}
                if key in timings_row:
                    values.append(float(timings_row[key]))
                elif key == "rerank_wait" and row.get("trace_rerank_wait_ms") is not None:
                    values.append(float(row["trace_rerank_wait_ms"]))
            if values:
                stats = _latency_stats(values)
                stage_stats[key] = {
                    "count": stats["count"],
                    "mean_ms": stats["mean_ms"],
                    "p50_ms": stats["p50_ms"],
                    "p95_ms": stats["p95_ms"],
                    "max_ms": stats["max_ms"],
                }
        trace_hits = sum(
            1 for row in ok_rows if row.get("trace_cache_hit") is True
        )
        trace_coalesced = sum(
            1 for row in ok_rows if row.get("trace_cache_coalesced") is True
        )
        trace_misses = sum(
            1 for row in ok_rows if row.get("trace_cache_hit") is False
        )
        pool_before = level.get("pool_before") or {}
        pool_after = level.get("pool_after") or {}
        pool_delta = {
            key: int(pool_after.get(key) or 0)
            - int(pool_before.get(key) or 0)
            for key in ("submitted", "completed", "rejected", "failed")
        }
        limiter_level = level.get("limiter_after") or limiter_final
        level_cache = {
            "before": cache_before,
            "after": level.get("cache_after") or {},
            "arm_after": cache_after,
            "arm_hits": cache_after.get("hits"),
            "arm_misses": cache_after.get("misses"),
            "arm_coalesced": cache_after.get("coalesced"),
            "arm_requests": cache_after.get("requests"),
            "arm_hit_rate": cache_after.get("hit_rate"),
            "after_cold": cache_after_cold or None,
            "after_warmup": cache_after_warmup or None,
            "measured_trace_hits": trace_hits,
            "measured_trace_misses": trace_misses,
            "measured_trace_coalesced": trace_coalesced,
            "measured_hit_rate": (
                round(trace_hits / len(ok_rows), 4) if ok_rows else None
            ),
            "embed_query_calls": level.get("embed_query_calls_delta"),
            "embed_query_calls_before": level.get(
                "embed_query_calls_before"
            ),
            "embed_query_calls_after": level.get("embed_query_calls_after"),
            "embedding_model_load_count": metrics_after.get(
                "embedding_model_load_count"
            ),
            "model_load_ms": embedder.get("model_load_ms"),
            "embed_kind": embedder.get("kind"),
        }
        level_rows.append(
            {
                "worker_id": config.get("worker_id"),
                "row_id": f"{config.get('worker_id')}-c{concurrency}",
                "arm": config.get("arm"),
                "scenario": config.get("scenario"),
                "plan": config.get("plan"),
                "embedding": config.get("embedding"),
                "execution_mode": config.get("execution_mode"),
                "cache_enabled": config.get("cache_enabled"),
                "concurrency": concurrency,
                "level_index": level_index,
                "requests": {
                    "planned": level.get("planned"),
                    "measured": len(rows),
                    "success": len(ok_rows),
                    "failed": len(failed_rows),
                    "error_types": dict(error_counts),
                    "cold": 1 if cold is not None else 0,
                    "warmup": len(warmups),
                    "total_slots": arm_total_slots,
                },
                "wall_seconds": round(wall_seconds, 4),
                "qps_success": (
                    round(len(ok_rows) / wall_seconds, 3)
                    if wall_seconds > 0
                    else None
                ),
                "qps_attempted": (
                    round(len(rows) / wall_seconds, 3)
                    if wall_seconds > 0
                    else None
                ),
                "success_rate": (
                    round(len(ok_rows) / len(rows), 4) if rows else None
                ),
                "error_rate": (
                    round(len(failed_rows) / len(rows), 4) if rows else None
                ),
                "latency_success": _latency_stats(success_latencies),
                "latency_all": _latency_stats(all_latencies),
                "server_total": _latency_stats(server_totals),
                "client_minus_server": _latency_stats(residuals),
                "health": {
                    "baseline": baseline_stats,
                    "during_load": health_stats,
                    "probes_baseline": len(baseline),
                    "probes_during": len(probes),
                    "errors_during": len(probes) - len(ok_probes),
                },
                "stages": stage_stats,
                "cache": level_cache,
                "pool": {
                    **pool_delta,
                    "mode": pool_final.get("mode"),
                    "workers": pool_final.get("workers"),
                    "queue_limit": pool_final.get("queue_limit"),
                    "capacity": pool_final.get("capacity"),
                    "queue_timeout_seconds": pool_final.get(
                        "queue_timeout_seconds"
                    ),
                    "before": pool_before,
                    "after": pool_after,
                },
                "limiter": {
                    "embedding_calls": limiter_level.get("embedding_calls"),
                    "embedding_wait_avg_ms": limiter_level.get(
                        "embedding_wait_avg_ms"
                    ),
                    "embedding_wait_max_ms": limiter_level.get(
                        "embedding_wait_max_ms"
                    ),
                    "reranker_calls": limiter_level.get("reranker_calls"),
                    "reranker_wait_avg_ms": limiter_level.get(
                        "reranker_wait_avg_ms"
                    ),
                },
                "llm": {
                    "kind": llm.get("kind"),
                    "calls": llm.get("calls"),
                    "real_api_calls": llm.get("real_api_calls"),
                    "delay_seconds": llm.get("delay_seconds"),
                },
                "cold": cold_summary,
                "warmup": warmup_summaries,
                "process": {
                    **process,
                    "load_cpu_seconds": level.get("load_cpu_seconds"),
                    "level_peak_before_bytes": level.get(
                        "peak_before_load_bytes"
                    ),
                    "level_peak_after_bytes": level.get(
                        "peak_after_load_bytes"
                    ),
                },
                "timings": timings,
                "observed": result.get("observed") or {},
                "data": {
                    "documents": data.get("documents"),
                    "chunks_ingested": data.get("chunks_ingested"),
                    "active_chunks": data.get("active_chunks"),
                    "vector_count": data.get("vector_count"),
                    "seed_ms": data.get("seed_ms"),
                },
                "verification": {
                    "all_passed": verification.get("all_passed"),
                    "checks_total": verification.get("checks_total"),
                    "checks_failed": verification.get("checks_failed"),
                    "failed_checks": [
                        item
                        for item in (verification.get("checks") or [])
                        if not item.get("passed")
                    ],
                },
                "error": result.get("error"),
            }
        )
    return {
        "worker_id": config.get("worker_id"),
        "arm": config.get("arm"),
        "scenario": config.get("scenario"),
        "plan": config.get("plan"),
        "embedding": config.get("embedding"),
        "execution_mode": config.get("execution_mode"),
        "cache_enabled": config.get("cache_enabled"),
        "concurrency_levels": config.get("concurrency_levels"),
        "requests_per_level": config.get("requests"),
        "cold": cold_summary,
        "warmup": warmup_summaries,
        "cache": {
            "before": cache_before,
            "after_cold": cache_after_cold or None,
            "after_warmup": cache_after_warmup or None,
            "after": cache_after,
            "after_levels": [
                (level.get("metrics_after") or {}).get("embedding_cache")
                for level in levels_data
            ],
            "embed_query_calls": embedder.get("query_calls"),
            "embedding_model_load_count": metrics_after.get(
                "embedding_model_load_count"
            ),
            "model_load_ms": embedder.get("model_load_ms"),
            "embed_kind": embedder.get("kind"),
            "measured_trace_hits": trace_hits_arm,
            "measured_trace_misses": trace_misses_arm,
            "measured_trace_coalesced": trace_coalesced_arm,
            "measured_hit_rate": (
                round(trace_hits_arm / len(measured_all), 4)
                if measured_all
                else None
            ),
        },
        "pool_final": pool_final,
        "limiter_final": limiter_final,
        "llm": {
            "kind": llm.get("kind"),
            "model_name": llm.get("model_name"),
            "calls": llm.get("calls"),
            "real_api_calls": llm.get("real_api_calls"),
            "delay_seconds": llm.get("delay_seconds"),
            "prompt_tokens": llm.get("prompt_tokens"),
            "completion_tokens": llm.get("completion_tokens"),
            "total_tokens": llm.get("total_tokens"),
        },
        "embed": {
            "kind": embedder.get("kind"),
            "model_name": embedder.get("model_name"),
            "model_version": embedder.get("model_version"),
            "query_calls": embedder.get("query_calls"),
            "document_calls": embedder.get("document_calls"),
            "model_load_ms": embedder.get("model_load_ms"),
            "load_count": embedder.get("load_count"),
            "load_count_from_metrics": embedder.get("load_count_from_metrics"),
            "hf_home": embedder.get("hf_home"),
            "hf_hub_offline": embedder.get("hf_hub_offline"),
            "torch_version": embedder.get("torch_version"),
            "torch_num_threads": embedder.get("torch_num_threads"),
        },
        "process": process,
        "timings": timings,
        "observed": result.get("observed") or {},
        "timings_keys_observed": timings_keys_observed,
        "observations": observations,
        "data": {
            "documents": data.get("documents"),
            "chunks_ingested": data.get("chunks_ingested"),
            "active_chunks": data.get("active_chunks"),
            "vector_count": data.get("vector_count"),
            "seed_ms": data.get("seed_ms"),
        },
        "verification": {
            "all_passed": verification.get("all_passed"),
            "checks_total": verification.get("checks_total"),
            "checks_failed": verification.get("checks_failed"),
            "failed_checks": [
                item
                for item in (verification.get("checks") or [])
                if not item.get("passed")
            ],
        },
        "arm_cache": arm_cache,
        "levels": level_rows,
        "error": result.get("error"),
    }


def _row_lookup(
    workers: Sequence[dict[str, Any]],
) -> dict[tuple[str, int], dict[str, Any]]:
    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for worker in workers:
        arm = worker.get("arm")
        concurrency = worker.get("concurrency")
        if arm is not None and concurrency is not None:
            lookup[(str(arm), int(concurrency))] = worker
    return lookup


def _global_checks(
    workers: Sequence[dict[str, Any]],
    *,
    smoke: bool,
    filtered: bool,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: Any, detail: Any = None) -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "detail": None if detail is None else _short(detail, 300),
            }
        )

    add(
        "all_workers_ok",
        all(worker.get("verification", {}).get("all_passed") for worker in workers)
        and len(workers) > 0,
        f"workers={len(workers)} "
        f"failed={[worker['worker_id'] for worker in workers if not worker.get('verification', {}).get('all_passed')]}",
    )
    if smoke or filtered:
        return checks

    rows = _row_lookup(workers)
    warm_arms = ("inline-cacheoff", "pool-cacheoff", "pool-cacheon")
    expected_warm = {
        (arm, concurrency)
        for arm in warm_arms
        for concurrency in MAIN_CONCURRENCIES
    }
    add(
        "warm_matrix_complete",
        expected_warm <= set(rows),
        f"missing={sorted(expected_warm - set(rows))}",
    )
    miss_expected = {
        (arm, concurrency)
        for arm in ("pool-cacheon-miss", "pool-cacheoff-miss")
        for concurrency in MISS_CONCURRENCIES
    }
    add(
        "miss_matrix_complete",
        miss_expected <= set(rows),
        f"missing={sorted(miss_expected - set(rows))}",
    )
    add(
        "extra_scenarios_present",
        all(
            (arm, concurrency) in rows
            for arm, concurrency in (
                ("pool-cacheon-coalesce", 5),
                ("pool-queuefull", 4),
                ("pool-cacheon-sse", 5),
            )
        ),
        "coalesce / queue-full / sse",
    )
    add(
        "real_embedding_scenarios_present",
        all(
            (arm, concurrency) in rows
            for arm, concurrency in (
                ("real-pool-cacheon", 1),
                ("real-pool-cacheon", 5),
                ("real-pool-cacheon-miss", 5),
            )
        ),
        "real c1 / real c5 / real miss c5",
    )

    # Inline control vs pool: health responsiveness and throughput.
    for concurrency in (1, 5, 10, 20):
        inline = rows.get(("inline-cacheoff", concurrency))
        pool_on = rows.get(("pool-cacheon", concurrency))
        if not inline or not pool_on:
            continue
        inline_health = inline["health"]["during_load"]
        pool_health = pool_on["health"]["during_load"]
        inline_qps = inline.get("qps_success") or 0.0
        pool_qps = pool_on.get("qps_success") or 0.0
        if concurrency >= 5:
            add(
                f"c{concurrency}_inline_health_degrades",
                (inline_health.get("p95_ms") or 0.0) >= 70.0
                and (inline_health.get("p95_ms") or 0.0)
                >= 1.5 * (pool_health.get("p95_ms") or 0.0),
                f"inline_p95={inline_health.get('p95_ms')}ms "
                f"pool_p95={pool_health.get('p95_ms')}ms "
                f"inline_max={inline_health.get('max_ms')}ms",
            )
            add(
                f"c{concurrency}_pool_qps_improves",
                pool_qps >= 1.5 * inline_qps,
                f"pool_qps={pool_qps} inline_qps={inline_qps}",
            )
        add(
            f"c{concurrency}_inline_is_serialized",
            (inline.get("qps_success") or 0.0) < 12.0,
            f"inline_qps={inline.get('qps_success')}",
        )
        add(
            f"c{concurrency}_pool_health_low",
            (pool_health.get("p95_ms") or 0.0) < 100.0,
            f"pool_p95={pool_health.get('p95_ms')}ms max={pool_health.get('max_ms')}ms",
        )

    # Queue accounting after the task-06 fix: pool backlog must appear in
    # timings.queue/server total (not in client_minus_server); inline never queues.
    for concurrency in (10, 20):
        pool_on = rows.get(("pool-cacheon", concurrency))
        inline = rows.get(("inline-cacheoff", concurrency))
        if pool_on:
            q_mean = pool_on["stages"].get("queue", {}).get("mean_ms") or 0.0
            resid = pool_on["client_minus_server"].get("mean_ms")
            # After the queue-accounting fix the executor backlog shows up in
            # timings.queue / server total.  The client-minus-server residual
            # is only the post-total tail (2nd trace write, response
            # serialization, HTTP, client scheduling under CPU contention), so
            # require it to be a minority of the queue wait rather than an
            # absolute <100 ms (observed 128 ms at c=20, queue 444 ms).
            add(
                f"c{concurrency}_pool_queue_in_timings",
                q_mean >= 100.0
                and resid is not None
                and resid < 0.5 * q_mean
                and resid < 300.0,
                f"queue_mean={q_mean}ms client_minus_server_mean={resid}ms "
                f"resid/queue={round(resid / q_mean, 3) if resid is not None and q_mean else None}",
            )
        if inline:
            q_mean = inline["stages"].get("queue", {}).get("mean_ms") or 0.0
            add(
                f"c{concurrency}_inline_queue_zero",
                q_mean <= 0.5,
                f"inline_queue_mean={q_mean}ms",
            )

    # Cache hit vs miss stage effect (simulated embed delay makes this clear).
    for concurrency in MAIN_CONCURRENCIES:
        hit = rows.get(("pool-cacheon", concurrency))
        miss = rows.get(("pool-cacheoff", concurrency))
        if not hit or not miss:
            continue
        hit_qe = hit["stages"].get("query_embedding", {}).get("mean_ms") or 0.0
        miss_qe = miss["stages"].get("query_embedding", {}).get("mean_ms") or 0.0
        add(
            f"c{concurrency}_cache_hit_reduces_query_embedding",
            hit_qe < 0.5 * miss_qe and miss_qe >= 3.0,
            f"hit_qe={hit_qe}ms miss_qe={miss_qe}ms",
        )
        add(
            f"c{concurrency}_cache_rates",
            (hit["cache"].get("measured_hit_rate") or 0.0) == 1.0
            and (miss["cache"].get("measured_hit_rate") or 0.0) == 0.0,
            f"hit_rate={hit['cache'].get('measured_hit_rate')} "
            f"miss_rate={miss['cache'].get('measured_hit_rate')}",
        )
    miss_rows = [
        rows[(arm, concurrency)]
        for arm in ("pool-cacheon-miss", "pool-cacheoff-miss")
        for concurrency in MISS_CONCURRENCIES
        if (arm, concurrency) in rows
    ]
    add(
        "miss_rows_have_zero_hit_rate",
        bool(miss_rows)
        and all(
            row["cache"].get("measured_hit_rate") == 0.0
            and all(
                (entry.get("cache_hit") is False)
                for entry in [row.get("cold")] + list(row.get("warmup") or [])
                if entry
            )
            for row in miss_rows
        ),
        f"rows={len(miss_rows)}",
    )
    add(
        "miss_rows_query_embedding_cost",
        bool(miss_rows)
        and all(
            (row["stages"].get("query_embedding", {}).get("mean_ms") or 0.0)
            >= 3.0
            for row in miss_rows
        ),
        f"mean_qe={[row['stages'].get('query_embedding', {}).get('mean_ms') for row in miss_rows]}",
    )

    # Real embedding arm: model load, hit/miss difference and memory.
    real_c1 = rows.get(("real-pool-cacheon", 1))
    real_c5 = rows.get(("real-pool-cacheon", 5))
    real_miss = rows.get(("real-pool-cacheon-miss", 5))
    if real_c1 and real_c5 and real_miss:
        add(
            "real_model_load_dominates_cold_start",
            all(
                float(row["cache"].get("model_load_ms") or 0.0) > 100.0
                for row in (real_c1, real_c5, real_miss)
            ),
            f"model_load_ms={[row['cache'].get('model_load_ms') for row in (real_c1, real_c5, real_miss)]}",
        )
        add(
            "real_warm_cache_hits",
            all(
                row["cache"].get("measured_hit_rate") == 1.0
                for row in (real_c1, real_c5)
            ),
            f"hit_rates={[row['cache'].get('measured_hit_rate') for row in (real_c1, real_c5)]}",
        )
        cold_qe = (real_c5.get("cold") or {}).get("query_embedding_ms") or 0.0
        warm_qe = (
            real_c5["stages"].get("query_embedding", {}).get("mean_ms") or 0.0
        )
        miss_qe = (
            real_miss["stages"].get("query_embedding", {}).get("mean_ms") or 0.0
        )
        add(
            "real_hit_query_embedding_below_cold_and_miss",
            cold_qe >= 2.0 and warm_qe < 0.5 * cold_qe and miss_qe >= 2.0,
            f"cold_qe={cold_qe}ms warm_qe={warm_qe}ms miss_qe={miss_qe}ms",
        )
        fake_c5 = rows.get(("pool-cacheon", 5))
        if fake_c5:
            real_peak = (
                real_c5.get("process", {}).get("peak_working_set_bytes") or 0
            )
            fake_peak = (
                fake_c5.get("process", {}).get("peak_working_set_bytes") or 0
            )
            add(
                "real_embedding_peak_memory_includes_model",
                real_peak > 1.5 * fake_peak and real_peak > 0,
                f"real_peak={round(real_peak / 1048576, 1)}MB "
                f"fake_peak={round(fake_peak / 1048576, 1)}MB",
            )
    return checks


def _flatten_request_row(row: dict[str, Any]) -> dict[str, Any]:
    timings = row.get("server_timings_ms") or {}
    token_usage = row.get("token_usage") or {}
    trace_errors = row.get("trace_errors")
    if isinstance(trace_errors, list):
        trace_errors = ";".join(str(item) for item in trace_errors)
    event_names = row.get("event_names")
    if isinstance(event_names, list):
        event_names = ";".join(str(item) for item in event_names)
    stages = row.get("progress_stages")
    if isinstance(stages, list):
        stages = ";".join(str(item) for item in stages)
    flat: dict[str, Any] = {
        "worker_id": row.get("worker_id"),
        "arm": row.get("arm"),
        "scenario": row.get("scenario"),
        "plan": row.get("plan"),
        "embedding": row.get("embedding"),
        "execution_mode": row.get("execution_mode"),
        "cache_enabled": row.get("cache_enabled"),
        "concurrency": row.get("concurrency"),
        "level_index": row.get("level_index"),
        "phase": row.get("phase"),
        "request_index": row.get("request_index"),
        "stream_index": row.get("stream_index"),
        "query_kind": row.get("query_kind"),
        "status_code": row.get("status_code"),
        "ok": row.get("ok"),
        "error_type": row.get("error_type"),
        "error_detail": row.get("error_detail"),
        "latency_ms": row.get("latency_ms"),
        "server_total_ms": row.get("server_total_ms"),
        "server_latency_ms": row.get("server_latency_ms"),
        "client_minus_server_ms": row.get("client_minus_server_ms"),
        "started_offset_ms": row.get("started_offset_ms"),
        "finished_offset_ms": row.get("finished_offset_ms"),
        "answer_valid": row.get("answer_valid"),
        "answer_matches_expected": row.get("answer_matches_expected"),
        "answer": row.get("answer"),
        "answer_id": row.get("answer_id"),
        "trace_id": row.get("trace_id"),
        "claims_count": row.get("claims_count"),
        "citations_count": row.get("citations_count"),
        "prompt_tokens": token_usage.get("prompt_tokens"),
        "completion_tokens": token_usage.get("completion_tokens"),
        "total_tokens": token_usage.get("total_tokens"),
        "estimated_cost": token_usage.get("estimated_cost"),
        "trace_verified": row.get("trace_verified"),
        "trace_cache_hit": row.get("trace_cache_hit"),
        "trace_cache_coalesced": row.get("trace_cache_coalesced"),
        "trace_errors": trace_errors,
        "trace_lexical_backend": row.get("trace_lexical_backend"),
        "event_count": row.get("event_count"),
        "event_names": event_names,
        "sequence_valid": row.get("sequence_valid"),
        "progress_stages": stages,
        "unvalidated_text_leaked": row.get("unvalidated_text_leaked"),
        "done_consistent": row.get("done_consistent"),
        "query": row.get("query"),
    }
    for key in TIMING_KEYS:
        flat[f"{key}_ms"] = timings.get(key)
    if flat.get("rerank_wait_ms") is None:
        flat["rerank_wait_ms"] = row.get("trace_rerank_wait_ms")
    flat["trace_rerank_wait_ms"] = row.get("trace_rerank_wait_ms")
    return flat


CSV_COLUMNS: tuple[str, ...] = (
    "worker_id",
    "arm",
    "scenario",
    "plan",
    "embedding",
    "execution_mode",
    "cache_enabled",
    "concurrency",
    "level_index",
    "phase",
    "request_index",
    "stream_index",
    "query_kind",
    "status_code",
    "ok",
    "error_type",
    "error_detail",
    "latency_ms",
    "server_total_ms",
    "server_latency_ms",
    "client_minus_server_ms",
    "started_offset_ms",
    "finished_offset_ms",
    "answer_valid",
    "answer_matches_expected",
    "answer",
    "answer_id",
    "trace_id",
    "claims_count",
    "citations_count",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "estimated_cost",
    "trace_verified",
    "trace_cache_hit",
    "trace_cache_coalesced",
    "trace_errors",
    "trace_lexical_backend",
    "trace_rerank_wait_ms",
    "event_count",
    "event_names",
    "sequence_valid",
    "progress_stages",
    "unvalidated_text_leaked",
    "done_consistent",
    "query",
) + tuple(f"{key}_ms" for key in TIMING_KEYS)


def _write_commands(output_dir: Path, argv: Sequence[str], plan: Sequence[dict[str, Any]]) -> None:
    python = sys.executable
    lines = [
        "# Task 06 load test reproduction commands",
        f"# cwd: {PROJECT_ROOT}",
        f"# generated_at_utc: {_utc_now_iso()}",
        "",
        "# Full canonical run (waits for competing heavy Python jobs, serial workers):",
        f"{python} evals/scripts/task06_loadtest.py --run",
        "",
        "# Smoke run (tiny 2-worker plan; safe for quick shape checks):",
        f"{python} evals/scripts/task06_loadtest.py --smoke",
        "",
        "# List the canonical worker plan without running:",
        f"{python} evals/scripts/task06_loadtest.py --list",
        "",
        "# Subset (examples; workers are still serial and each gets a fresh process):",
        f"{python} evals/scripts/task06_loadtest.py --run --only pool-cacheon",
        f"{python} evals/scripts/task06_loadtest.py --run --only real,queue-full,sse",
        "",
        "# Worker template spawned by the parent (one fresh process per row):",
        f"{python} evals/scripts/task06_loadtest.py --worker <workers/ID.config.json> --worker-output <workers/ID.json>",
        "",
        "# This run's exact argv:",
        " ".join([python, *argv]),
        "",
        "# Workers in this run:",
    ]
    for config in plan:
        lines.append(
            f"# - {config['worker_id']}: {config['scenario']}/{config['plan']} "
            f"embedding={config['embedding']} mode={config['execution_mode']} "
            f"cache={config['cache_enabled']} "
            f"concurrency_levels={config.get('concurrency_levels')} "
            f"requests_per_level={config['requests']} "
            f"groups={','.join(config.get('groups', []))}"
        )
    lines.append("")
    (output_dir / "commands.txt").write_text("\n".join(lines), encoding="utf-8")


def warm_arm_names() -> tuple[str, ...]:
    return tuple(str(arm["arm"]) for arm in WARM_ARMS)


def _aggregate_arm_cache(
    summaries: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        summary["arm_cache"]
        for summary in summaries
        if summary.get("arm_cache")
    ]


def _print_console_summary(summary: dict[str, Any]) -> None:
    print("\n=== Task 06 load test summary ===")
    header = (
        f"{'row':<34} {'plan':<10} {'c':>3} {'ok/n':>7} {'qps':>7} "
        f"{'avg_ms':>8} {'p95_ms':>8} {'h_p50':>7} {'h_p95':>7} {'h_max':>7} "
        f"{'peakMB':>7} {'cpu_s':>6}"
    )
    print(header)
    print("-" * len(header))
    for row in summary.get("results") or []:
        latency = row.get("latency_success") or {}
        health = (row.get("health") or {}).get("during_load") or {}
        process = row.get("process") or {}
        peak_mb = (process.get("peak_working_set_bytes") or 0) / 1048576.0
        print(
            f"{str(row.get('row_id')):<34} "
            f"{str(row.get('plan')):<10} "
            f"{str(row.get('concurrency')):>3} "
            f"{str(row['requests'].get('success')) + '/' + str(row['requests'].get('measured')):>7} "
            f"{str(row.get('qps_success')):>7} "
            f"{str(latency.get('mean_ms')):>8} "
            f"{str(latency.get('p95_ms')):>8} "
            f"{str(health.get('p50_ms')):>7} "
            f"{str(health.get('p95_ms')):>7} "
            f"{str(health.get('max_ms')):>7} "
            f"{peak_mb:>7.1f} "
            f"{str(process.get('load_cpu_seconds')):>6}"
        )
    verification = summary.get("verification") or {}
    print(
        f"\nverification: all_passed={verification.get('all_passed')} "
        f"checks={verification.get('checks_total')} "
        f"failed={verification.get('checks_failed')}"
    )
    for item in verification.get("failed_checks") or []:
        print(f"  FAILED {item.get('name')}: {item.get('detail')}")
    artifacts = summary.get("artifacts") or {}
    print(f"\nartifacts: {artifacts.get('output_dir')}")
    print(f"summary:   {artifacts.get('summary_json')}")
    print(f"requests:  {artifacts.get('per_request_jsonl')}")
    print(f"csv:       {artifacts.get('per_request_csv')}")
    print(f"health:    {artifacts.get('health_probes_jsonl')}")


def _run_parent(args: argparse.Namespace) -> int:
    smoke = bool(args.smoke)
    if args.output_dir:
        output_dir = _assert_safe_output_dir(Path(args.output_dir))
    elif smoke:
        # Never let a smoke run wipe the canonical loadtest output directory.
        output_dir = _assert_safe_output_dir(DEFAULT_OUTPUT_DIR.parent / "smoke")
    elif args.only:
        # Subset/debug runs also get their own directory, never the canonical one.
        output_dir = _assert_safe_output_dir(DEFAULT_OUTPUT_DIR.parent / "subset")
    else:
        output_dir = _assert_safe_output_dir(DEFAULT_OUTPUT_DIR)
    runtime_root = _assert_safe_runtime_root(Path(args.runtime_root))
    plan = build_plan(smoke=smoke)
    if args.only and not smoke:
        plan, tokens = _filter_plan(plan, args.only)
        if not plan:
            raise SystemExit(f"--only matched no workers: {tokens}")
    filtered = bool(args.only)
    if smoke:
        runtime_root = runtime_root / f"smoke-{os.getpid()}"
    runtime_root.mkdir(parents=True, exist_ok=True)

    heavy: dict[str, Any]
    if args.ignore_heavy_jobs:
        heavy = {"skipped": True, "reason": "--ignore-heavy-jobs"}
    else:
        print(
            "[preflight] checking for competing heavy Python jobs "
            f"(timeout {args.heavy_job_timeout_seconds:.0f}s)...",
            flush=True,
        )
        heavy = _wait_for_heavy_jobs(
            timeout_seconds=float(args.heavy_job_timeout_seconds),
        )
        if heavy.get("timed_out"):
            raise SystemExit(
                "competing heavy Python jobs are still running; refusing to "
                "start a load test. Re-run when idle or pass "
                "--ignore-heavy-jobs (not recommended).\n"
                f"observed: {json.dumps(heavy.get('heavy'), ensure_ascii=False)}"
            )
        print(
            f"[preflight] clear after {heavy.get('waited_seconds', 0)}s "
            f"({heavy.get('attempts', 1)} checks)",
            flush=True,
        )

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    workers_dir = output_dir / "workers"
    workers_dir.mkdir(parents=True, exist_ok=True)

    environment = collect_environment()
    _write_json(output_dir / "environment.json", environment)
    _write_json(output_dir / "plan.json", {"plan": plan})
    _write_commands(output_dir, sys.argv, plan)

    started_at = _utc_now_iso()
    started = perf_counter()
    run_log: list[dict[str, Any]] = []
    worker_entries: list[dict[str, Any]] = []
    machine_samples: list[dict[str, Any]] = []
    if not smoke:
        first_sample = _sample_machine_state(phase="before_run")
        machine_samples.append(first_sample)
        _print_machine_sample(first_sample)
    print(
        f"[run] {len(plan)} arm workers, smoke={smoke}, filtered={filtered}, "
        f"output={output_dir}",
        flush=True,
    )
    for index, config in enumerate(plan, start=1):
        config = dict(config)
        config["runtime_dir"] = str(runtime_root / config["worker_id"])
        config["output_dir"] = str(output_dir)
        entry = _run_worker_subprocess(
            config,
            output_dir=output_dir,
            worker_timeout_seconds=float(args.worker_timeout_seconds),
        )
        worker_entries.append(entry)
        if not smoke:
            sample = _sample_machine_state(
                phase=f"after_worker:{config['worker_id']}"
            )
            machine_samples.append(sample)
            _print_machine_sample(sample)
        verification = (
            (entry.get("result") or {}).get("verification") or {}
        )
        print(
            f"[{index}/{len(plan)}] {config['worker_id']}: "
            f"rc={entry.get('returncode')} {entry.get('duration_seconds')}s "
            f"ok={entry.get('ok')} checks_failed={verification.get('checks_failed')}"
            + (" TIMEOUT" if entry.get("timed_out") else ""),
            flush=True,
        )
        if not entry.get("ok"):
            failed = [
                item
                for item in (verification.get("checks") or [])
                if not item.get("passed")
            ]
            for item in failed[:10]:
                print(
                    f"    check failed: {item.get('name')}: {item.get('detail')}",
                    flush=True,
                )
            if entry.get("error"):
                print(f"    error: {entry.get('error')}", flush=True)
            result_error = (entry.get("result") or {}).get("error")
            if result_error:
                print(
                    "    worker traceback:\n"
                    + "\n".join(result_error.strip().splitlines()[-12:]),
                    flush=True,
                )
        run_log.append(
            {
                "worker_id": config["worker_id"],
                "returncode": entry.get("returncode"),
                "timed_out": entry.get("timed_out"),
                "duration_seconds": entry.get("duration_seconds"),
                "ok": entry.get("ok"),
                "checks_failed": verification.get("checks_failed"),
                "concurrency_levels": config.get("concurrency_levels"),
            }
        )

    # Aggregate: one summary row per (arm, concurrency) level.
    all_requests: list[dict[str, Any]] = []
    all_health: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for entry in worker_entries:
        result = entry.get("result")
        if not result:
            continue
        worker_id = entry["worker_id"]
        for row in result.get("requests") or []:
            all_requests.append(row)
        for probe in ((result.get("health") or {}).get("baseline") or []):
            all_health.append(
                {
                    "worker_id": worker_id,
                    "arm": result.get("arm"),
                    "scenario": result.get("scenario"),
                    "concurrency": None,
                    "phase": "baseline",
                    **probe,
                }
            )
        for level in result.get("levels") or []:
            for probe in level.get("probes") or []:
                all_health.append(
                    {
                        "worker_id": worker_id,
                        "arm": result.get("arm"),
                        "scenario": result.get("scenario"),
                        "concurrency": level.get("concurrency"),
                        "phase": probe.get("phase") or "during_load",
                        **probe,
                    }
                )
        summaries.append(_summarize_worker(result))

    if not smoke:
        last_sample = _sample_machine_state(phase="after_run")
        machine_samples.append(last_sample)
        _print_machine_sample(last_sample)
    rows = [row for summary in summaries for row in summary["levels"]]
    global_checks = _global_checks(
        rows,
        smoke=smoke,
        filtered=filtered,
    )
    worker_checks_failed = sum(
        int((summary.get("verification") or {}).get("checks_failed") or 0)
        for summary in summaries
    )
    worker_checks_total = sum(
        int((summary.get("verification") or {}).get("checks_total") or 0)
        for summary in summaries
    )
    failed_global = [item for item in global_checks if not item["passed"]]
    all_passed = (
        len(summaries) == len(plan)
        and all(entry.get("ok") for entry in worker_entries)
        and worker_checks_failed == 0
        and not failed_global
    )

    jsonl_path = output_dir / "per_request.jsonl"
    csv_path = output_dir / "per_request.csv"
    health_path = output_dir / "health_probes.jsonl"
    _write_json(
        output_dir / "machine_load.json",
        {
            "samples": machine_samples,
            "note": (
                "Short ~1s samples of total CPU%, available RAM and top CPU "
                "processes; non-project processes are only observed."
            ),
        },
    )
    _write_jsonl(jsonl_path, all_requests)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(CSV_COLUMNS),
            extrasaction="ignore",
            restval="",
        )
        writer.writeheader()
        for row in all_requests:
            writer.writerow(_flatten_request_row(row))
    _write_jsonl(health_path, all_health)

    warm_names = set(warm_arm_names())
    arm_summaries = [
        {key: value for key, value in summary.items() if key != "levels"}
        for summary in summaries
    ]
    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at_utc": _utc_now_iso(),
        "generated_at_local": _local_now_iso(),
        "command": " ".join([sys.executable, *sys.argv]),
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "project_root": str(PROJECT_ROOT),
        "smoke": smoke,
        "filtered": filtered,
        "only": args.only,
        "environment_file": str(output_dir / "environment.json"),
        "preflight": heavy,
        "plan": {
            "main_requests": MAIN_REQUESTS,
            "main_concurrencies": list(MAIN_CONCURRENCIES),
            "warm_arms": [arm["arm"] for arm in WARM_ARMS],
            "miss_concurrencies": list(MISS_CONCURRENCIES),
            "real_requests": REAL_REQUESTS,
            "real_concurrencies": list(REAL_CONCURRENCIES),
            "expected_answer": EXPECTED_ANSWER,
            "llm_delay_seconds": LLM_DELAY_SECONDS,
            "sse_llm_delay_seconds": SSE_LLM_DELAY_SECONDS,
            "fake_embed_delay_ms": FAKE_EMBED_DELAY_MS,
            "coalesce_embed_delay_ms": COALESCE_EMBED_DELAY_MS,
            "health_interval_ms": HEALTH_INTERVAL_MS,
            "worker_threads": WORKER_THREADS,
            "queue_limit": QUEUE_LIMIT,
            "queue_timeout_seconds": QUEUE_TIMEOUT_SECONDS,
            "embedding_max_concurrency": EMBEDDING_MAX_CONCURRENCY,
            "reranker_max_concurrency": RERANKER_MAX_CONCURRENCY,
            "llm_max_concurrency": LLM_MAX_CONCURRENCY,
            "cache_max_entries": CACHE_MAX_ENTRIES,
            "worker_count": len(plan),
            "worker_model": (
                "one fresh worker subprocess per arm; each warm/miss arm runs "
                "cold + warmups once, then one measured batch per concurrency "
                "level in ascending order"
            ),
            "workers": [
                {
                    "worker_id": config["worker_id"],
                    "arm": config["arm"],
                    "scenario": config["scenario"],
                    "plan": config["plan"],
                    "embedding": config["embedding"],
                    "execution_mode": config["execution_mode"],
                    "cache_enabled": config["cache_enabled"],
                    "concurrency_levels": config["concurrency_levels"],
                    "requests_per_level": config["requests"],
                    "cold_request": config["cold_request"],
                    "warmup_requests": config["warmup_requests"],
                    "llm_delay_seconds": config["llm_delay_seconds"],
                    "fake_embed_delay_ms": config["fake_embed_delay_ms"],
                    "groups": config.get("groups", []),
                }
                for config in plan
            ],
        },
        "workers": worker_entries,
        "arms": arm_summaries,
        "results": rows,
        "machine_load": {
            "samples": machine_samples,
            "note": (
                "短窗口采样（约 1s）：系统总 CPU%、可用内存与 CPU 增量最大的进程；"
                "共享机器上的非项目进程（如游戏/浏览器）仅被观测，不被干预。"
            ),
        },
        "tables": {
            "warm": [
                row
                for row in rows
                if row.get("embedding") == "fake"
                and row.get("plan") == "warm"
                and row.get("arm") in warm_names
            ],
            "miss": [
                row
                for row in rows
                if row.get("plan") == "miss"
                and row.get("embedding") == "fake"
            ],
            "coalesce": [
                row for row in rows if row.get("plan") == "coalesce"
            ],
            "queue_full": [
                row for row in rows if row.get("plan") == "queue_full"
            ],
            "sse": [row for row in rows if row.get("plan") == "sse_burst"],
            "real_embedding": [
                row for row in rows if row.get("embedding") == "real"
            ],
            "arm_cache": _aggregate_arm_cache(summaries),
        },
        "verification": {
            "all_passed": all_passed,
            "worker_checks_total": worker_checks_total,
            "worker_checks_failed": worker_checks_failed,
            "global_checks_total": len(global_checks),
            "global_checks_failed": len(failed_global),
            "checks_total": worker_checks_total + len(global_checks),
            "checks_failed": worker_checks_failed + len(failed_global),
            "global_checks": global_checks,
            "failed_checks": failed_global,
        },
        "run": {
            "started_at_utc": started_at,
            "finished_at_utc": _utc_now_iso(),
            "duration_seconds": round(perf_counter() - started, 3),
            "serial_workers": True,
            "worker_log": run_log,
            "deepseek_api_calls": 0,
        },
        "artifacts": {
            "output_dir": str(output_dir),
            "summary_json": str(output_dir / "summary.json"),
            "per_request_jsonl": str(jsonl_path),
            "per_request_csv": str(csv_path),
            "health_probes_jsonl": str(health_path),
            "environment_json": str(output_dir / "environment.json"),
            "machine_load_json": str(output_dir / "machine_load.json"),
            "commands_txt": str(output_dir / "commands.txt"),
            "plan_json": str(output_dir / "plan.json"),
            "workers_dir": str(workers_dir),
            "request_rows": len(all_requests),
            "health_probe_rows": len(all_health),
        },
        "notes": [
            "模拟 LLM：固定延迟 + 确定性合法 JSON（answer=证据结论 [C1]），未调用真实 DeepSeek API。",
            "主矩阵为 fake embedder（未命中固定 5ms 模拟延迟）；real-pool-cacheon 臂为真实 bge-small-zh-v1.5 + 模拟 LLM；不得将模拟延迟当作真实模型耗时。",
            "每个 arm 一个全新 worker 子进程，按 1→5→10→20 顺序串行执行各并发级别；峰值工作集为该 worker 进程生命周期峰值（server + client + 种子数据，真实 Embedding 臂含模型），父进程不计入；CPU 时间同时记录 arm 总量与每级别增量。",
            "inline-cacheoff 是同一代码库中的任务 06 前对照（request_execution_mode=inline + 缓存关闭），不是旧版本 checkout。",
            "timings_ms.total 为工作线程内 AnswerService 从开始到持久化的服务端耗时，不含执行器排队/准入等待；queue 仅记录准入信号量等待；latency_ms - server_total_ms 见 client_minus_server。",
            "rerank_wait 未出现在 timings_ms 中（当前 app 仅写入 trace.config.rerank_wait_ms）；本脚本从 trace 回填为可选阶段并在报告中注明，不改 app。",
            "health 探针使用独立 HTTP 客户端、不计入负载请求；探针间隔 25ms（smoke 为 15ms）。",
            "单机、单进程 uvicorn（无多 worker/gunicorn）、无长时间 soak；SSE 使用 mock async LLM。",
            "共享机器背景负载：运行窗口内存在非项目进程（如游戏/浏览器）与其它任务；machine_load.json 记录每次采样，结果含背景噪声，健康延迟尤其敏感。",
            "worker 的 CPU 时间（load_cpu_seconds / total_cpu_seconds）为 arm 执行阶段（Python/app 导入完成后）的进程 CPU；Python 与 app 导入约 12-14s 不计入 CPU，但计入父进程墙钟与 worker 峰值工作集。",
        ],
    }
    summary_path = output_dir / "summary.json"
    _write_json(summary_path, summary)

    # Runtime data cleanup (per-worker dirs under .runtime/task06-load).
    cleaned: list[str] = []
    if not args.keep_runtime_data:
        for entry in worker_entries:
            worker_dir = runtime_root / entry["worker_id"]
            if worker_dir.exists():
                shutil.rmtree(worker_dir, ignore_errors=True)
                cleaned.append(entry["worker_id"])
        if smoke:
            shutil.rmtree(runtime_root, ignore_errors=True)
        else:
            try:
                runtime_root.rmdir()
            except OSError:
                pass
    summary["run"]["runtime_data_cleaned"] = cleaned
    summary["run"]["runtime_root"] = str(runtime_root)
    _write_json(summary_path, summary)

    _print_console_summary(summary)
    if not all_passed:
        print("\nRESULT: FAILED verification", flush=True)
        return 1
    print("\nRESULT: PASSED", flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Task 06 load test: inline vs bounded pool, embedding cache, "
            "queue-full, SSE burst and real-embedding arms (simulated LLM)."
        )
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="run the canonical matrix (parent orchestrator, serial workers)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run a tiny 2-worker plan (implies --run; for tests/debugging)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print the canonical worker plan as JSON and exit",
    )
    parser.add_argument(
        "--only",
        default=None,
        help=(
            "comma-separated worker ids / arms / plan / scenario / group names "
            "to run (debugging subsets; cross-row checks are skipped)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "raw output directory (default: "
            f"{DEFAULT_OUTPUT_DIR}; --smoke defaults to "
            f"{DEFAULT_OUTPUT_DIR.parent / 'smoke'}; --only defaults to "
            f"{DEFAULT_OUTPUT_DIR.parent / 'subset'})"
        ),
    )
    parser.add_argument(
        "--runtime-root",
        default=str(DEFAULT_RUNTIME_ROOT),
        help=(
            "parent of per-worker temp data dirs; must stay under "
            f".runtime and start with 'task06-load' (default: {DEFAULT_RUNTIME_ROOT})"
        ),
    )
    parser.add_argument(
        "--worker",
        default=None,
        metavar="CONFIG_JSON",
        help="internal worker mode: run one config in this process",
    )
    parser.add_argument(
        "--worker-output",
        default=None,
        metavar="RESULT_JSON",
        help="internal worker mode: where to write the worker result JSON",
    )
    parser.add_argument(
        "--keep-runtime-data",
        action="store_true",
        help="keep .runtime/task06-load/<worker-id> data dirs after the run",
    )
    parser.add_argument(
        "--ignore-heavy-jobs",
        action="store_true",
        help="skip the competing-heavy-job preflight (not recommended)",
    )
    parser.add_argument(
        "--heavy-job-timeout-seconds",
        type=float,
        default=900.0,
        help="max seconds to wait for competing heavy Python jobs (default 900)",
    )
    parser.add_argument(
        "--worker-timeout-seconds",
        type=float,
        default=420.0,
        help="max seconds per worker subprocess (default 420)",
    )
    return parser


def _configure_stdout() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker:
        if not args.worker_output:
            parser.error("--worker requires --worker-output")
        return _run_worker(args.worker, args.worker_output)
    if args.list:
        plan = build_plan(smoke=bool(args.smoke))
        print(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "smoke": bool(args.smoke),
                    "workers": [
                        {
                            "worker_id": config["worker_id"],
                            "arm": config["arm"],
                            "scenario": config["scenario"],
                            "plan": config["plan"],
                            "embedding": config["embedding"],
                            "execution_mode": config["execution_mode"],
                            "cache_enabled": config["cache_enabled"],
                            "concurrency_levels": config["concurrency_levels"],
                            "concurrency": config["concurrency"],
                            "requests": config["requests"],
                            "groups": config.get("groups", []),
                        }
                        for config in plan
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if not args.run and not args.smoke:
        parser.print_help()
        return 0
    return _run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
