"""Fast contract tests for the task 06 load-test script.

These tests intentionally do NOT run the load matrix (each worker needs a real
uvicorn server and imports the full app, which costs >10s on this machine).
They cover the fixed plan, SSE/answer validation, summary aggregation and the
CLI surface; the quantitative run lives in
``evals/results/task06/loadtest/`` and is driven by
``evals/scripts/task06_loadtest.py --run``.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from evals.scripts import task06_loadtest as lt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "evals" / "scripts" / "task06_loadtest.py"


# ---------------------------------------------------------------------------
# Plan / CLI
# ---------------------------------------------------------------------------


def test_canonical_plan_shape() -> None:
    plan = lt.build_plan()
    ids = [config["worker_id"] for config in plan]
    assert ids == [
        "inline-cacheoff",
        "pool-cacheoff",
        "pool-cacheon",
        "pool-cacheon-miss",
        "pool-cacheoff-miss",
        "pool-cacheon-coalesce",
        "pool-queuefull",
        "pool-cacheon-sse",
        "real-pool-cacheon",
        "real-pool-cacheon-miss",
    ]
    assert len(set(ids)) == len(ids)
    by_id = {config["worker_id"]: config for config in plan}
    for arm in ("inline-cacheoff", "pool-cacheoff", "pool-cacheon"):
        config = by_id[arm]
        assert config["plan"] == "warm"
        assert config["concurrency_levels"] == [1, 5, 10, 20]
        assert config["requests"] == 20
        assert config["cold_request"] is True
        assert config["warmup_requests"] == 2
        assert config["embedding"] == "fake"
    assert by_id["inline-cacheoff"]["execution_mode"] == "inline"
    assert by_id["inline-cacheoff"]["cache_enabled"] is False
    assert by_id["pool-cacheoff"]["cache_enabled"] is False
    assert by_id["pool-cacheon"]["execution_mode"] == "pool"
    assert by_id["pool-cacheon"]["cache_enabled"] is True
    for arm in ("pool-cacheon-miss", "pool-cacheoff-miss"):
        assert by_id[arm]["plan"] == "miss"
        assert by_id[arm]["concurrency_levels"] == [5, 10]
        assert by_id[arm]["requests"] == 20
    queue = by_id["pool-queuefull"]
    assert queue["plan"] == "queue_full"
    assert (queue["worker_threads"], queue["queue_limit"]) == (1, 1)
    assert queue["queue_timeout_seconds"] == 0.2
    assert queue["llm_delay_seconds"] == 0.3
    assert queue["concurrency_levels"] == [4]
    sse = by_id["pool-cacheon-sse"]
    assert sse["scenario"] == "sse"
    assert sse["plan"] == "sse_burst"
    assert sse["sse_streams"] == 5
    assert sse["llm_model_name"] == lt.SIMULATED_ASYNC_LLM_MODEL
    real = by_id["real-pool-cacheon"]
    assert real["embedding"] == "real"
    assert real["concurrency_levels"] == [1, 5]
    assert real["requests"] == 8
    assert by_id["real-pool-cacheon-miss"]["plan"] == "miss"
    assert by_id["real-pool-cacheon-miss"]["embedding"] == "real"


def test_smoke_plan_is_tiny() -> None:
    plan = lt.build_plan(smoke=True)
    assert [config["worker_id"] for config in plan] == [
        "smoke-pool-cacheon",
        "smoke-pool-cacheon-sse",
    ]
    assert all(config["requests"] <= 2 for config in plan)
    assert all(config["embedding"] == "fake" for config in plan)


def test_only_filter_selects_groups() -> None:
    plan = lt.build_plan()
    selected, tokens = lt._filter_plan(plan, "real,queue-full")
    assert tokens == ["real", "queue-full"]
    assert {config["worker_id"] for config in selected} == {
        "real-pool-cacheon",
        "real-pool-cacheon-miss",
        "pool-queuefull",
    }
    selected, _ = lt._filter_plan(plan, "pool-cacheon")
    # Exact token match: only the warm arm carries the "pool-cacheon" group.
    assert {config["worker_id"] for config in selected} == {"pool-cacheon"}
    selected, _ = lt._filter_plan(plan, "miss")
    assert {config["worker_id"] for config in selected} == {
        "pool-cacheon-miss",
        "pool-cacheoff-miss",
        "real-pool-cacheon-miss",
    }


@pytest.mark.integration
def test_cli_list_prints_plan() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--list"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["schema"] == lt.SCHEMA
    assert len(payload["workers"]) == 10
    warm = next(
        item for item in payload["workers"] if item["worker_id"] == "pool-cacheon"
    )
    assert warm["concurrency_levels"] == [1, 5, 10, 20]


def test_query_plan_miss_is_unique() -> None:
    miss = lt._query_plan("miss", 20)
    assert len(miss) == 20
    assert len(set(miss)) == 20
    warm = lt._query_plan("warm", 5)
    assert warm == [lt.WARM_QUERY] * 5


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------


def test_percentile_and_latency_stats() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert lt._percentile_nearest_rank(values, 0.50) == 30.0
    assert lt._percentile_nearest_rank(values, 0.95) == 50.0
    assert lt._percentile_nearest_rank([], 0.95) == 0.0
    stats = lt._latency_stats(values)
    assert stats["count"] == 5
    assert stats["mean_ms"] == 30.0
    assert stats["p50_ms"] == 30.0
    assert stats["p95_ms"] == 50.0
    assert stats["p99_ms"] == 50.0
    assert stats["min_ms"] == 10.0
    assert stats["max_ms"] == 50.0
    empty = lt._latency_stats([])
    assert empty["count"] == 0
    assert empty["p95_ms"] is None


# ---------------------------------------------------------------------------
# Answer / SSE validation
# ---------------------------------------------------------------------------


def _answer_payload(**overrides: object) -> dict:
    from app.models import (
        AnswerResponse,
        Citation,
        Claim,
        EvidenceLink,
        TokenUsage,
    )

    link = EvidenceLink(
        citation_id="C1",
        chunk_id="chunk_1",
        quote="证据内容",
        start_char=0,
        end_char=4,
    )
    timings = {key: 0.0 for key in lt.REQUIRED_TIMING_KEYS}
    timings.update(
        {
            "queue": 0.0,
            "query_embedding": 0.2,
            "embedding_wait": 0.0,
            "retrieval_total": 20.0,
            "evidence_gate": 0.01,
            "llm_generation": 120.0,
            "claim_validation": 2.0,
            "persistence": 8.0,
            "total": 150.0,
        }
    )
    payload = AnswerResponse(
        answer_id="answer_abc",
        query=lt.WARM_QUERY,
        answer=lt.EXPECTED_ANSWER,
        citations=[
            Citation(
                citation_id="C1",
                chunk_id="chunk_1",
                source="evidence-chain.md",
                quote="证据内容",
                start_char=0,
                end_char=4,
            )
        ],
        claims=[
            Claim(
                claim_id="claim_1",
                text=lt.EXPECTED_CLAIM,
                support_status="supported",
                evidence=[link],
            )
        ],
        trace_id="trace_abc",
        model=lt.SIMULATED_LLM_MODEL,
        latency_ms=150.0,
        token_usage=TokenUsage(
            prompt_tokens=120,
            completion_tokens=30,
            total_tokens=150,
            estimated_cost=0.00048,
        ),
        timings_ms=timings,
    )
    data = payload.model_dump(mode="json")
    data.update(overrides)
    return data


def _validate(payload: dict, **overrides: object):
    expected = {
        "expected_answer": lt.EXPECTED_ANSWER,
        "expected_model": lt.SIMULATED_LLM_MODEL,
        "expected_tokens": (120, 30, 150),
        "expected_llm_delay_ms": 120.0,
    }
    expected.update(overrides)
    return lt.validate_answer_payload(payload, **expected)


def test_validate_answer_payload_accepts_expected_answer() -> None:
    valid, errors, summary = _validate(_answer_payload())
    assert valid is True, errors
    assert errors == []
    assert summary["answer"] == lt.EXPECTED_ANSWER
    assert summary["answer_matches_expected"] is True
    assert summary["server_total_ms"] == 150.0
    assert summary["token_usage"]["total_tokens"] == 150
    assert summary["claims_count"] == 1
    assert summary["citations_count"] == 1
    # The app now emits all 15 timings keys, including rerank_wait.
    assert summary["server_timings_ms"]["rerank_wait"] == 0.0
    assert set(lt.REQUIRED_TIMING_KEYS) <= set(summary["server_timings_ms"])


def test_validate_answer_payload_flags_contract_violations() -> None:
    payload = _answer_payload()
    payload["timings_ms"].pop("queue")
    valid, errors, _ = _validate(payload)
    assert valid is False
    assert any(error.startswith("missing_timings:queue") for error in errors)

    valid, errors, _ = _validate(_answer_payload(answer="另一个回答 [C1]"))
    assert valid is False
    assert "answer_mismatch" in errors

    valid, errors, _ = _validate(
        _answer_payload(
            citations=[
                {
                    "citation_id": "C2",
                    "chunk_id": "chunk_1",
                    "source": "evidence-chain.md",
                    "quote": "证据内容",
                    "start_char": 0,
                    "end_char": 4,
                }
            ]
        )
    )
    assert valid is False
    assert "first_citation_not_C1" in errors

    payload = _answer_payload()
    payload["timings_ms"]["llm_generation"] = 5.0
    payload["timings_ms"]["total"] = 20.0
    valid, errors, _ = _validate(payload)
    assert valid is False
    assert any(error.startswith("llm_delay_not_observed") for error in errors)

    valid, errors, _ = _validate(
        _answer_payload(token_usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
    )
    assert valid is False
    assert any(error.startswith("token_mismatch") for error in errors)


def _sse_text(events: list[tuple[str, dict]]) -> str:
    frames = []
    for name, data in events:
        frames.append(
            f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"
        )
    return "".join(frames)


def _valid_sse_events() -> list[tuple[str, dict]]:
    stages = list(lt.SSE_STAGES)
    events: list[tuple[str, dict]] = []
    sequence = 1
    for stage in stages:
        events.append(
            (
                "progress",
                {
                    "sequence": sequence,
                    "type": "stage",
                    "stage": stage,
                    "status": "completed",
                },
            )
        )
        sequence += 1
    payload = _answer_payload()
    payload["sequence"] = sequence
    events.append(("answer", payload))
    sequence += 1
    events.append(
        (
            "done",
            {
                "sequence": sequence,
                "trace_id": payload["trace_id"],
                "answer_id": payload["answer_id"],
                "cancelled": False,
            },
        )
    )
    return events


def _validate_sse(events: list[tuple[str, dict]]):
    parsed, parse_errors = lt.parse_sse_text(_sse_text(events))
    assert parse_errors == []
    verdict = lt.validate_sse_events(
        parsed,
        expected_answer=lt.EXPECTED_ANSWER,
        expected_model=lt.SIMULATED_LLM_MODEL,
        expected_tokens=(120, 30, 150),
        expected_llm_delay_ms=120.0,
    )
    return verdict


def test_parse_sse_ignores_ping_and_keeps_order() -> None:
    events = _valid_sse_events()
    text = ": ping\n\n" + _sse_text(events)
    parsed, errors = lt.parse_sse_text(text)
    assert errors == []
    assert [item["event"] for item in parsed][:2] == ["progress", "progress"]
    assert parsed[-1]["event"] == "done"
    assert parsed[-2]["data"]["sequence"] == len(events) - 1

    malformed, parse_errors = lt.parse_sse_text(
        "event: progress\ndata: {not-json}\n\n"
    )
    assert malformed and malformed[0]["data"] is None
    assert parse_errors and parse_errors[0].startswith("bad_json")


def test_validate_sse_valid_stream() -> None:
    verdict = _validate_sse(_valid_sse_events())
    assert verdict["valid"] is True, verdict["errors"]
    assert verdict["answer_event_count"] == 1
    assert verdict["done_event_count"] == 1
    assert verdict["error_event_count"] == 0
    assert verdict["sequence_valid"] is True
    assert verdict["unvalidated_text_leaked"] is False
    assert set(lt.SSE_STAGES) <= set(verdict["progress_stages"])
    assert verdict["done_consistent"] is True


def test_validate_sse_rejects_leaks_gaps_and_errors() -> None:
    events = _valid_sse_events()
    # Unvalidated text in a progress event must be flagged.
    leaked = list(events)
    leaked[0] = (
        "progress",
        {
            "sequence": 1,
            "type": "stage",
            "stage": "queue",
            "status": "completed",
            "text": lt.EXPECTED_ANSWER,
        },
    )
    verdict = _validate_sse(leaked)
    assert verdict["valid"] is False
    assert verdict["unvalidated_text_leaked"] is True

    # Missing sequence number -> not contiguous.
    gapped = list(events)
    gapped[3] = ("progress", {**gapped[3][1], "sequence": 99})
    verdict = _validate_sse(gapped)
    assert verdict["valid"] is False
    assert verdict["sequence_valid"] is False

    # An error event before done is never a valid answer stream.
    errored = events[:-1] + [
        ("error", {"sequence": events[-1][1]["sequence"], "detail": "boom"}),
        (
            "done",
            {
                "sequence": events[-1][1]["sequence"] + 1,
                "trace_id": events[-2][1]["trace_id"],
                "answer_id": None,
                "cancelled": False,
            },
        ),
    ]
    verdict = _validate_sse(errored)
    assert verdict["valid"] is False
    assert verdict["error_event_count"] == 1

    # Unvalidated/wrong answer text inside the answer event is rejected.
    wrong = list(events)
    wrong[-2] = ("answer", {**wrong[-2][1], "answer": "未校验的原始文本 [C9]"})
    verdict = _validate_sse(wrong)
    assert verdict["valid"] is False
    assert verdict["answer_valid"] is False
    assert any("answer:answer_mismatch" in error for error in verdict["errors"])


# ---------------------------------------------------------------------------
# Summary shape (synthetic worker result, no server)
# ---------------------------------------------------------------------------


def _fake_timings(**overrides: float) -> dict[str, float]:
    timings = {key: 0.0 for key in lt.TIMING_KEYS}
    timings.update(
        {
            "queue": 0.0,
            "query_embedding": 0.2,
            "retrieval_total": 20.0,
            "evidence_gate": 0.01,
            "llm_generation": 120.0,
            "claim_validation": 2.0,
            "persistence": 8.0,
            "total": 150.0,
        }
    )
    timings.update(overrides)
    return timings


def _fake_cache(*, hits: int, misses: int, requests: int, enabled: bool = True):
    return {
        "enabled": enabled,
        "max_entries": 256 if enabled else 0,
        "size": 1 if enabled else 0,
        "model_version": lt.SIMULATED_EMBED_MODEL,
        "hits": hits,
        "misses": misses,
        "coalesced": 0,
        "evictions": 0,
        "errors": 0,
        "requests": requests,
        "hit_rate": ((hits) / requests) if requests else 0.0,
    }


def _fake_answer_row(
    config: dict,
    *,
    concurrency: int,
    index: int,
    phase: str,
    latency: float = 150.0,
    cache_hit: bool = True,
    timings: dict[str, float] | None = None,
) -> dict:
    timings = timings or _fake_timings()
    return {
        "worker_id": config["worker_id"],
        "arm": config["arm"],
        "scenario": config["scenario"],
        "plan": config["plan"],
        "embedding": config["embedding"],
        "execution_mode": config["execution_mode"],
        "cache_enabled": config["cache_enabled"],
        "concurrency": concurrency,
        "level_index": 0 if phase == "measured" else None,
        "request_index": index,
        "phase": phase,
        "query_kind": "repeated",
        "query": lt.WARM_QUERY,
        "status_code": 200,
        "ok": True,
        "error_type": None,
        "error_detail": None,
        "latency_ms": latency,
        "client_minus_server_ms": round(latency - timings["total"], 4),
        "server_latency_ms": timings["total"],
        "server_total_ms": timings["total"],
        "server_timings_ms": timings,
        "answer_valid": True,
        "validation_errors": [],
        "answer_matches_expected": True,
        "answer": lt.EXPECTED_ANSWER,
        "answer_id": "answer_x",
        "trace_id": "trace_x",
        "claims_count": 1,
        "citations_count": 1,
        "token_usage": {
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "total_tokens": 150,
            "estimated_cost": 0.00048,
        },
        "trace_verified": True,
        "trace_error": None,
        "trace_cache_hit": cache_hit,
        "trace_cache_coalesced": False,
        "trace_cache_key": "key",
        "trace_cache_encoded": not cache_hit,
        "trace_errors": [],
        "trace_rerank_wait_ms": 0.0,
        "started_offset_ms": 0.0,
        "finished_offset_ms": latency,
    }


def _fake_warm_result() -> dict:
    config = {
        "worker_id": "pool-cacheon",
        "arm": "pool-cacheon",
        "scenario": "answer",
        "plan": "warm",
        "embedding": "fake",
        "execution_mode": "pool",
        "cache_enabled": True,
        "concurrency_levels": [1, 5],
        "concurrency": 1,
        "requests": 2,
        "cold_request": True,
        "warmup_requests": 2,
        "llm_delay_seconds": 0.12,
        "llm_model_name": lt.SIMULATED_LLM_MODEL,
        "llm_prompt_tokens": 120,
        "llm_completion_tokens": 30,
        "llm_total_tokens": 150,
        "fake_embed_delay_ms": 5.0,
        "health_interval_ms": 25.0,
        "expected_answer": lt.EXPECTED_ANSWER,
    }
    probes = [
        {
            "probe_index": index,
            "phase": "during_load",
            "started_offset_ms": index * 25.0,
            "latency_ms": 5.0 + index,
            "status_code": 200,
            "ok": True,
            "error": None,
        }
        for index in range(4)
    ]
    baseline = [
        {
            "probe_index": index,
            "phase": "baseline",
            "started_offset_ms": None,
            "latency_ms": 4.0,
            "status_code": 200,
            "ok": True,
            "error": None,
        }
        for index in range(5)
    ]
    cold = _fake_answer_row(
        config, concurrency=1, index=0, phase="cold", latency=160.0, cache_hit=False
    )
    warmups = [
        _fake_answer_row(config, concurrency=1, index=index, phase="warmup")
        for index in range(2)
    ]
    measured_c1 = [
        _fake_answer_row(config, concurrency=1, index=index, phase="measured")
        for index in range(2)
    ]
    measured_c5 = [
        _fake_answer_row(config, concurrency=5, index=index, phase="measured")
        for index in range(2)
    ]
    cache_before = _fake_cache(hits=0, misses=0, requests=0)
    cache_after_cold = _fake_cache(hits=0, misses=1, requests=1)
    cache_after_warmup = _fake_cache(hits=2, misses=1, requests=3)
    cache_after_c1 = _fake_cache(hits=4, misses=1, requests=5)
    cache_after_c5 = _fake_cache(hits=6, misses=1, requests=7)
    pool_before = {"submitted": 3, "completed": 3, "rejected": 0, "failed": 0}
    pool_after_c1 = {"submitted": 5, "completed": 5, "rejected": 0, "failed": 0}
    pool_after_c5 = {"submitted": 7, "completed": 7, "rejected": 0, "failed": 0}
    level_meta = [
        {
            "level_index": 0,
            "concurrency": 1,
            "planned": 2,
            "wall_seconds": 0.3,
            "embed_query_calls_before": 1,
            "embed_query_calls_after": 1,
            "embed_query_calls_delta": 0,
            "cpu_before_seconds": 1.0,
            "cpu_after_seconds": 1.2,
            "load_cpu_seconds": 0.2,
            "peak_before_load_bytes": 100_000_000,
            "peak_after_load_bytes": 100_000_000,
            "pool_before": pool_before,
            "pool_after": pool_after_c1,
            "limiter_after": {"embedding_calls": 5},
            "cache_after": cache_after_c1,
            "probes": probes,
            "metrics_after": {},
        },
        {
            "level_index": 1,
            "concurrency": 5,
            "planned": 2,
            "wall_seconds": 0.2,
            "embed_query_calls_before": 1,
            "embed_query_calls_after": 1,
            "embed_query_calls_delta": 0,
            "cpu_before_seconds": 1.2,
            "cpu_after_seconds": 1.4,
            "load_cpu_seconds": 0.2,
            "peak_before_load_bytes": 100_000_000,
            "peak_after_load_bytes": 100_000_000,
            "pool_before": pool_after_c1,
            "pool_after": pool_after_c5,
            "limiter_after": {"embedding_calls": 7},
            "cache_after": cache_after_c5,
            "probes": probes,
            "metrics_after": {},
        },
    ]
    return {
        "config": config,
        "worker_id": "pool-cacheon",
        "arm": "pool-cacheon",
        "scenario": "answer",
        "plan": "warm",
        "requests": [cold, *warmups, *measured_c1, *measured_c5],
        "cold": cold,
        "warmup": warmups,
        "levels": level_meta,
        "health": {"interval_ms": 25.0, "baseline": baseline},
        "cache": {
            "before": cache_before,
            "after_cold": cache_after_cold,
            "after_warmup": cache_after_warmup,
            "after": cache_after_c5,
            "after_levels": [cache_after_c1, cache_after_c5],
        },
        "metrics": {
            "before": {
                "embedding_cache": cache_before,
                "request_pool": {},
            },
            "after_cold": {"embedding_cache": cache_after_cold},
            "after_warmup": {"embedding_cache": cache_after_warmup},
            "after": {
                "embedding_cache": cache_after_c5,
                "request_pool": {
                    **pool_after_c5,
                    "mode": "pool",
                    "workers": 4,
                    "queue_limit": 32,
                    "capacity": 36,
                    "queue_timeout_seconds": 5.0,
                    "queue_ms_avg": 0.0,
                },
                "inference_limiter": {
                    "embedding_calls": 7,
                    "embedding_wait_avg_ms": 0.0,
                    "embedding_wait_max_ms": 0.0,
                    "reranker_calls": 7,
                    "reranker_wait_avg_ms": 0.0,
                },
                "embedding_model_load_count": 0,
                "async_llm_enabled": True,
            },
        },
        "cpu": {
            "load_cpu_seconds_total": 0.4,
            "peak_before_load_bytes": 100_000_000,
            "peak_after_load_bytes": 100_000_000,
        },
        "embedder": {
            "kind": "fake",
            "model_name": lt.SIMULATED_EMBED_MODEL,
            "query_calls": 1,
            "document_calls": 6,
            "model_load_ms": 0.0,
            "load_count": 0,
            "load_count_from_metrics": 0,
        },
        "llm": {
            "kind": "simulated-sync",
            "calls": 7,
            "real_api_calls": 0,
            "delay_seconds": 0.12,
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "total_tokens": 150,
        },
        "process": {
            "pid": 1234,
            "scope": "test",
            "peak_before_load_bytes": 100_000_000,
            "peak_after_load_bytes": 100_000_000,
            "peak_working_set_bytes": 100_000_000,
            "load_cpu_seconds": 0.4,
            "total_cpu_seconds": 2.0,
            "worker_wall_seconds": 10.0,
        },
        "timings": {"worker_total_seconds": 10.0, "seed_ms": 500.0},
        "data": {
            "documents": 6,
            "chunks_ingested": 7,
            "active_chunks": 7,
            "vector_count": 7,
            "seed_ms": 500.0,
        },
        "observed": {
            "lexical_backend": "fts5_bm25+coverage",
            "effective_rerank_mode": "linear",
            "embedding_model": lt.SIMULATED_EMBED_MODEL,
        },
        "verification": {
            "checks": [{"name": "synthetic", "passed": True, "detail": None}],
            "checks_total": 1,
            "checks_failed": 0,
            "all_passed": True,
        },
        "deepseek_api_configured": False,
    }


def test_summarize_worker_emits_one_row_per_level() -> None:
    summary = lt._summarize_worker(_fake_warm_result())
    assert summary["worker_id"] == "pool-cacheon"
    assert len(summary["levels"]) == 2
    c1, c5 = summary["levels"]
    assert c1["row_id"] == "pool-cacheon-c1"
    assert c1["concurrency"] == 1
    assert c5["concurrency"] == 5
    assert c1["requests"]["measured"] == 2
    assert c1["requests"]["success"] == 2
    assert c1["qps_success"] == round(2 / 0.3, 3)
    assert c1["latency_success"]["mean_ms"] == 150.0
    assert c1["health"]["during_load"]["p50_ms"] is not None
    assert c1["cache"]["measured_hit_rate"] == 1.0
    assert c1["stages"]["query_embedding"]["mean_ms"] == 0.2
    assert c1["pool"]["submitted"] == 2
    assert c1["pool"]["completed"] == 2
    assert c1["process"]["load_cpu_seconds"] == 0.2
    assert c1["process"]["peak_working_set_bytes"] == 100_000_000
    assert c1["cold"]["cache_hit"] is False
    assert c1["cold"]["latency_ms"] == 160.0
    assert c1["warmup"][0]["cache_hit"] is True
    assert summary["cache"]["after"]["hits"] == 6
    assert summary["arm_cache"]["measured_trace_hits"] == 4
    assert summary["arm_cache"]["measured_hit_rate"] == 1.0
    assert summary["verification"]["all_passed"] is True


def test_verify_result_accepts_consistent_warm_arm() -> None:
    from types import SimpleNamespace

    result = _fake_warm_result()
    config = result["config"]
    llm = SimpleNamespace(calls=7)
    embedder = SimpleNamespace(query_calls=1)
    verdict = lt._verify_result(result, config, llm, embedder)
    assert verdict["all_passed"] is True, [
        item for item in verdict["checks"] if not item["passed"]
    ]
    assert verdict["checks_failed"] == 0
    assert verdict["observations"]["rerank_wait_in_timings_ms"] is True
    assert verdict["observations"]["rerank_wait_from_trace_config"] is True
    assert len(verdict["observations"]["timings_keys_observed"]) == 15


def test_flatten_request_row_covers_csv_and_falls_back_to_trace_rerank_wait() -> None:
    config = _fake_warm_result()["config"]
    timings = _fake_timings()
    timings.pop("rerank_wait")
    row = _fake_answer_row(
        config, concurrency=5, index=0, phase="measured", timings=timings
    )
    flat = lt._flatten_request_row(row)
    assert set(lt.CSV_COLUMNS) <= set(flat)
    assert flat["query_embedding_ms"] == 0.2
    # rerank_wait is absent from timings_ms; it is filled from the trace config.
    assert flat["rerank_wait_ms"] == 0.0
    assert flat["trace_rerank_wait_ms"] == 0.0
    assert flat["level_index"] == 0
    assert flat["client_minus_server_ms"] == 0.0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
