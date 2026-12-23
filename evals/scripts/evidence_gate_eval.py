"""Evidence-gate evaluation (task 02): threshold scan, OOD probes, full report.

Three phases (``--phase scan|probes-full|report|all``); ``all`` runs
``scan`` + ``report`` only, and does **not** run ``probes-full`` (run
``probes-full`` separately first if the OOD full arms are missing):

``scan``
    Build per-question calibration records for dev 35 + OOD 8 probes for two
    score sources (raw ``vector_score`` and raw cross-encoder
    ``rerank_raw_score``; both are ``max`` over ``selected_hits`` exactly like
    ``app.evidence_gate._gate_score``), run the complete threshold scan and
    compare the auto-selected cut points with the frozen candidate thresholds.
    Writes ``gate-records-<source>.jsonl``, ``gate-scan-<source>.json``,
    ``gate-scan-summary.json`` and ``gate-scan.md``.  No answer-model calls.

``probes-full``
    Run the 8 OOD diagnostic probes through the real answer path for the four
    frozen arms (CE/vector x gate-off/gate-on) so OOD call/token/cost savings
    are measured rather than estimated.  This phase calls DeepSeek serially.

``report``
    Read every ``evaluation_mode=full`` result JSONL in the results directory
    (dev/test/probes, CE/vector, gate-off/gate-on), pair on/off arms, verify
    early-refusal invariants, separate normal refusals from validation
    failures and runtime errors, compare calls/tokens/cost/latency, and
    validate the frozen thresholds on the test split.  Writes
    ``evidence-gate-eval-summary.json``, ``evidence-gate-eval.md`` and
    ``evidence-gate-eval-per-question.jsonl``.

Frozen operating points (from the lead's joint review of the dev+OOD scan):

- cross-encoder: low=0.08, high=0.50, version ``dev35+ood8-ce-v1``
- vector:        low=0.50, high=0.55, version ``dev35+ood8-vector-v1``

The user's rule is enforced by :mod:`evals.gate_calibration`: false refusals
hard-capped at 5% of answerable (<=1/24 on dev), 0 false refusals preferred,
then maximize out-of-domain interception.  The test split is never used for
selection: it is only validated against the frozen thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.gate_calibration import (  # noqa: E402
    DEFAULT_MAX_FALSE_REFUSAL_RATE,
    ESTIMATE_BASIS,
    GateCalibrationResult,
    ThresholdScanRow,
    default_low_thresholds,
    evaluate_threshold,
    scan_thresholds,
    select_threshold,
)
from evals.retrieval_metrics import load_jsonl  # noqa: E402

WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
TASK_TMP = PROJECT_ROOT / ".runtime" / "experiments"
DEFAULT_RESULTS_DIR = TASK_TMP / "results"
DEFAULT_RUNTIME_DIR = PROJECT_ROOT / ".runtime" / "week5-v1"
DEFAULT_HF_HOME = Path(os.environ.get("HF_HOME") or WORKSPACE_ROOT / ".cache" / "huggingface")
QUESTIONS_PATH = PROJECT_ROOT / "evals" / "datasets" / "questions.jsonl"
SPLITS_PATH = PROJECT_ROOT / "evals" / "splits.json"
PROBES_PATH = PROJECT_ROOT / "evals" / "datasets" / "evidence_gate_probes.jsonl"

SCAN_SCHEMA = "gate-scan-v1"
REPORT_SCHEMA = "evidence-gate-eval-v1"
REFUSAL_TEXT = "现有资料不足以回答该问题。"

# Frozen operating points (lead-confirmed after joint scan review).
FROZEN: dict[str, dict[str, Any]] = {
    "cross_encoder": {
        "source": "cross_encoder",
        "slug": "ce",
        "rerank_mode": "cross_encoder",
        "low": 0.08,
        "high": 0.50,
        "threshold_version": "dev35+ood8-ce-v1",
        "rerank_args": [
            "--rerank-mode",
            "cross_encoder",
            "--rerank-model",
            "BAAI/bge-reranker-base",
            "--rerank-local-files-only",
        ],
    },
    "vector": {
        "source": "vector",
        "slug": "vector",
        "rerank_mode": "linear",
        "low": 0.50,
        "high": 0.55,
        "threshold_version": "dev35+ood8-vector-v1",
        "rerank_args": ["--rerank-mode", "linear"],
    },
}
# Allow-one-false comparison point (not selected under the 0-false target).
ALLOW_ONE: dict[str, dict[str, float]] = {
    "cross_encoder": {"low": 0.10, "high": 0.50},
    "vector": {"low": 0.52, "high": 0.55},
}
SOURCE_ORDER: tuple[str, ...] = ("cross_encoder", "vector")
GROUP_ORDER: tuple[str, ...] = (
    "answerable",
    "topic_missing",
    "conflict",
    "out_of_domain",
)
KIND_ORDER: dict[str, int] = {"dev": 0, "test": 1, "probes": 2}
SOURCE_RANK: dict[str, int] = {"cross_encoder": 0, "vector": 1}

# Error taxonomy (see app/evidence.py and app/answer.py).
NORMAL_MARKER = "insufficient_evidence"
VALIDATION_PREFIXES = (
    "invalid_model_response:",
    "invalid_citation_id:",
    "invalid_citations:",
    "invalid_char_range:",
    "unsupported_claim:",
    "citation_marker_mismatch:",
)
VALIDATION_EXACT = {
    "refusal_with_claims",
    "missing_claims",
    "missing_citations",
}
RUNTIME_PREFIXES = (
    "llm_error:",
    "retrieval_error:",
    "missing_chunk:",
    "unknown_chunk:",
    "chunk_mismatch:",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            json.dumps(_jsonable(row), ensure_ascii=False) for row in rows
        )
        + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(
        0,
        min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1),
    )
    return ordered[index]


def _normalize_ws(value: str) -> str:
    return " ".join(value.split())


def _is_refusal(answer: Any) -> bool:
    return _normalize_ws(str(answer or "")) == _normalize_ws(REFUSAL_TEXT)


def _latency_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "unit": "ms",
        "total": sum(values),
        "mean": sum(values) / len(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
        "p95_method": "nearest-rank (same as build_v1_report.percentile)",
    }


def _load_questions(split: str) -> list[dict[str, Any]]:
    questions = load_jsonl(QUESTIONS_PATH)
    if split == "all":
        return questions
    payload = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    if split not in {"dev", "test"}:
        raise ValueError(f"unsupported split: {split}")
    split_ids = {str(item) for item in payload[split]}
    return [
        question
        for question in questions
        if str(question["id"]) in split_ids
    ]


def _load_probes() -> list[dict[str, Any]]:
    probes = load_jsonl(PROBES_PATH)
    ids = [str(row["id"]) for row in probes]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate probe ids in evidence_gate_probes.jsonl")
    for row in probes:
        if row.get("group") != "out_of_domain":
            raise ValueError(
                f"probe {row.get('id')!r} is not group=out_of_domain"
            )
    return probes


def _dev_group(question: dict[str, Any]) -> str:
    if bool(question.get("answerable")):
        return "answerable"
    if question.get("category") == "conflict":
        return "conflict"
    return "topic_missing"


def _first_row(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    payload = json.loads(line)
                    return payload if isinstance(payload, dict) else None
    except (OSError, ValueError):
        return None
    return None


# ---------------------------------------------------------------------------
# Gate score extraction (mirrors app/evidence_gate._gate_score)
# ---------------------------------------------------------------------------


def _gate_score_from_selected_hits(
    result: dict[str, Any],
    source: str,
) -> tuple[float | None, str | None, str | None]:
    """Return (max raw score over selected_hits, chunk_id, note)."""
    hits = result.get("selected_hits") or []
    if not hits:
        return None, None, "empty_context"
    if source == "cross_encoder":
        if result.get("rerank_fallback") or result.get(
            "effective_rerank_mode"
        ) != "cross_encoder":
            return None, None, "skipped_fallback"
        values: list[tuple[float, str]] = []
        for hit in hits:
            metadata = hit.get("metadata") or {}
            raw = metadata.get("rerank_raw_score")
            if raw is None:
                return None, None, "missing_cross_encoder_raw_score"
            try:
                score = float(raw)
            except (TypeError, ValueError):
                return None, None, "non_numeric_cross_encoder_score"
            if not math.isfinite(score):
                return None, None, "non_finite_cross_encoder_score"
            values.append((score, str(hit.get("chunk_id", ""))))
    else:
        values = []
        for hit in hits:
            metadata = hit.get("metadata") or {}
            raw = metadata.get("vector_score")
            if raw is None:
                continue
            try:
                score = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(score):
                values.append((score, str(hit.get("chunk_id", ""))))
        if not values:
            return None, None, "missing_raw_vector_similarity"
    best_score, best_chunk_id = max(
        values,
        key=lambda item: (item[0], item[1]),
    )
    return best_score, best_chunk_id, None


def _gate_score_from_trace(trace: Any, source: str) -> tuple[float | None, str | None, str | None]:
    """Live-trace variant used only by --run-probes."""
    hits = list(trace.selected_hits)
    if not hits:
        return None, None, "empty_context"
    if source == "cross_encoder":
        if trace.config.get("rerank_fallback") or trace.config.get(
            "effective_rerank_mode"
        ) != "cross_encoder":
            return None, None, "skipped_fallback"
        values = []
        for hit in hits:
            raw = hit.metadata.get("rerank_raw_score")
            if raw is None:
                return None, None, "missing_cross_encoder_raw_score"
            score = float(raw)
            if not math.isfinite(score):
                return None, None, "non_finite_cross_encoder_score"
            values.append((score, hit.chunk.chunk_id))
    else:
        values = []
        for hit in hits:
            raw = hit.metadata.get("vector_score")
            if raw is None:
                continue
            score = float(raw)
            if math.isfinite(score):
                values.append((score, hit.chunk.chunk_id))
        if not values:
            return None, None, "missing_raw_vector_similarity"
    best_score, best_chunk_id = max(values, key=lambda item: (item[0], item[1]))
    return best_score, best_chunk_id, None


# ---------------------------------------------------------------------------
# Discovery helpers
# ---------------------------------------------------------------------------


def _find_dev_retrieval(
    results_dir: Path,
    source: str,
    explicit: str | None,
) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise SystemExit(f"missing --dev-{source}-jsonl: {path}")
        return path
    preferred = {
        "vector": "task01-dev-linear.jsonl",
        "cross_encoder": "task01-dev-cross-encoder.jsonl",
    }[source]
    candidate = results_dir / preferred
    if candidate.exists():
        return candidate
    matches: list[Path] = []
    for path in sorted(results_dir.glob("*.jsonl")):
        first = _first_row(path)
        config = first.get("experiment_config") if first else None
        if not isinstance(config, dict):
            continue
        if config.get("evaluation_mode") != "retrieval":
            continue
        if config.get("dataset_split") != "dev":
            continue
        mode = config.get("rerank_mode")
        if source == "cross_encoder" and mode == "cross_encoder":
            matches.append(path)
        elif source == "vector" and mode in {"linear", "none"}:
            matches.append(path)
    if matches:
        return sorted(
            matches,
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )[0]
    raise SystemExit(
        f"cannot find dev retrieval JSONL for source={source} in "
        f"{results_dir}; pass --dev-{source}-jsonl"
    )


def _load_probe_scores(
    results_dir: Path,
    source: str,
    explicit: str | None,
    probe_ids: set[str],
) -> tuple[Path, dict[str, dict[str, Any]]]:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend(
        [
            results_dir / f"lead-gate-probes-{source}.jsonl",
            results_dir / f"gate-probes-{source}.jsonl",
        ]
    )
    path = next((item for item in candidates if item.exists()), None)
    if path is None:
        raise SystemExit(
            f"probe scores for {source} not found (looked for "
            f"{', '.join(str(item.name) for item in candidates)}); "
            "run --run-probes or pass the probe score JSONL explicitly"
        )
    rows = load_jsonl(path)
    by_id = {str(row.get("id")): row for row in rows}
    missing = probe_ids - set(by_id)
    extra = set(by_id) - probe_ids
    if missing or extra:
        raise SystemExit(
            f"probe score file {path} has mismatched ids; missing="
            f"{sorted(missing)}, extra={sorted(extra)}"
        )
    scores: dict[str, dict[str, Any]] = {}
    for probe_id in sorted(probe_ids):
        row = by_id[probe_id]
        if "selected_hits" in row:
            score, chunk_id, note = _gate_score_from_selected_hits(
                row,
                source,
            )
            effective = row.get("effective_rerank_mode")
        else:
            raw_score = row.get("score")
            score = (
                None
                if raw_score is None
                else float(raw_score)
            )
            chunk_id = row.get("chunk_id")
            note = row.get("score_note")
            effective = row.get("effective_rerank_mode")
            if (
                source == "cross_encoder"
                and effective not in (None, "cross_encoder")
            ):
                score = None
                note = "cross_encoder_not_effective"
        scores[probe_id] = {
            "score": score,
            "chunk_id": chunk_id,
            "latency_ms": float(row.get("latency_ms", 0.0)),
            "effective_rerank_mode": effective,
            "score_note": note,
        }
    return path, scores


def _source_from_config(config: dict[str, Any]) -> str:
    mode = config.get("rerank_mode")
    return "cross_encoder" if mode == "cross_encoder" else "vector"


def _discover_full_arms(
    results_dir: Path,
    *,
    dev_ids: set[str],
    test_ids: set[str],
    probe_ids: set[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Read every full-result JSONL and classify it as dev/test/probes."""
    arms: list[dict[str, Any]] = []
    diagnostics: list[str] = []
    for path in sorted(results_dir.glob("*.jsonl")):
        first = _first_row(path)
        if first is None:
            continue
        config = first.get("experiment_config")
        if not isinstance(config, dict):
            continue
        if config.get("evaluation_mode") != "full":
            continue
        try:
            rows = load_jsonl(path)
        except (OSError, ValueError) as exc:
            diagnostics.append(f"{path.name}: unreadable ({exc}), ignored")
            continue
        ids = [str(row.get("id")) for row in rows]
        if len(ids) != len(set(ids)):
            diagnostics.append(f"{path.name}: duplicate ids, ignored")
            continue
        id_set = set(ids)
        if id_set == probe_ids:
            kind = "probes"
        elif id_set == dev_ids:
            kind = "dev"
        elif id_set == test_ids:
            kind = "test"
        else:
            diagnostics.append(
                f"{path.name}: ids do not match dev/test/probes, ignored"
            )
            continue
        gate_records = [
            row.get("evidence_gate")
            for row in rows
            if isinstance(row.get("evidence_gate"), dict)
        ]
        gate_enabled = bool(config.get("evidence_gate_enabled")) or bool(
            gate_records
        )
        source = _arm_source(rows, config)
        arms.append(
            {
                "arm": path.stem,
                "path": str(path),
                "mtime": path.stat().st_mtime,
                "kind": kind,
                "source": source,
                "gate_enabled": gate_enabled,
                "rows": rows,
                "config": config,
                "gate_records": gate_records,
            }
        )
    arms.sort(
        key=lambda arm: (
            KIND_ORDER.get(arm["kind"], 9),
            SOURCE_RANK.get(arm["source"], 9),
            1 if arm["gate_enabled"] else 0,
            arm["arm"],
        )
    )
    return arms, diagnostics


def _arm_source(rows: list[dict[str, Any]], config: dict[str, Any]) -> str:
    for row in rows:
        gate = row.get("evidence_gate")
        if isinstance(gate, dict):
            score_source = gate.get("score_source")
            if score_source in {"cross_encoder", "vector"}:
                return str(score_source)
    configured = config.get("evidence_gate_score_source")
    if configured in {"cross_encoder", "vector"}:
        return str(configured)
    return _source_from_config(config)


def _arm_thresholds(
    arm: dict[str, Any],
) -> dict[str, Any]:
    config = arm["config"]
    source = arm["source"]
    lows: list[float] = []
    highs: list[float] = []
    versions: list[str] = []
    for gate in arm["gate_records"]:
        low = gate.get("low_threshold")
        high = gate.get("high_threshold")
        version = gate.get("threshold_version")
        if low is not None and low not in lows:
            lows.append(float(low))
        if high is not None and high not in highs:
            highs.append(float(high))
        if version and version not in versions:
            versions.append(str(version))
    if not lows:
        generic_low = config.get("evidence_gate_low_threshold")
        generic_high = config.get("evidence_gate_high_threshold")
        prefix = (
            "evidence_gate_cross_encoder"
            if source == "cross_encoder"
            else "evidence_gate_vector"
        )
        low = (
            generic_low
            if generic_low is not None
            else config.get(f"{prefix}_low_threshold")
        )
        high = (
            generic_high
            if generic_high is not None
            else config.get(f"{prefix}_high_threshold")
        )
        if low is not None:
            lows.append(float(low))
        if high is not None:
            highs.append(float(high))
    if not versions:
        version = config.get("evidence_gate_threshold_version")
        if version:
            versions.append(str(version))
    return {
        "low": lows[0] if lows else None,
        "high": highs[0] if highs else None,
        "low_values": sorted(lows),
        "high_values": sorted(highs),
        "threshold_version": versions[0] if versions else None,
        "versions": sorted(versions),
    }


# ---------------------------------------------------------------------------
# Phase: scan
# ---------------------------------------------------------------------------


def _compact_row(row: ThresholdScanRow) -> dict[str, Any]:
    return {
        "low": row.low,
        "high": row.high,
        "refused_count": row.refused_count,
        "false_refusal_count": row.false_refusal_count,
        "false_refusal_ids": list(row.false_refusal_ids),
        "false_refusal_rate": row.false_refusal_rate,
        "out_of_domain_intercept_count": row.out_of_domain_intercept_count,
        "out_of_domain_intercept_ids": list(
            row.out_of_domain_intercept_ids
        ),
        "out_of_domain_intercept_rate": row.out_of_domain_intercept_rate,
        "topic_missing_intercept_count": row.topic_missing_intercept_count,
        "topic_missing_intercept_ids": list(
            row.topic_missing_intercept_ids
        ),
        "topic_missing_intercept_rate": row.topic_missing_intercept_rate,
        "conflict_intercept_count": row.conflict_intercept_count,
        "conflict_intercept_ids": list(row.conflict_intercept_ids),
        "conflict_intercept_rate": row.conflict_intercept_rate,
        "gray_count": row.gray_count,
        "high_count": row.high_count,
        "no_score_count": row.no_score_count,
        "baseline_model_calls": row.baseline_model_calls,
        "model_calls": row.model_calls,
        "model_calls_saved": row.model_calls_saved,
        "tokens": row.tokens,
        "tokens_saved": row.tokens_saved,
        "tokens_missing_records": row.tokens_missing_records,
        "tokens_complete": row.tokens_complete,
        "cost": row.cost,
        "cost_saved": row.cost_saved,
        "cost_missing_records": row.cost_missing_records,
        "cost_complete": row.cost_complete,
        "latency_ms": row.latency_ms,
        "baseline_latency_ms": row.baseline_latency_ms,
        "latency_saved_ms": row.latency_saved_ms,
        "latency_missing_records": row.latency_missing_records,
        "latency_complete": row.latency_complete,
        "is_estimate": row.is_estimate,
    }


def _decision_set(row: ThresholdScanRow) -> dict[str, list[str]]:
    return {
        "false_refusal_ids": sorted(row.false_refusal_ids),
        "out_of_domain_intercept_ids": sorted(
            row.out_of_domain_intercept_ids
        ),
        "topic_missing_intercept_ids": sorted(
            row.topic_missing_intercept_ids
        ),
        "conflict_intercept_ids": sorted(row.conflict_intercept_ids),
    }


def _baseline_for(
    arms: list[dict[str, Any]],
    ids: set[str],
    source: str,
    *,
    rerank_mode: str | None = None,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    matches = [
        arm
        for arm in arms
        if not arm["gate_enabled"]
        and arm["source"] == source
        and {str(row["id"]) for row in arm["rows"]} == ids
        and (
            rerank_mode is None
            or arm["config"].get("rerank_mode") == rerank_mode
        )
    ]
    if not matches:
        return {}, None
    matches.sort(key=lambda arm: arm["mtime"], reverse=True)
    arm = matches[0]
    baseline: dict[str, dict[str, Any]] = {}
    for row in arm["rows"]:
        record_id = str(row["id"])
        usage = row.get("token_usage") or {}
        tokens = int(usage.get("total_tokens", 0) or 0)
        gate = row.get("evidence_gate")
        called = (
            bool(gate.get("model_called"))
            if isinstance(gate, dict)
            else tokens > 0
        )
        baseline[record_id] = {
            "tokens": tokens,
            "cost": float(usage.get("estimated_cost", 0.0) or 0.0),
            "latency_ms": float(row.get("latency_ms", 0.0)),
            "baseline_model_called": called,
        }
    return baseline, arm["arm"]


def _build_scan_records(
    args: argparse.Namespace,
    source: str,
    *,
    probes: list[dict[str, Any]],
    dev_questions: list[dict[str, Any]],
    full_arms: list[dict[str, Any]],
) -> dict[str, Any]:
    dev_path = _find_dev_retrieval(
        args.results_dir,
        source,
        getattr(args, f"dev_{source}_jsonl", None),
    )
    dev_rows = load_jsonl(dev_path)
    dev_by_id = {str(row["id"]): row for row in dev_rows}
    dev_ids = {str(question["id"]) for question in dev_questions}
    if set(dev_by_id) != dev_ids or len(dev_rows) != len(dev_ids):
        raise SystemExit(
            f"dev retrieval file {dev_path} ids do not match dev split"
        )
    probe_path, probe_scores = _load_probe_scores(
        args.results_dir,
        source,
        getattr(args, f"probe_{source}_jsonl", None),
        {str(probe["id"]) for probe in probes},
    )
    expected_rerank_mode = FROZEN[source]["rerank_mode"]
    baseline_dev, baseline_dev_arm = _baseline_for(
        full_arms,
        dev_ids,
        source,
        rerank_mode=expected_rerank_mode,
    )
    baseline_probes, baseline_probes_arm = _baseline_for(
        full_arms,
        {str(probe["id"]) for probe in probes},
        source,
        rerank_mode=expected_rerank_mode,
    )

    records: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for question in dev_questions:
        question_id = str(question["id"])
        row = dev_by_id[question_id]
        score, chunk_id, note = _gate_score_from_selected_hits(row, source)
        base = baseline_dev.get(question_id)
        record = {
            "id": question_id,
            "group": _dev_group(question),
            "score": score,
            "tokens": base["tokens"] if base else None,
            "cost": base["cost"] if base else None,
            "latency_ms": base["latency_ms"] if base else None,
            "retrieval_latency_ms": float(row.get("latency_ms", 0.0)),
            "baseline_model_called": (
                base["baseline_model_called"] if base else None
            ),
        }
        records.append(record)
        details.append(
            {
                **record,
                "origin": "dev",
                "score_hit_chunk_id": chunk_id,
                "score_note": note,
                "retrieval_jsonl": str(dev_path),
                "baseline_arm": baseline_dev_arm,
            }
        )
    for probe in probes:
        probe_id = str(probe["id"])
        info = probe_scores[probe_id]
        base = baseline_probes.get(probe_id)
        record = {
            "id": probe_id,
            "group": "out_of_domain",
            "score": info["score"],
            "tokens": base["tokens"] if base else None,
            "cost": base["cost"] if base else None,
            "latency_ms": base["latency_ms"] if base else None,
            "retrieval_latency_ms": info["latency_ms"],
            "baseline_model_called": (
                base["baseline_model_called"] if base else None
            ),
        }
        records.append(record)
        details.append(
            {
                **record,
                "origin": "probe",
                "query": probe.get("query"),
                "score_hit_chunk_id": info["chunk_id"],
                "score_note": info["score_note"],
                "effective_rerank_mode": info["effective_rerank_mode"],
                "probe_score_jsonl": str(probe_path),
                "baseline_arm": baseline_probes_arm,
            }
        )

    return {
        "records": records,
        "details": details,
        "dev_retrieval_jsonl": str(dev_path),
        "probe_score_jsonl": str(probe_path),
        "baseline": {
            "dev": {
                "available": bool(baseline_dev),
                "arm": baseline_dev_arm,
                "source": source,
            },
            "probes": {
                "available": bool(baseline_probes),
                "arm": baseline_probes_arm,
                "source": source,
            },
        },
    }


def _group_scores(
    details: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for group in GROUP_ORDER:
        entries = [
            {"id": item["id"], "score": item["score"]}
            for item in details
            if item["group"] == group
        ]
        entries.sort(
            key=lambda item: (
                item["score"] is None,
                item["score"] if item["score"] is not None else 0.0,
                item["id"],
            )
        )
        result[group] = entries
    return result


def _scan_source(
    args: argparse.Namespace,
    source: str,
    *,
    probes: list[dict[str, Any]],
    dev_questions: list[dict[str, Any]],
    full_arms: list[dict[str, Any]],
) -> dict[str, Any]:
    built = _build_scan_records(
        args,
        source,
        probes=probes,
        dev_questions=dev_questions,
        full_arms=full_arms,
    )
    records = built["records"]
    frozen = FROZEN[source]
    allow_one = ALLOW_ONE[source]

    auto_lows = default_low_thresholds(records)
    rows = scan_thresholds(records)  # high == low: complete cut-point scan
    selection_zero = select_threshold(
        rows,
        max_false_refusal_rate=args.max_false_refusal_rate,
        max_false_refusals=args.max_false_refusals,
    )
    selection_allow = select_threshold(
        rows,
        max_false_refusal_rate=args.max_false_refusal_rate,
        max_false_refusals=args.max_false_refusals,
        prefer_zero_false_refusals=False,
    )

    frozen_row = evaluate_threshold(records, frozen["low"], frozen["high"])
    allow_row = evaluate_threshold(records, allow_one["low"], allow_one["high"])

    auto_zero_row = (
        rows[selection_zero.row_index]
        if selection_zero.row_index is not None
        else None
    )
    auto_allow_row = (
        rows[selection_allow.row_index]
        if selection_allow.row_index is not None
        else None
    )

    def _compare(
        auto_row: ThresholdScanRow | None,
        selection: Any,
        reference_row: ThresholdScanRow,
    ) -> dict[str, Any]:
        if auto_row is None:
            return {
                "auto_selected": False,
                "status": selection.status,
                "reason": selection.reason,
                "decision_set_matches_reference": None,
            }
        auto_set = _decision_set(auto_row)
        ref_set = _decision_set(reference_row)
        return {
            "auto_selected": True,
            "auto_low": auto_row.low,
            "auto_high": auto_row.high,
            "status": selection.status,
            "decision_set_matches_reference": auto_set == ref_set,
            "auto_decision_set": auto_set,
            "reference_decision_set": ref_set,
            "note": (
                "auto candidate uses high=low (no gray zone); the frozen "
                "candidate keeps the same refusal set and adds the gray band"
                if auto_set == ref_set
                else "auto candidate and frozen candidate refuse different IDs"
            ),
        }

    # Gray-zone sweep for the two reference lows: every auto cut point above
    # the low bound, showing only gray/high counts (refusals unchanged).
    def _gray_zone(low: float, high_default: float) -> list[dict[str, Any]]:
        highs = [high_default] + [
            value for value in auto_lows if value > low and value != high_default
        ]
        seen: set[float] = set()
        out: list[dict[str, Any]] = []
        for high in highs:
            if high in seen:
                continue
            seen.add(high)
            row = evaluate_threshold(records, low, high)
            out.append(
                {
                    "low": low,
                    "high": high,
                    "gray_count": row.gray_count,
                    "high_count": row.high_count,
                    "no_score_count": row.no_score_count,
                    "false_refusal_ids": list(row.false_refusal_ids),
                    "out_of_domain_intercept_ids": list(
                        row.out_of_domain_intercept_ids
                    ),
                    "model_calls": row.model_calls,
                    "note": (
                        "raising high only moves scores from high to gray; "
                        "refusals, model calls and cost are unchanged"
                    ),
                }
            )
        return out

    record_by_id = {record["id"]: record for record in records}
    allow_false_examples: list[dict[str, Any]] = []
    for record_id in allow_row.false_refusal_ids:
        record = record_by_id.get(record_id)
        if record is None:
            continue
        allow_false_examples.append(
            {
                "id": record_id,
                "group": record["group"],
                "score": record["score"],
                "zero_false_low": frozen["low"],
                "allow_one_low": allow_one["low"],
                "refused_by_zero_false": record_id
                in frozen_row.false_refusal_ids,
                "refused_by_allow_one": True,
                "explanation": (
                    f"score {record['score']} is >= zero-false low "
                    f"{frozen['low']} (not refused) and < allow-one low "
                    f"{allow_one['low']} (refused)"
                ),
            }
        )
    answerable_sorted = sorted(
        record["score"]
        for record in records
        if record["group"] == "answerable" and record["score"] is not None
    )
    ood_sorted = sorted(
        record["score"]
        for record in records
        if record["group"] == "out_of_domain"
        and record["score"] is not None
    )
    next_answerable = next(
        (score for score in answerable_sorted if score > allow_one["low"]),
        None,
    )
    allow_examples = {
        "examples": allow_false_examples,
        "next_answerable_score_above_allow_low": next_answerable,
        "max_out_of_domain_score": ood_sorted[-1] if ood_sorted else None,
        "extra_out_of_domain_ids": sorted(
            set(allow_row.out_of_domain_intercept_ids)
            - set(frozen_row.out_of_domain_intercept_ids)
        ),
        "note": (
            "allow-one-false candidates are kept for the 0-false vs "
            "1-false trade-off only; they are not selected under the "
            "user's 0-false target"
        ),
    }

    group_scores = _group_scores(built["details"])
    group_counts = {
        group: sum(1 for item in built["details"] if item["group"] == group)
        for group in GROUP_ORDER
    }

    selection_zero_dict = selection_zero.to_dict()
    selection_allow_dict = selection_allow.to_dict()

    return {
        "source": source,
        "slug": FROZEN[source]["slug"],
        "score_definition": (
            "max over selected_hits of metadata.rerank_raw_score "
            "(cross-encoder; skipped when fallback/missing)"
            if source == "cross_encoder"
            else "max over selected_hits of metadata.vector_score "
            "(raw vector similarity; missing only if no selected hit has one)"
        ),
        "frozen_config": {
            "source": source,
            "rerank_mode": frozen["rerank_mode"],
            "low": frozen["low"],
            "high": frozen["high"],
            "threshold_version": frozen["threshold_version"],
            "run_eval_args": [
                *frozen["rerank_args"],
                "--evidence-gate",
                "--evidence-gate-score-source",
                source,
                "--evidence-gate-low-threshold",
                str(frozen["low"]),
                "--evidence-gate-high-threshold",
                str(frozen["high"]),
                "--evidence-gate-threshold-version",
                frozen["threshold_version"],
            ],
        },
        "record_count": len(records),
        "group_counts": group_counts,
        "group_scores": group_scores,
        "inputs": {
            "dev_retrieval_jsonl": built["dev_retrieval_jsonl"],
            "probe_score_jsonl": built["probe_score_jsonl"],
            "baseline": built["baseline"],
        },
        "baseline": built["baseline"],
        "auto_low_threshold_count": len(auto_lows),
        "auto_low_thresholds": list(auto_lows),
        "auto_selection": {
            "zero_false": selection_zero_dict,
            "allow_one_false": selection_allow_dict,
        },
        "auto_vs_frozen": {
            "zero_false": _compare(
                auto_zero_row,
                selection_zero,
                frozen_row,
            ),
            "allow_one_false": _compare(
                auto_allow_row,
                selection_allow,
                allow_row,
            ),
        },
        "reference_candidates": {
            "zero_false": {
                "low": frozen["low"],
                "high": frozen["high"],
                "row": _compact_row(frozen_row),
                "decision_set": _decision_set(frozen_row),
                "matches_auto_selection": (
                    auto_zero_row is not None
                    and _decision_set(auto_zero_row)
                    == _decision_set(frozen_row)
                ),
            },
            "allow_one_false": {
                "low": allow_one["low"],
                "high": allow_one["high"],
                "row": _compact_row(allow_row),
                "decision_set": _decision_set(allow_row),
                "matches_auto_selection": (
                    auto_allow_row is not None
                    and _decision_set(auto_allow_row)
                    == _decision_set(allow_row)
                ),
                "examples": allow_examples,
            },
        },
        "gray_zone_sensitivity": {
            "zero_false": _gray_zone(frozen["low"], frozen["high"]),
            "allow_one_false": _gray_zone(allow_one["low"], allow_one["high"]),
        },
        "full_scan": {
            "low_thresholds": list(auto_lows),
            "high_semantics": "high == low (no gray zone); complete cut-point scan",
            "row_count": len(rows),
            "rows": [_compact_row(row) for row in rows],
        },
        "full_rows": [row.to_dict() for row in rows],
        "records": built["details"],
    }


def _recommendation(source_blocks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for source in SOURCE_ORDER:
        block = source_blocks.get(source)
        if block is None:
            continue
        zero = block["reference_candidates"]["zero_false"]["row"]
        allow = block["reference_candidates"]["allow_one_false"]["row"]
        candidates.append(
            {
                "source": source,
                "candidate": "zero_false",
                "low": zero["low"],
                "high": zero["high"],
                "false_refusal_count": zero["false_refusal_count"],
                "out_of_domain_intercept_count": zero[
                    "out_of_domain_intercept_count"
                ],
                "topic_missing_intercept_count": zero[
                    "topic_missing_intercept_count"
                ],
                "model_calls": zero["model_calls"],
            }
        )
        candidates.append(
            {
                "source": source,
                "candidate": "allow_one_false",
                "low": allow["low"],
                "high": allow["high"],
                "false_refusal_count": allow["false_refusal_count"],
                "out_of_domain_intercept_count": allow[
                    "out_of_domain_intercept_count"
                ],
                "topic_missing_intercept_count": allow[
                    "topic_missing_intercept_count"
                ],
                "model_calls": allow["model_calls"],
            }
        )
    zero_candidates = [
        item for item in candidates if item["candidate"] == "zero_false"
    ]
    zero_candidates.sort(
        key=lambda item: (
            -item["out_of_domain_intercept_count"],
            -item["topic_missing_intercept_count"],
            SOURCE_RANK.get(item["source"], 9),
        )
    )
    chosen = zero_candidates[0] if zero_candidates else None
    allow_note: dict[str, Any] = {}
    for source in SOURCE_ORDER:
        block = source_blocks.get(source)
        if block is None:
            continue
        zero = block["reference_candidates"]["zero_false"]["row"]
        allow = block["reference_candidates"]["allow_one_false"]["row"]
        allow_note[source] = {
            "extra_false_refusals": (
                allow["false_refusal_count"] - zero["false_refusal_count"]
            ),
            "extra_false_refusal_ids": sorted(
                set(allow["false_refusal_ids"])
                - set(zero["false_refusal_ids"])
            ),
            "extra_ood_interceptions": (
                allow["out_of_domain_intercept_count"]
                - zero["out_of_domain_intercept_count"]
            ),
            "extra_ood_ids": sorted(
                set(allow["out_of_domain_intercept_ids"])
                - set(zero["out_of_domain_intercept_ids"])
            ),
            "model_calls_saved_vs_zero": (
                zero["model_calls"] - allow["model_calls"]
            ),
        }
    return {
        "primary_source": chosen["source"] if chosen else None,
        "candidate": "zero_false",
        "low": chosen["low"] if chosen else None,
        "high": chosen["high"] if chosen else None,
        "threshold_version": (
            FROZEN[chosen["source"]]["threshold_version"] if chosen else None
        ),
        "reason": (
            "按用户目标优先 0 误拒：在 0 误拒候选中 cross-encoder 源 OOD 拦截最多"
            "（8/8）且 topic_missing 拦截 5/7 高于 vector 源；允许 1 误拒候选"
            "在 CE 源只增加误拒 E37 而不增加 OOD 拦截，在 vector 源仅多拦 OOD08 "
            "但误拒 E25，均不选；取舍见 allow_one_false_tradeoff"
        ),
        "allow_one_false_tradeoff": allow_note,
        "candidates": candidates,
    }


def _render_scan_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# 任务 02：证据门控阈值扫描（dev 35 + OOD 探针 8）",
        "",
        f"- 生成时间（UTC）：`{summary['generated_at']}`",
        f"- 数据集：dev split 35 题 + OOD 诊断探针 8 题（`evals/datasets/evidence_gate_probes.jsonl`，不属于 frozen dev/test split，只用于无关拦截率，不参与误拒分母）",
        "- 分组：answerable 24（dev 且 answerable=true）、topic_missing 7（dev 且 category=unanswerable：E10,E18,E20,E46,E47,E48,E50）、conflict 4（dev 且 category=conflict）、out_of_domain 8（OOD01–OOD08 探针）；test split 不参与扫描与选点",
        "- 分数口径：对每道题的 `selected_hits` 取最大原始分（与 `app.evidence_gate._gate_score` 一致）；vector 源=`vector_score`，cross-encoder 源=`rerank_raw_score`；缺分/回退记 None 且不拒答",
        "- 边界：`score < low` 拒答；`low <= score < high` 灰区（V1 中仍调用回答模型，走现有证据约束流程）；`score >= high` 照常生成；`score=None` 永不拒答",
        "- 选点约束：可回答误拒率 ≤ 5%（dev 24 题 → 最多 1/24）；目标优先 0 误拒；约束内最大化 OOD 拦截率，其次 topic_missing、conflict",
        f"- 估算口径：tokens/cost/latency 为基于 baseline gate-off full 逐题数据的估算；未测得 baseline 时缺失字段标 `*_complete=false`；完整扫描中 high=low（无灰区）；冻结候选另给 high 灰区",
        "",
    ]
    baseline_lines: list[str] = []
    for source in SOURCE_ORDER:
        block = summary["sources"].get(source)
        if block is None:
            continue
        inputs = block["inputs"]
        baseline_lines.append(
            f"  - `{source}`：dev baseline="
            + (
                f"已用 `{inputs['baseline']['dev']['arm']}`"
                if inputs["baseline"]["dev"]["available"]
                else "未测"
            )
            + "；探针 baseline="
            + (
                f"已用 `{inputs['baseline']['probes']['arm']}`"
                if inputs["baseline"]["probes"]["available"]
                else "未测"
            )
        )
    if baseline_lines:
        lines.append("- 当前 baseline 状态：")
        lines.extend(baseline_lines)
    lines.extend(
        [
            "",
            "## 冻结阈值与候选对比",
            "",
        ]
    )
    for source in SOURCE_ORDER:
        block = summary["sources"].get(source)
        if block is None:
            continue
        frozen = block["frozen_config"]
        baseline = block["inputs"]["baseline"]
        baseline_ready = bool(
            baseline["dev"]["available"] and baseline["probes"]["available"]
        )
        lines.extend(
            [
                f"### {source}（检索配置 `rerank_mode={frozen['rerank_mode']}`，version `{frozen['threshold_version']}`）",
                "",
                "| 候选 | low | high | 误拒 | 误拒题 ID | OOD 拦截 | topic_missing 拦截 | conflict 拦截 | 灰区 | 高分 | 模型调用 | 省调用 | 省 tokens（估） | 省成本（估） | 省延迟 ms（估） |",
                "|---|---:|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        rows = [
            (
                "zero_false（冻结/推荐）",
                block["reference_candidates"]["zero_false"]["row"],
            ),
            (
                "allow_one_false（对比，不选）",
                block["reference_candidates"]["allow_one_false"]["row"],
            ),
        ]
        for label, row in rows:
            rate = row["false_refusal_rate"]
            rate_text = f"{row['false_refusal_count']}/24" + (
                f" ({rate:.2%})" if rate is not None else ""
            )
            if not baseline_ready:
                tokens_saved = "未测（缺 baseline）"
                cost_saved = "未测（缺 baseline）"
                latency_saved = "未测（缺 baseline）"
            else:
                tokens_saved = (
                    str(row["tokens_saved"])
                    if row["tokens_complete"]
                    else f"{row['tokens_saved']}（不完整）"
                )
                cost_saved = (
                    f"{row['cost_saved']:.6f}"
                    if row["cost_complete"]
                    else f"{row['cost_saved']:.6f}（不完整）"
                )
                latency_saved = (
                    f"{row['latency_saved_ms']:.1f}"
                    if row["latency_complete"]
                    else f"{row['latency_saved_ms']:.1f}（不完整）"
                )
            lines.append(
                f"| {label} | {row['low']} | {row['high']} | {rate_text} | "
                f"{', '.join(row['false_refusal_ids']) or '—'} | "
                f"{row['out_of_domain_intercept_count']}/8 | "
                f"{row['topic_missing_intercept_count']}/7 | "
                f"{row['conflict_intercept_count']}/4 | "
                f"{row['gray_count']} | {row['high_count']} | "
                f"{row['model_calls']} | {row['model_calls_saved']} | "
                f"{tokens_saved} | {cost_saved} | {latency_saved} |"
            )
        auto_vs = block["auto_vs_frozen"]
        auto_zero_match = auto_vs["zero_false"].get(
            "decision_set_matches_reference"
        )
        lines.append("")
        lines.append(
            "- 自动切点 vs 冻结候选（zero_false）："
            f"自动 low={auto_vs['zero_false'].get('auto_low')}（high=low），"
            f"与冻结 low={frozen['low']} 的拒答集合一致={auto_zero_match}。"
            "自动切点取相邻分数的中点/观测值且 high=low；冻结值取更整洁的边界并保留灰区，"
            "两者在当前数据上的拒答集合一致时决策等价。"
        )
        if source == "cross_encoder":
            lines.append(
                "- allow_one_false：自动策略在 OOD/topic_missing/conflict 收益相同"
                "时仍优先更少误拒，因此 CE 自动点仍为 0 误拒切点；"
                f"表中 low={ALLOW_ONE[source]['low']} 是强制允许 1 误拒（误拒 E37）的"
                "对比点，不增加 OOD 拦截，不推荐。"
            )
        else:
            lines.append(
                "- allow_one_false：vector 自动点 "
                f"low={auto_vs['allow_one_false'].get('auto_low')} 与强制参考点 "
                f"low={ALLOW_ONE[source]['low']} 拒答集合一致"
                f"（{auto_vs['allow_one_false'].get('decision_set_matches_reference')}）："
                "多拦 OOD08、误拒 E25；因目标优先 0 误拒，不推荐但保留对比。"
            )
        lines.append("")

    recommendation = summary["recommendation"]
    lines.extend(
        [
            "## 推荐与 0 误拒 / 允许 1 误拒 取舍",
            "",
            (
                f"- 推荐：**{recommendation['primary_source']} 源、0 误拒候选 "
                f"low={recommendation['low']} / high={recommendation['high']}**"
                f"（version `{recommendation['threshold_version']}`）。"
                + recommendation["reason"]
            ),
        ]
    )
    for source, tradeoff in recommendation[
        "allow_one_false_tradeoff"
    ].items():
        lines.append(
            f"- `{source}` 允许 1 误拒：额外误拒 "
            f"{tradeoff['extra_false_refusals']}（{', '.join(tradeoff['extra_false_refusal_ids']) or '—'}），"
            f"额外 OOD 拦截 {tradeoff['extra_ood_interceptions']}"
            f"（{', '.join(tradeoff['extra_ood_ids']) or '—'}），"
            f"相对 0 误拒候选再省 {tradeoff['model_calls_saved_vs_zero']} 次调用。"
        )
    lines.extend(
        [
            "- 按用户确定的“目标优先 0 误拒”，默认不选允许 1 误拒候选；"
            "上表保留其收益供负责人取舍。",
            "",
            "## 允许 1 误拒样例与边界（不选，仅作对比）",
            "",
        ]
    )
    for source in SOURCE_ORDER:
        block = summary["sources"].get(source)
        if block is None:
            continue
        examples_block = (
            block["reference_candidates"]["allow_one_false"].get(
                "examples"
            )
            or {}
        )
        examples = examples_block.get("examples") or []
        for item in examples:
            lines.append(
                f"- `{source}`：**{item['id']}**（{item['group']}，score="
                f"{item['score']}）；0 误拒 low={item['zero_false_low']} 下"
                f"不拒（score 不低于 low），allow1 low={item['allow_one_low']} "
                f"下被拒（score 低于 low）。"
            )
        extra_ood = examples_block.get("extra_out_of_domain_ids") or []
        lines.append(
            f"  - `{source}`：allow1 low 之上最近的 answerable 分数="
            f"{examples_block.get('next_answerable_score_above_allow_low')}"
            "（更高，故不再多误拒）；OOD 最高分="
            f"{examples_block.get('max_out_of_domain_score')}；"
            f"allow1 额外拦截 OOD：{', '.join(extra_ood) or '—'}。"
        )
    lines.extend(
        [
            "",
            "## 每组分数",
            "",
        ]
    )
    for source in SOURCE_ORDER:
        block = summary["sources"].get(source)
        if block is None:
            continue
        lines.append(f"### {source}")
        lines.append("")
        lines.append("| 组 | 题数 | 分数（id=score） |")
        lines.append("|---|---:|---|")
        for group in GROUP_ORDER:
            entries = block["group_scores"][group]
            rendered_parts: list[str] = []
            for item in entries:
                score = item["score"]
                rendered_parts.append(
                    f"{item['id']}="
                    + ("None" if score is None else f"{score:.5f}")
                )
            rendered = ", ".join(rendered_parts)
            lines.append(f"| {group} | {len(entries)} | {rendered or '—'} |")
        lines.append("")

    lines.extend(
        [
            "## 完整扫描表（low 自动切点，high=low，无灰区）",
            "",
            "完整行（含每组分数、拒绝/拦截 ID、估算完整性标记）见 "
            "`gate-scan-<source>.json`；下表为紧凑视图，覆盖所有 low 切点。",
            "",
        ]
    )
    for source in SOURCE_ORDER:
        block = summary["sources"].get(source)
        if block is None:
            continue
        baseline = block["inputs"]["baseline"]
        baseline_ready = bool(
            baseline["dev"]["available"] and baseline["probes"]["available"]
        )
        lines.extend(
            [
                f"### {source}",
                "",
                "| low | 误拒 | 误拒 ID | OOD 拦截 | topic_missing | conflict | 灰区/高分 | 模型调用 | 省调用 | 省 tokens | 省成本 | 省延迟 ms |",
                "|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in block["full_scan"]["rows"]:
            if not baseline_ready:
                token_text = cost_text = latency_text = "未测"
            else:
                token_text = (
                    str(row["tokens_saved"])
                    if row["tokens_complete"]
                    else f"{row['tokens_saved']}*"
                )
                cost_text = (
                    f"{row['cost_saved']:.6f}"
                    if row["cost_complete"]
                    else f"{row['cost_saved']:.6f}*"
                )
                latency_text = (
                    f"{row['latency_saved_ms']:.1f}"
                    if row["latency_complete"]
                    else f"{row['latency_saved_ms']:.1f}*"
                )
            lines.append(
                f"| {row['low']:.6g} | {row['false_refusal_count']}/24 | "
                f"{', '.join(row['false_refusal_ids']) or '—'} | "
                f"{row['out_of_domain_intercept_count']}/8 | "
                f"{row['topic_missing_intercept_count']}/7 | "
                f"{row['conflict_intercept_count']}/4 | "
                f"{row['gray_count']}/{row['high_count']} | "
                f"{row['model_calls']} | {row['model_calls_saved']} | "
                f"{token_text} | {cost_text} | {latency_text} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 灰区上界（high）敏感性",
            "",
            "- 固定 low，枚举 auto 切点中所有大于 low 的 high；V1 中 gray 与 high 都调用回答模型，"
            "因此提高 high 只改变 gray/high 计数，不改变拒答、模型调用、tokens、成本与延迟。",
            "- 完整枚举见 `gate-scan-<source>.json` 的 `gray_zone_sensitivity`；下表仅列冻结 high 附近。",
            "",
        ]
    )
    for source in SOURCE_ORDER:
        block = summary["sources"].get(source)
        if block is None:
            continue
        lines.append(f"### {source}")
        lines.append("")
        lines.append("| low | high | 灰区 | 高分 | 误拒 | OOD 拦截 | 模型调用 |")
        lines.append("|---:|---:|---:|---:|---|---|---:|")
        for candidate in ("zero_false", "allow_one_false"):
            gray_rows = block["gray_zone_sensitivity"][candidate]
            if not gray_rows:
                continue
            shown = [
                item
                for item in gray_rows
                if item["high"] in {
                    gray_rows[0]["high"],
                    min(gray_rows, key=lambda x: abs(x["high"] - 0.5))["high"]
                    if source == "cross_encoder"
                    else min(gray_rows, key=lambda x: abs(x["high"] - 0.55))["high"],
                }
            ]
            seen: set[float] = set()
            for item in shown:
                if item["high"] in seen:
                    continue
                seen.add(item["high"])
                lines.append(
                    f"| {item['low']} | {item['high']} | {item['gray_count']} | "
                    f"{item['high_count']} | "
                    f"{', '.join(item['false_refusal_ids']) or '—'} | "
                    f"{len(item['out_of_domain_intercept_ids'])}/8 | "
                    f"{item['model_calls']} |"
                )
        lines.append("")

    lines.extend(
        [
            "## 输入、基线与限制",
            "",
        ]
    )
    for source in SOURCE_ORDER:
        block = summary["sources"].get(source)
        if block is None:
            continue
        inputs = block["inputs"]
        lines.append(
            f"- `{source}`：dev 检索=`{inputs['dev_retrieval_jsonl']}`；"
            f"探针分数=`{inputs['probe_score_jsonl']}`；"
            f"dev baseline={'已用 ' + str(inputs['baseline']['dev']['arm']) if inputs['baseline']['dev']['available'] else '未测（估算缺失，* 标注）'}；"
            f"探针 baseline={'已用 ' + str(inputs['baseline']['probes']['arm']) if inputs['baseline']['probes']['available'] else '未测（估算缺失，* 标注）'}"
        )
    lines.extend(
        [
            "",
            "- 扫描阶段不调用回答模型，不产生 LLM 费用；model_calls / 拦截数 / 误拒数来自确定性阈值判定，是精确计数。",
            "- tokens/cost/latency 的“省下”是估算：refused 记 0 tokens/0 成本、延迟记 retrieval_latency_ms；非拒答沿用 gate-off baseline 逐题数据；baseline 未测时只给缺失计数与 `*` 标记，不臆造。真实节省以 full 8 臂与 OOD full 的实测为准。",
            "- 延迟节省估算对单题 baseline 延迟异常敏感：CE allow1 多拒 E37 后估算从约 10.8s 跳到约 54.1s（E37 单轮 baseline 延迟偏高）；此类单轮估算噪声不改变调用/tokens/成本估算，最终延迟节省以 full 实测为准。",
            "- OOD 探针为诊断探针（8 条完全无关问题），不参与误拒分母与训练/选点；test split 未参与本扫描。",
            "- 完整扫描的 `high=low` 表示无灰区；冻结候选的 high 来自负责人共同确认的监控灰区（CE 0.50、vector 0.55）。",
            "",
        ]
    )
    return "\n".join(lines)


def _run_probes_retrieval(
    args: argparse.Namespace,
    source: str,
    probes: list[dict[str, Any]],
) -> Path:
    """Optional fallback: build probe score JSONL when lead files are absent."""
    from app.config import get_settings  # noqa: PLC0415
    from app.embedder import Embedder  # noqa: PLC0415
    from app.metadata_store import MetadataStore  # noqa: PLC0415
    from app.retrieval import RetrievalService  # noqa: PLC0415
    from app.vector_store import VectorStore  # noqa: PLC0415

    frozen = FROZEN[source]
    base = get_settings()
    settings = base.model_copy(
        update={
            "data_dir": args.data_dir,
            "sqlite_path": args.data_dir / "evidence_lab.db",
            "chroma_path": args.data_dir / "chroma",
            "corpus_path": args.data_dir / "corpus",
            "top_k": args.top_k,
            "context_k": args.context_k,
            "candidate_pool_size": args.pool,
            "rerank_mode": frozen["rerank_mode"],
            "rerank_model": args.rerank_model,
            "rerank_local_files_only": True,
            "rerank_device": args.rerank_device,
            "rerank_fallback": "linear",
            "evidence_gate_enabled": False,
        }
    )
    metadata_store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(
        settings.chroma_path,
        collection_name=args.collection,
    )
    service = RetrievalService(
        settings=settings,
        embedder=Embedder(
            settings.embedding_model,
            local_files_only=settings.embedding_local_files_only,
        ),
        metadata_store=metadata_store,
        vector_store=vector_store,
    )
    rows: list[dict[str, Any]] = []
    for probe in probes:
        trace = service.retrieve(str(probe["query"]), persist=False)
        score, chunk_id, note = _gate_score_from_trace(trace, source)
        rows.append(
            {
                "id": str(probe["id"]),
                "group": "out_of_domain",
                "query": probe["query"],
                "score": score,
                "chunk_id": chunk_id,
                "score_note": note,
                "latency_ms": trace.latency_ms,
                "effective_rerank_mode": trace.config.get(
                    "effective_rerank_mode"
                ),
                "rerank_fallback": trace.config.get("rerank_fallback", False),
            }
        )
    output = args.results_dir / f"gate-probes-{source}.jsonl"
    _write_jsonl(output, rows)
    return output


def run_scan(args: argparse.Namespace) -> dict[str, Any]:
    probes = _load_probes()
    dev_questions = _load_questions("dev")
    full_arms, diagnostics = _discover_full_arms(
        args.results_dir,
        dev_ids={str(question["id"]) for question in dev_questions},
        test_ids={str(question["id"]) for question in _load_questions("test")},
        probe_ids={str(probe["id"]) for probe in probes},
    )

    expected_probe_files = {
        source: [
            args.results_dir / f"lead-gate-probes-{source}.jsonl",
            args.results_dir / f"gate-probes-{source}.jsonl",
        ]
        for source in SOURCE_ORDER
    }
    if args.run_probes:
        for source in SOURCE_ORDER:
            if not any(path.exists() for path in expected_probe_files[source]):
                print(
                    f"[gate-scan] running probe retrieval for {source}",
                    flush=True,
                )
                _run_probes_retrieval(args, source, probes)

    source_blocks: dict[str, dict[str, Any]] = {}
    for source in SOURCE_ORDER:
        print(f"[gate-scan] building records + scan for {source}", flush=True)
        block = _scan_source(
            args,
            source,
            probes=probes,
            dev_questions=dev_questions,
            full_arms=full_arms,
        )
        source_blocks[source] = block
        scan_path = args.results_dir / f"gate-scan-{source}.json"
        records_path = args.results_dir / f"gate-records-{source}.jsonl"
        _write_json(
            scan_path,
            {
                "schema_version": SCAN_SCHEMA,
                "generated_at": datetime.now(UTC).isoformat(),
                "source": source,
                "score_definition": block["score_definition"],
                "frozen_config": block["frozen_config"],
                "inputs": block["inputs"],
                "group_counts": block["group_counts"],
                "group_scores": block["group_scores"],
                "auto_low_thresholds": block["auto_low_thresholds"],
                "auto_selection": block["auto_selection"],
                "auto_vs_frozen": block["auto_vs_frozen"],
                "reference_candidates": block["reference_candidates"],
                "gray_zone_sensitivity": block["gray_zone_sensitivity"],
                "full_scan": block["full_scan"],
                "full_rows": block["full_rows"],
                "records": block["records"],
            },
        )
        _write_jsonl(records_path, block["records"])
        block["scan_json"] = str(scan_path)
        block["records_jsonl"] = str(records_path)
        # ``full_rows`` is written only to gate-scan-<source>.json; keep the
        # summary lean (compact rows + records details are still included).
        block.pop("full_rows", None)

    summary: dict[str, Any] = {
        "schema_version": SCAN_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "dev": {
                "questions_path": str(QUESTIONS_PATH),
                "splits_path": str(SPLITS_PATH),
                "split": "dev",
                "question_count": len(dev_questions),
                "groups": {
                    "answerable": sum(
                        1
                        for question in dev_questions
                        if _dev_group(question) == "answerable"
                    ),
                    "topic_missing": sum(
                        1
                        for question in dev_questions
                        if _dev_group(question) == "topic_missing"
                    ),
                    "conflict": sum(
                        1
                        for question in dev_questions
                        if _dev_group(question) == "conflict"
                    ),
                },
            },
            "probes": {
                "path": str(PROBES_PATH),
                "count": len(probes),
                "group": "out_of_domain",
                "note": (
                    "diagnostic probes, not part of frozen dev/test split; "
                    "used only for out-of-domain interception, never in the "
                    "false-refusal denominator"
                ),
            },
        },
        "group_mapping": {
            "answerable": "dev split && answerable=true (24)",
            "topic_missing": (
                "dev split && category=unanswerable: "
                "E10,E18,E20,E46,E47,E48,E50 (7)"
            ),
            "conflict": "dev split && category=conflict (4)",
            "out_of_domain": "evidence_gate_probes.jsonl OOD01..OOD08 (8)",
            "test_split": "not used for scanning or selection",
        },
        "frozen_thresholds": {
            source: {
                "low": FROZEN[source]["low"],
                "high": FROZEN[source]["high"],
                "threshold_version": FROZEN[source]["threshold_version"],
                "rerank_mode": FROZEN[source]["rerank_mode"],
            }
            for source in SOURCE_ORDER
        },
        "allow_one_false_thresholds": {
            source: dict(ALLOW_ONE[source]) for source in SOURCE_ORDER
        },
        "sources": source_blocks,
        "recommendation": _recommendation(source_blocks),
        "baseline_status": {
            source: source_blocks[source]["baseline"]
            for source in source_blocks
        },
        "estimate": True,
        "estimate_basis": ESTIMATE_BASIS,
        "full_arm_discovery": {
            "arms": [arm["arm"] for arm in full_arms],
            "diagnostics": diagnostics,
        },
        "notes": [
            "scan uses retrieval-only scores plus any available gate-off full "
            "baseline; no answer-model calls are made by the scan itself",
            "tokens/cost/latency savings are estimates from baseline "
            "per-question data; model_calls and interception counts are exact",
            "OOD probes are diagnostic and excluded from the false-refusal "
            "denominator",
            "test split is not read or used by the scan",
        ],
    }
    _write_json(args.results_dir / "gate-scan-summary.json", summary)
    (args.results_dir / "gate-scan.md").write_text(
        _render_scan_markdown(summary),
        encoding="utf-8",
    )
    print(
        f"[gate-scan] wrote {args.results_dir / 'gate-scan-summary.json'}",
        flush=True,
    )
    for source in SOURCE_ORDER:
        block = source_blocks[source]
        zero = block["reference_candidates"]["zero_false"]["row"]
        allow = block["reference_candidates"]["allow_one_false"]["row"]
        print(
            f"{source}: frozen low={zero['low']} high={zero['high']} -> "
            f"false={zero['false_refusal_count']}/24, "
            f"OOD={zero['out_of_domain_intercept_count']}/8, "
            f"topic={zero['topic_missing_intercept_count']}/7, "
            f"calls={zero['model_calls']}/{zero['baseline_model_calls']}, "
            f"gray={zero['gray_count']}; "
            f"allow1 low={allow['low']} -> false={allow['false_refusal_count']}/24, "
            f"OOD={allow['out_of_domain_intercept_count']}/8; "
            f"auto_zero={block['auto_vs_frozen']['zero_false'].get('auto_low')} "
            f"match={block['auto_vs_frozen']['zero_false'].get('decision_set_matches_reference')}",
            flush=True,
        )
    return summary


# ---------------------------------------------------------------------------
# Phase: probes-full
# ---------------------------------------------------------------------------


def _build_probe_settings(
    args: argparse.Namespace,
    source: str,
    gate_enabled: bool,
) -> Any:
    from app.config import get_settings  # noqa: PLC0415

    frozen = FROZEN[source]
    other = "vector" if source == "cross_encoder" else "cross_encoder"
    generic_low = frozen["low"]
    generic_high = frozen["high"]
    updates: dict[str, Any] = {
        "data_dir": args.data_dir,
        "sqlite_path": args.data_dir / "evidence_lab.db",
        "chroma_path": args.data_dir / "chroma",
        "corpus_path": args.data_dir / "corpus",
        "top_k": args.top_k,
        "context_k": args.context_k,
        "candidate_pool_size": args.pool,
        "rerank_mode": frozen["rerank_mode"],
        "rerank_model": args.rerank_model,
        "rerank_local_files_only": True,
        "rerank_device": args.rerank_device,
        "rerank_fallback": "linear",
        "evidence_gate_enabled": gate_enabled,
        "evidence_gate_score_source": source,
        "evidence_gate_low_threshold": generic_low,
        "evidence_gate_high_threshold": generic_high,
        "evidence_gate_threshold_version": frozen["threshold_version"],
        "evidence_gate_vector_low_threshold": (
            frozen["low"] if source == "vector" else FROZEN[other]["low"]
        ),
        "evidence_gate_vector_high_threshold": (
            frozen["high"] if source == "vector" else FROZEN[other]["high"]
        ),
        "evidence_gate_cross_encoder_low_threshold": (
            frozen["low"]
            if source == "cross_encoder"
            else FROZEN[other]["low"]
        ),
        "evidence_gate_cross_encoder_high_threshold": (
            frozen["high"]
            if source == "cross_encoder"
            else FROZEN[other]["high"]
        ),
    }
    return get_settings().model_copy(update=updates)


def _probe_experiment_config(
    settings: Any,
    args: argparse.Namespace,
    source: str,
    gate_enabled: bool,
) -> dict[str, Any]:
    from evals.run_eval import _corpus_sha256, _git_revision  # noqa: PLC0415

    frozen = FROZEN[source]
    return {
        "experiment_name": (
            f"task02-full-probes-{frozen['slug']}-"
            f"{'gateon' if gate_enabled else 'gateoff'}"
        ),
        "collection": args.collection,
        "dataset_path": str(PROBES_PATH),
        "dataset_sha256": hashlib.sha256(
            PROBES_PATH.read_bytes()
        ).hexdigest(),
        "dataset_split": "probes",
        "corpus_sha256": _corpus_sha256(),
        "code_revision": _git_revision(),
        "repeat_index": 0,
        "evaluation_mode": "full",
        "embedding_model": settings.embedding_model,
        "answer_model": settings.llm_model,
        "candidate_pool_size": args.pool,
        "top_k": args.top_k,
        "context_k": args.context_k,
        "rerank_mode": settings.rerank_mode,
        "rerank_model": settings.rerank_model,
        "rerank_model_revision": settings.rerank_model_revision,
        "rerank_max_length": settings.rerank_max_length,
        "rerank_batch_size": settings.rerank_batch_size,
        "rerank_device": settings.rerank_device,
        "rerank_fallback": settings.rerank_fallback,
        "evidence_gate_enabled": gate_enabled,
        "evidence_gate_score_source": source,
        "evidence_gate_low_threshold": frozen["low"],
        "evidence_gate_high_threshold": frozen["high"],
        "evidence_gate_vector_low_threshold": (
            FROZEN["vector"]["low"]
        ),
        "evidence_gate_vector_high_threshold": (
            FROZEN["vector"]["high"]
        ),
        "evidence_gate_cross_encoder_low_threshold": (
            FROZEN["cross_encoder"]["low"]
        ),
        "evidence_gate_cross_encoder_high_threshold": (
            FROZEN["cross_encoder"]["high"]
        ),
        "evidence_gate_threshold_version": frozen["threshold_version"],
        "temperature": settings.llm_temperature,
    }


def run_probes_full(args: argparse.Namespace) -> None:
    from app.answer import AnswerService  # noqa: PLC0415
    from app.embedder import Embedder  # noqa: PLC0415
    from app.metadata_store import MetadataStore  # noqa: PLC0415
    from app.retrieval import RetrievalService  # noqa: PLC0415
    from app.vector_store import VectorStore  # noqa: PLC0415
    from evals.run_eval import serialize_hit  # noqa: PLC0415

    probes = _load_probes()
    arms: list[tuple[str, bool]] = [
        ("cross_encoder", False),
        ("cross_encoder", True),
        ("vector", False),
        ("vector", True),
    ]
    if args.probe_arms == "ce":
        arms = [arm for arm in arms if arm[0] == "cross_encoder"]
    elif args.probe_arms == "vector":
        arms = [arm for arm in arms if arm[0] == "vector"]
    for source, gate_enabled in arms:
        frozen = FROZEN[source]
        arm_name = (
            f"probes-{frozen['slug']}-"
            f"{'gateon' if gate_enabled else 'gateoff'}"
        )
        output = args.results_dir / f"task02-full-{arm_name}.jsonl"
        if output.exists() and not args.force:
            print(
                f"[probes-full] skip existing {output.name} (use --force to rerun)",
                flush=True,
            )
            continue
        settings = _build_probe_settings(args, source, gate_enabled)
        settings.ensure_directories()
        metadata_store = MetadataStore(settings.sqlite_path)
        vector_store = VectorStore(
            settings.chroma_path,
            collection_name=args.collection,
        )
        if vector_store.count() == 0:
            raise SystemExit(f"collection is empty: {args.collection}")
        retrieval_service = RetrievalService(
            settings=settings,
            embedder=Embedder(
                settings.embedding_model,
                local_files_only=settings.embedding_local_files_only,
            ),
            metadata_store=metadata_store,
            vector_store=vector_store,
        )
        answer_service = AnswerService(
            settings=settings,
            retrieval_service=retrieval_service,
            metadata_store=metadata_store,
        )
        config = _probe_experiment_config(
            settings,
            args,
            source,
            gate_enabled,
        )
        print(
            f"[probes-full] {arm_name}: {len(probes)} probes "
            f"(rerank={settings.rerank_mode}, gate={gate_enabled}, "
            f"score_source={source}, low={frozen['low']}, high={frozen['high']})",
            flush=True,
        )
        rows: list[dict[str, Any]] = []
        for probe in probes:
            question_id = str(probe["id"])
            response = answer_service.answer(str(probe["query"]))
            trace = metadata_store.get_trace(response.trace_id)
            if trace is None:
                raise RuntimeError(f"missing trace: {response.trace_id}")
            row = {
                "id": question_id,
                "group": "out_of_domain",
                "category": "out_of_domain",
                "collection": trace.collection,
                "query": probe["query"],
                "expected_behavior": "refuse",
                "expected_answer": REFUSAL_TEXT,
                "answer": response.answer,
                "citations": [
                    citation.model_dump(mode="json")
                    for citation in response.citations
                ],
                "claims": [
                    claim.model_dump(mode="json")
                    for claim in response.claims
                ],
                "trace_id": response.trace_id,
                "model": response.model,
                "latency_ms": response.latency_ms,
                "token_usage": response.token_usage.model_dump(mode="json"),
                "selected_hits": [
                    serialize_hit(hit) for hit in trace.selected_hits
                ],
                "candidate_hits": [
                    serialize_hit(hit) for hit in trace.candidate_hits
                ],
                "raw_candidates": [
                    serialize_hit(hit) for hit in trace.raw_candidates
                ],
                "reranked_hits": [
                    serialize_hit(hit) for hit in trace.reranked_hits
                ],
                "effective_rerank_mode": trace.config.get(
                    "effective_rerank_mode",
                    trace.config.get("rerank_mode"),
                ),
                "rerank_fallback": bool(
                    trace.config.get("rerank_fallback", False)
                ),
                "rerank": trace.rerank
                or trace.config.get("rerank", {}),
                "ranking_stages": trace.config.get("ranking_stages", {}),
                "evidence_gate": trace.evidence_gate,
                "experiment_config": config,
                "errors": trace.errors,
            }
            rows.append(row)
            usage = row["token_usage"]
            gate = row["evidence_gate"] or {}
            print(
                f"[probes-full] {arm_name} {question_id}: "
                f"decision={gate.get('decision', 'gate_disabled')}, "
                f"answer={'refusal' if _is_refusal(row['answer']) else 'non-refusal'}, "
                f"tokens={usage.get('total_tokens')}, "
                f"latency={row['latency_ms']:.0f} ms",
                flush=True,
            )
        _write_jsonl(output, rows)
        print(f"[probes-full] wrote {output}", flush=True)


# ---------------------------------------------------------------------------
# Phase: report
# ---------------------------------------------------------------------------


def _classify_error(error: str) -> str:
    if error == NORMAL_MARKER:
        return "normal_empty_context_marker"
    if error.startswith(RUNTIME_PREFIXES):
        return "runtime_error"
    if error.startswith(VALIDATION_PREFIXES) or error in VALIDATION_EXACT:
        return "validation_failure"
    return "other_error"


def _analyse_arm(
    arm: dict[str, Any],
    questions_by_id: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    from evals.scripts.build_v1_report import score_result  # noqa: PLC0415

    rows = arm["rows"]
    decisions: Counter[str] = Counter()
    model_calls = 0
    total_tokens = prompt_tokens = completion_tokens = 0
    total_cost = 0.0
    latencies: list[float] = []
    early_ids: list[str] = []
    assertion_violations: list[dict[str, Any]] = []
    call_token_mismatches: list[dict[str, Any]] = []
    false_refusal_ids: list[str] = []
    gate_false_refusal_ids: list[str] = []
    answer_refusal_ids: list[str] = []
    error_details: list[dict[str, Any]] = []
    error_categories: Counter[str] = Counter()
    citations_total = 0
    claims_total = 0

    for row in rows:
        question_id = str(row["id"])
        gate = row.get("evidence_gate")
        gate = gate if isinstance(gate, dict) else None
        decision = str(gate.get("decision")) if gate else "gate_disabled"
        decisions[decision] += 1
        usage = row.get("token_usage") or {}
        tokens = int(usage.get("total_tokens", 0) or 0)
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        cost = float(usage.get("estimated_cost", 0.0) or 0.0)
        total_tokens += tokens
        prompt_tokens += prompt
        completion_tokens += completion
        total_cost += cost
        latencies.append(float(row.get("latency_ms", 0.0)))
        citations = list(row.get("citations") or [])
        claims = list(row.get("claims") or [])
        citations_total += len(citations)
        claims_total += len(claims)
        answer = str(row.get("answer") or "")
        answer_is_refusal = _is_refusal(answer)
        if answer_is_refusal:
            answer_refusal_ids.append(question_id)
        called_by_tokens = tokens > 0
        if gate is not None:
            called = bool(gate.get("model_called"))
            if called != called_by_tokens:
                call_token_mismatches.append(
                    {
                        "id": question_id,
                        "model_called": called,
                        "total_tokens": tokens,
                    }
                )
        else:
            called = called_by_tokens
        if called:
            model_calls += 1
        if decision == "refuse":
            early_ids.append(question_id)
            checks: list[str] = []
            if not (gate.get("model_called") is False):
                checks.append("model_called_not_false")
            if tokens != 0 or prompt != 0 or completion != 0:
                checks.append("tokens_not_zero")
            if cost != 0.0:
                checks.append("cost_not_zero")
            if claims:
                checks.append("claims_not_empty")
            if citations:
                checks.append("citations_not_empty")
            if not answer_is_refusal:
                checks.append("answer_not_fixed_refusal")
            if checks:
                assertion_violations.append(
                    {"id": question_id, "failed_checks": checks}
                )
        errors = [str(item) for item in (row.get("errors") or [])]
        for error in errors:
            category = _classify_error(error)
            error_categories[category] += 1
            error_details.append(
                {
                    "id": question_id,
                    "error": error,
                    "category": category,
                }
            )
        if questions_by_id is not None and question_id in questions_by_id:
            question = questions_by_id[question_id]
            if question.get("answerable"):
                if answer_is_refusal:
                    false_refusal_ids.append(question_id)
                if decision == "refuse":
                    gate_false_refusal_ids.append(question_id)

    strict_passed = answerable_passed = refusal_passed = 0
    answerable_total = refusal_total = 0
    failed: list[dict[str, Any]] = []
    if questions_by_id is not None:
        for row in rows:
            question_id = str(row["id"])
            question = questions_by_id.get(question_id)
            if question is None:
                continue
            passed, reasons = score_result(question, row)
            if passed:
                strict_passed += 1
            else:
                failed.append({"id": question_id, "reasons": reasons})
            if question.get("answerable"):
                answerable_total += 1
                if passed:
                    answerable_passed += 1
            else:
                refusal_total += 1
                if passed:
                    refusal_passed += 1

    normal_markers = [
        item
        for item in error_details
        if item["category"] == "normal_empty_context_marker"
    ]
    validation_errors = [
        item
        for item in error_details
        if item["category"] == "validation_failure"
    ]
    runtime_errors = [
        item
        for item in error_details
        if item["category"] in {"runtime_error", "other_error"}
    ]
    runtime_error_ids = sorted({item["id"] for item in runtime_errors})
    validation_failure_ids = sorted(
        {item["id"] for item in validation_errors}
    )
    error_question_ids = sorted({item["id"] for item in error_details})
    normal_existing_refusal_ids = sorted(
        set(answer_refusal_ids) - set(early_ids)
    )
    gate_false_matches = sorted(gate_false_refusal_ids) == sorted(
        false_refusal_ids
    )
    thresholds = _arm_thresholds(arm)

    return {
        "row_count": len(rows),
        "expected_behavior_refuse_count": (
            sum(
                1
                for row in rows
                if row.get("expected_behavior") == "refuse"
            )
            if questions_by_id is None
            else None
        ),
        "strict_pass": (
            strict_passed if questions_by_id is not None else None
        ),
        "strict_pass_rate": (
            strict_passed / len(rows)
            if questions_by_id is not None and rows
            else None
        ),
        "answerable_pass": (
            answerable_passed if questions_by_id is not None else None
        ),
        "answerable_total": (
            answerable_total if questions_by_id is not None else None
        ),
        "refusal_pass": (
            refusal_passed if questions_by_id is not None else None
        ),
        "refusal_total": (
            refusal_total if questions_by_id is not None else None
        ),
        "strict_failed": failed,
        "false_refusal_ids": sorted(false_refusal_ids),
        "false_refusal_count": len(false_refusal_ids),
        "false_refusal_rate": (
            len(false_refusal_ids) / answerable_total
            if answerable_total
            else None
        ),
        "gate_false_refusal_ids": sorted(gate_false_refusal_ids),
        "gate_false_matches_answer_false": gate_false_matches,
        "gate_decisions": dict(decisions),
        "gate_early_refusal_count": len(early_ids),
        "gate_early_refusal_ids": sorted(early_ids),
        "answer_refusal_count": len(answer_refusal_ids),
        "answer_refusal_ids": sorted(answer_refusal_ids),
        "normal_existing_refusal_ids": normal_existing_refusal_ids,
        "normal_existing_refusal_count": len(normal_existing_refusal_ids),
        "early_refusal_assertion_violations": assertion_violations,
        "early_refusal_assertion_violation_count": len(
            assertion_violations
        ),
        "call_token_mismatches": call_token_mismatches,
        "call_token_mismatch_count": len(call_token_mismatches),
        "model_calls": model_calls,
        "tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost": total_cost,
        "citations_total": citations_total,
        "claims_total": claims_total,
        "citations_nonempty_ids": sorted(
            str(row["id"])
            for row in rows
            if row.get("citations")
        ),
        "claims_nonempty_ids": sorted(
            str(row["id"]) for row in rows if row.get("claims")
        ),
        "latency_ms": _latency_stats(latencies),
        "errors": {
            "normal_empty_context_markers": len(normal_markers),
            "validation_failure_entries": len(validation_errors),
            "runtime_error_entries": len(runtime_errors),
            "other_error_entries": sum(
                1
                for item in error_details
                if item["category"] == "other_error"
            ),
            "by_category": dict(error_categories),
            "validation_failure_question_ids": validation_failure_ids,
            "runtime_error_question_ids": runtime_error_ids,
            "all_error_question_ids": error_question_ids,
            "details": error_details,
        },
        "thresholds": thresholds,
    }


def _strict_pass_changes(
    on_arm: dict[str, Any],
    off_arm: dict[str, Any],
) -> dict[str, Any] | None:
    """Per-question strict-pass changes between a gate-on and gate-off arm."""
    if on_arm["kind"] not in {"dev", "test"}:
        return None
    on_failed = {
        item["id"] for item in on_arm["_metrics"]["strict_failed"]
    }
    off_failed = {
        item["id"] for item in off_arm["_metrics"]["strict_failed"]
    }
    on_rows = {str(row["id"]): row for row in on_arm["rows"]}
    off_rows = {str(row["id"]): row for row in off_arm["rows"]}

    def detail(question_id: str, direction: str) -> dict[str, Any]:
        on_row = on_rows[question_id]
        off_row = off_rows[question_id]
        on_gate = on_row.get("evidence_gate") or {}
        off_gate = off_row.get("evidence_gate") or {}
        on_tokens = int(
            (on_row.get("token_usage") or {}).get("total_tokens", 0) or 0
        )
        return {
            "id": question_id,
            "category": on_row.get("category"),
            "direction": direction,
            "on_gate_decision": on_gate.get("decision", "gate_disabled"),
            "on_model_called": (
                bool(on_gate.get("model_called"))
                if on_gate
                else on_tokens > 0
            ),
            "on_answer_is_refusal": _is_refusal(on_row.get("answer")),
            "off_gate_decision": off_gate.get(
                "decision",
                "gate_disabled",
            ),
            "off_answer_is_refusal": _is_refusal(off_row.get("answer")),
            "on_early_gate_refusal": on_gate.get("decision") == "refuse",
            "off_early_gate_refusal": off_gate.get("decision") == "refuse",
        }

    gained = [
        detail(question_id, "gained")
        for question_id in on_rows
        if question_id not in on_failed and question_id in off_failed
    ]
    lost = [
        detail(question_id, "lost")
        for question_id in on_rows
        if question_id in on_failed and question_id not in off_failed
    ]
    return {
        "gained": gained,
        "lost": lost,
        "note": (
            "gained/lost = strict pass changed between gate-off and gate-on; "
            "check on_early_gate_refusal: when false, the change comes from "
            "model refusal/output variance (gate answered and called the "
            "model), not from a gate early refusal"
        ),
    }


def _pair_arms(
    arms: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pair gate-on arms with matching gate-off arms and build comparisons."""
    off_by_kind_source: dict[tuple[str, str], list[dict[str, Any]]] = {}
    off_by_kind: dict[str, list[dict[str, Any]]] = {}
    for arm in arms:
        if not arm["gate_enabled"]:
            off_by_kind_source.setdefault(
                (arm["kind"], arm["source"]), []
            ).append(arm)
            off_by_kind.setdefault(arm["kind"], []).append(arm)

    comparisons: list[dict[str, Any]] = []
    for arm in arms:
        if not arm["gate_enabled"]:
            continue
        candidates = off_by_kind_source.get(
            (arm["kind"], arm["source"]), []
        )
        source_matched = True
        if not candidates:
            candidates = off_by_kind.get(arm["kind"], [])
            source_matched = False
        if not candidates:
            comparisons.append(
                {
                    "on_arm": arm["arm"],
                    "off_arm": None,
                    "kind": arm["kind"],
                    "source": arm["source"],
                    "note": "no gate-off arm found for this split/source",
                }
            )
            continue
        candidates.sort(key=lambda item: item["mtime"], reverse=True)
        off = candidates[0]
        on_m = arm["_metrics"]
        off_m = off["_metrics"]

        def delta(key: str) -> float | int | None:
            left = on_m.get(key)
            right = off_m.get(key)
            if left is None or right is None:
                return None
            return left - right

        on_latency = on_m["latency_ms"]
        off_latency = off_m["latency_ms"]
        entry: dict[str, Any] = {
            "on_arm": arm["arm"],
            "off_arm": off["arm"],
            "kind": arm["kind"],
            "source": arm["source"],
            "off_source_matched": source_matched,
            "on_thresholds": on_m["thresholds"],
            "off_thresholds": off_m["thresholds"],
            "strict_pass_on": on_m["strict_pass"],
            "strict_pass_off": off_m["strict_pass"],
            "strict_pass_delta": delta("strict_pass"),
            "answerable_pass_on": on_m["answerable_pass"],
            "answerable_pass_off": off_m["answerable_pass"],
            "answerable_pass_delta": delta("answerable_pass"),
            "refusal_pass_on": on_m["refusal_pass"],
            "refusal_pass_off": off_m["refusal_pass"],
            "refusal_pass_delta": delta("refusal_pass"),
            "false_refusal_ids_on": on_m["false_refusal_ids"],
            "false_refusal_ids_off": off_m["false_refusal_ids"],
            "false_refusal_count_on": on_m["false_refusal_count"],
            "false_refusal_count_off": off_m["false_refusal_count"],
            "false_refusal_rate_on": on_m["false_refusal_rate"],
            "false_refusal_rate_off": off_m["false_refusal_rate"],
            "answerable_total_on": on_m["answerable_total"],
            "answerable_total_off": off_m["answerable_total"],
            "row_count_on": on_m["row_count"],
            "gate_early_refusal_count_on": on_m[
                "gate_early_refusal_count"
            ],
            "gate_early_refusal_ids_on": on_m["gate_early_refusal_ids"],
            "model_calls_on": on_m["model_calls"],
            "model_calls_off": off_m["model_calls"],
            "model_calls_saved": off_m["model_calls"]
            - on_m["model_calls"],
            "tokens_on": on_m["tokens"],
            "tokens_off": off_m["tokens"],
            "tokens_saved": off_m["tokens"] - on_m["tokens"],
            "cost_on": on_m["cost"],
            "cost_off": off_m["cost"],
            "cost_saved": off_m["cost"] - on_m["cost"],
            "latency_total_on": on_latency.get("total"),
            "latency_total_off": off_latency.get("total"),
            "latency_total_saved": (
                (off_latency.get("total") or 0.0)
                - (on_latency.get("total") or 0.0)
            ),
            "latency_mean_on": on_latency.get("mean"),
            "latency_mean_off": off_latency.get("mean"),
            "latency_mean_saved": (
                (off_latency.get("mean") or 0.0)
                - (on_latency.get("mean") or 0.0)
            ),
            "latency_p95_on": on_latency.get("p95"),
            "latency_p95_off": off_latency.get("p95"),
            "runtime_error_ids_on": on_m["errors"][
                "runtime_error_question_ids"
            ],
            "runtime_error_ids_off": off_m["errors"][
                "runtime_error_question_ids"
            ],
            "validation_failure_ids_on": on_m["errors"][
                "validation_failure_question_ids"
            ],
            "validation_failure_ids_off": off_m["errors"][
                "validation_failure_question_ids"
            ],
            "strict_pass_changes": _strict_pass_changes(arm, off),
        }
        if arm["kind"] == "probes":
            entry.update(
                {
                    "ood_total_on": on_m["row_count"],
                    "ood_intercept_count_on": on_m[
                        "gate_early_refusal_count"
                    ],
                    "ood_intercept_rate_on": (
                        on_m["gate_early_refusal_count"] / on_m["row_count"]
                        if on_m["row_count"]
                        else None
                    ),
                    "ood_intercept_count_off": off_m[
                        "gate_early_refusal_count"
                    ],
                    "ood_answer_refusal_count_on": on_m[
                        "answer_refusal_count"
                    ],
                    "ood_answer_refusal_count_off": off_m[
                        "answer_refusal_count"
                    ],
                    "ood_citations_nonempty_on": len(
                        on_m["citations_nonempty_ids"]
                    ),
                    "ood_citations_nonempty_off": len(
                        off_m["citations_nonempty_ids"]
                    ),
                }
            )
        comparisons.append(entry)
    return {
        "comparisons": comparisons,
        "off_arms": {
            f"{arm['kind']}/{arm['source']}": arm["arm"]
            for arm in arms
            if not arm["gate_enabled"]
        },
    }


def _frozen_validation(
    arms: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> dict[str, Any]:
    test_on = [
        arm
        for arm in arms
        if arm["kind"] == "test" and arm["gate_enabled"]
    ]
    dev_on = [
        arm
        for arm in arms
        if arm["kind"] == "dev" and arm["gate_enabled"]
    ]
    results: list[dict[str, Any]] = []
    for arm in test_on:
        thresholds = arm["_metrics"]["thresholds"]
        matches = [
            candidate
            for candidate in dev_on
            if candidate["source"] == arm["source"]
            and candidate["_metrics"]["thresholds"]["low"]
            == thresholds["low"]
            and candidate["_metrics"]["thresholds"]["high"]
            == thresholds["high"]
            and candidate["_metrics"]["thresholds"]["threshold_version"]
            == thresholds["threshold_version"]
        ]
        if not matches:
            matches = [
                candidate
                for candidate in dev_on
                if candidate["source"] == arm["source"]
                and candidate["_metrics"]["thresholds"]["low"]
                == thresholds["low"]
                and candidate["_metrics"]["thresholds"]["high"]
                == thresholds["high"]
            ]
        dev_arm = matches[0] if matches else None
        check_keys = (
            "rerank_mode",
            "rerank_model",
            "rerank_model_revision",
            "rerank_max_length",
            "rerank_batch_size",
            "rerank_device",
            "rerank_fallback",
            "rerank_vector_weight",
            "rerank_lexical_weight",
            "lexical_recall_enabled",
            "lexical_heading_weight",
            "source_diversity_penalty",
            "context_dedup_enabled",
            "rrf_k",
            "embedding_model",
            "corpus_sha256",
            "evidence_gate_score_source",
            "evidence_gate_low_threshold",
            "evidence_gate_high_threshold",
            "evidence_gate_vector_low_threshold",
            "evidence_gate_vector_high_threshold",
            "evidence_gate_cross_encoder_low_threshold",
            "evidence_gate_cross_encoder_high_threshold",
            "evidence_gate_threshold_version",
            "candidate_pool_size",
            "top_k",
            "context_k",
        )
        checks: dict[str, Any] = {}
        if dev_arm is not None:
            for key in check_keys:
                dev_value = dev_arm["config"].get(key)
                test_value = arm["config"].get(key)
                checks[key] = {
                    "dev": dev_value,
                    "test": test_value,
                    "match": dev_value == test_value,
                }
        results.append(
            {
                "test_arm": arm["arm"],
                "dev_arm": dev_arm["arm"] if dev_arm else None,
                "source": arm["source"],
                "thresholds": thresholds,
                "config_match": (
                    all(item["match"] for item in checks.values())
                    if checks
                    else None
                ),
                "checks": checks,
                "note": (
                    "frozen test split: used only for final validation, "
                    "never for threshold selection"
                ),
            }
        )
    return {"test_gateon_arms": results}


def run_report(args: argparse.Namespace) -> dict[str, Any]:
    from evals.scripts.build_v1_report import score_result  # noqa: PLC0415

    probes = _load_probes()
    dev_questions = _load_questions("dev")
    test_questions = _load_questions("test")
    dev_by_id = {str(question["id"]): question for question in dev_questions}
    test_by_id = {
        str(question["id"]): question for question in test_questions
    }
    arms, diagnostics = _discover_full_arms(
        args.results_dir,
        dev_ids=set(dev_by_id),
        test_ids=set(test_by_id),
        probe_ids={str(probe["id"]) for probe in probes},
    )
    if not arms:
        raise SystemExit(
            f"no full-result JSONL found in {args.results_dir}; "
            "expected task02-full-*.jsonl from the lead's full runs"
        )
    for arm in arms:
        arm["_metrics"] = _analyse_arm(
            arm,
            dev_by_id
            if arm["kind"] == "dev"
            else test_by_id
            if arm["kind"] == "test"
            else None,
        )

    pairing = _pair_arms(arms)
    frozen_validation = _frozen_validation(arms, pairing["comparisons"])
    latency_observations = {
        "slow_arms": [
            {
                "arm": arm["arm"],
                "kind": arm["kind"],
                "source": arm["source"],
                "gate_enabled": arm["gate_enabled"],
                "mean_ms": arm["_metrics"]["latency_ms"].get("mean"),
                "p95_ms": arm["_metrics"]["latency_ms"].get("p95"),
            }
            for arm in arms
            if (arm["_metrics"]["latency_ms"].get("p95") or 0.0) > 20000.0
        ],
        "note": (
            "single-run latency can be inflated by concurrent CPU load, API "
            "stalls or cold starts; arms with p95 > 20s are listed as slow "
            "arms; quality, calls, tokens and cost are unaffected by latency "
            "inflation"
        ),
    }
    latency_caveats: list[dict[str, Any]] = []
    for item in pairing["comparisons"]:
        on_mean = item.get("latency_mean_on")
        off_mean = item.get("latency_mean_off")
        # A gate-on arm that calls the model fewer times is expected to be
        # faster; only flag a >1.5x gap when both arms made the same number of
        # model calls (i.e. the gap cannot be explained by skipped calls).
        same_calls = item.get("model_calls_on") == item.get("model_calls_off")
        if (
            same_calls
            and on_mean
            and off_mean
            and off_mean > 1.5 * on_mean
        ):
            latency_caveats.append(
                {
                    "kind": item.get("kind"),
                    "on_arm": item.get("on_arm"),
                    "off_arm": item.get("off_arm"),
                    "mean_latency_on_ms": on_mean,
                    "mean_latency_off_ms": off_mean,
                    "ratio_off_to_on": off_mean / on_mean,
                    "note": (
                        "gate-off arm mean latency is more than 1.5x the "
                        "gate-on arm; concurrent CPU load (other runs) likely "
                        "inflated the off arm, so the latency saving is an "
                        "upper-bound/magnitude reference only; quality, "
                        "calls, tokens and cost are unaffected"
                    ),
                }
            )

    scan_summary: dict[str, Any] | None = None
    scan_path = args.results_dir / "gate-scan-summary.json"
    if scan_path.exists():
        try:
            scan_summary = json.loads(scan_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            scan_summary = None

    arm_payloads: list[dict[str, Any]] = []
    for arm in arms:
        payload = {
            "arm": arm["arm"],
            "path": arm["path"],
            "file_mtime": datetime.fromtimestamp(
                arm["mtime"],
                UTC,
            ).isoformat(),
            "kind": arm["kind"],
            "source": arm["source"],
            "gate_enabled": arm["gate_enabled"],
            "thresholds": arm["_metrics"]["thresholds"],
            "rerank_mode": arm["config"].get("rerank_mode"),
            "rerank_model": arm["config"].get("rerank_model"),
            "rerank_fallback": arm["config"].get("rerank_fallback"),
            "metrics": {
                key: value
                for key, value in arm["_metrics"].items()
                if key != "thresholds"
            },
        }
        arm_payloads.append(payload)

    # Aggregate early-refusal assertions across arms.
    assertion_summary = {
        "gate_early_refusal_total": sum(
            arm["_metrics"]["gate_early_refusal_count"] for arm in arms
        ),
        "gate_early_refusal_violations_total": sum(
            arm["_metrics"]["early_refusal_assertion_violation_count"]
            for arm in arms
        ),
        "violations": [
            {
                "arm": arm["arm"],
                "violations": arm["_metrics"][
                    "early_refusal_assertion_violations"
                ],
            }
            for arm in arms
            if arm["_metrics"]["early_refusal_assertion_violations"]
        ],
        "call_token_mismatch_total": sum(
            arm["_metrics"]["call_token_mismatch_count"] for arm in arms
        ),
        "call_token_mismatches": [
            {
                "arm": arm["arm"],
                "mismatches": arm["_metrics"]["call_token_mismatches"],
            }
            for arm in arms
            if arm["_metrics"]["call_token_mismatches"]
        ],
    }

    # Per-question rows for review.
    per_question_rows: list[dict[str, Any]] = []
    for arm in arms:
        for row in arm["rows"]:
            question_id = str(row["id"])
            gate = row.get("evidence_gate")
            gate = gate if isinstance(gate, dict) else None
            question = (
                dev_by_id.get(question_id)
                if arm["kind"] == "dev"
                else test_by_id.get(question_id)
                if arm["kind"] == "test"
                else None
            )
            strict_passed = None
            strict_reasons: list[str] = []
            answerable = None
            if question is not None:
                strict_passed, strict_reasons = score_result(question, row)
                answerable = bool(question.get("answerable"))
            usage = row.get("token_usage") or {}
            errors = [str(item) for item in (row.get("errors") or [])]
            per_question_rows.append(
                {
                    "arm": arm["arm"],
                    "kind": arm["kind"],
                    "source": arm["source"],
                    "gate_enabled": arm["gate_enabled"],
                    "id": question_id,
                    "category": row.get("category"),
                    "answerable": answerable,
                    "strict_passed": strict_passed,
                    "strict_reasons": strict_reasons,
                    "answer_is_refusal": _is_refusal(row.get("answer")),
                    "gate_decision": (
                        gate.get("decision") if gate else "gate_disabled"
                    ),
                    "gate_score": gate.get("score") if gate else None,
                    "gate_score_source": (
                        gate.get("score_source") if gate else None
                    ),
                    "gate_low_threshold": (
                        gate.get("low_threshold") if gate else None
                    ),
                    "gate_high_threshold": (
                        gate.get("high_threshold") if gate else None
                    ),
                    "gate_threshold_version": (
                        gate.get("threshold_version") if gate else None
                    ),
                    "model_called": (
                        gate.get("model_called")
                        if gate
                        else int(usage.get("total_tokens", 0) or 0) > 0
                    ),
                    "total_tokens": int(usage.get("total_tokens", 0) or 0),
                    "estimated_cost": float(
                        usage.get("estimated_cost", 0.0) or 0.0
                    ),
                    "latency_ms": float(row.get("latency_ms", 0.0)),
                    "citations_count": len(row.get("citations") or []),
                    "claims_count": len(row.get("claims") or []),
                    "errors": errors,
                    "error_categories": [
                        _classify_error(item) for item in errors
                    ],
                }
            )

    summary: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "dev_question_count": len(dev_questions),
            "test_question_count": len(test_questions),
            "probe_count": len(probes),
        },
        "frozen_thresholds": {
            source: {
                "low": FROZEN[source]["low"],
                "high": FROZEN[source]["high"],
                "threshold_version": FROZEN[source]["threshold_version"],
                "rerank_mode": FROZEN[source]["rerank_mode"],
            }
            for source in SOURCE_ORDER
        },
        "arms": arm_payloads,
        "comparisons": pairing["comparisons"],
        "off_arms": pairing["off_arms"],
        "frozen_validation": frozen_validation,
        "latency_caveats": latency_caveats,
        "latency_observations": latency_observations,
        "assertions": assertion_summary,
        "scan": (
            {
                "available": True,
                "summary_path": str(scan_path),
                "generated_at": scan_summary.get("generated_at"),
                "frozen_thresholds": scan_summary.get("frozen_thresholds"),
                "recommendation": scan_summary.get("recommendation"),
                "baseline_status": scan_summary.get("baseline_status"),
            }
            if scan_summary is not None
            else {
                "available": False,
                "note": "gate-scan-summary.json not found; run --phase scan",
            }
        ),
        "inputs": {
            "results_dir": str(args.results_dir),
            "full_arm_files": [arm["path"] for arm in arms],
            "discovery_diagnostics": diagnostics,
        },
        "notes": [
            "OOD probes are diagnostic (8 completely unrelated questions); they are not part of the frozen dev/test split and never enter the false-refusal denominator",
            "frozen test split is used only for final validation and never for threshold selection",
            "normal early refusals (gate decision=refuse), existing empty-context refusals, validation failures and runtime errors are counted separately",
            "early-refusal assertion: decision=refuse must have model_called=false, 0 tokens, 0 cost, empty claims/citations and the fixed refusal text",
            "cost/latency measurements are as recorded in the full runs; concurrent CPU load can inflate latency",
            "strict pass and model tokens are single-run measurements: model refusal behaviour and output length can vary between runs even at temperature 0, while gate early-refusal decisions, false refusals and model-call counts are deterministic rule outcomes; interpret small strict-pass deltas with repeated runs in mind",
            "dev arms are the clean rerun (archive-run1/ archived and not read); test arms are unchanged; test CE gateoff contains an API stall (p95 about 34.5s), recorded as-is and not used for tuning",
            "allow-one-false false-refusal samples kept for the trade-off: CE E37 (score 0.08175, between zero-false low 0.08 and allow-one low 0.10) and vector E25 (score 0.50236, between 0.50 and 0.52); see gate-scan.md",
        ],
    }
    _write_json(args.results_dir / "evidence-gate-eval-summary.json", summary)
    _write_jsonl(
        args.results_dir / "evidence-gate-eval-per-question.jsonl",
        per_question_rows,
    )
    (args.results_dir / "evidence-gate-eval.md").write_text(
        _render_report_markdown(summary),
        encoding="utf-8",
    )
    print(
        f"[gate-report] wrote {args.results_dir / 'evidence-gate-eval-summary.json'}",
        flush=True,
    )
    return summary


def _render_report_markdown(summary: dict[str, Any]) -> str:
    arms = summary["arms"]
    lines: list[str] = [
        "# 任务 02：证据充分性门控评估（dev/test full 臂 + OOD 诊断探针 + 冻结 test 独立验证）",
        "",
        f"- 生成时间（UTC）：`{summary['generated_at']}`",
        "- 数据范围：dev split 35 题（answerable 24 / topic_missing 7 / conflict 4）；test split 15 题（answerable 9 / topic_missing 3 / conflict 3）；OOD 诊断探针 8 题（`evals/datasets/evidence_gate_probes.jsonl`，不属于 frozen dev/test split，仅用于无关拦截率与调用节省对比，不参与误拒分母）。",
        "- 冻结配置：cross-encoder 源 `low=0.08, high=0.50`（version `dev35+ood8-ce-v1`，rerank_mode=cross_encoder）；vector 源 `low=0.50, high=0.55`（version `dev35+ood8-vector-v1`，rerank_mode=linear）。",
        "- 边界：`score < low` 固定拒答且不调用回答模型；`low <= score < high` 灰区走现有证据约束流程；`score >= high` 照常生成；`score=None`（缺分/空库）不拒答。",
        "- **冻结测试集仅用于最终验证，未参与选点**；OOD 探针仅作诊断，不参与误拒分母。",
        "",
        "## 读入的 full 结果臂",
        "",
        "| 臂（文件） | 划分 | 分数源 | gate | 阈值 low/high | 版本 | rerank | 题数 |",
        "|---|---|---|---|---|---|---|---:|",
    ]
    for arm in arms:
        thr = arm["thresholds"]
        low = thr.get("low")
        high = thr.get("high")
        low_text = "—" if low is None else f"{low:g}"
        high_text = "—" if high is None else f"{high:g}"
        lines.append(
            f"| `{arm['arm']}` | {arm['kind']} | {arm['source']} | "
            f"{'on' if arm['gate_enabled'] else 'off'} | "
            f"{low_text}/{high_text} | {thr.get('threshold_version') or '—'} | "
            f"{arm['rerank_mode']} | {arm['metrics']['row_count']} |"
        )

    lines.extend(["", "## 关键结论", ""])

    def _append_strict_changes(item: dict[str, Any]) -> None:
        changes = item.get("strict_pass_changes") or {}
        for direction, label in (("gained", "转通过"), ("lost", "转失败")):
            for change in changes.get(direction, []):
                if (
                    change["on_early_gate_refusal"]
                    and not change["off_early_gate_refusal"]
                ):
                    cause = "gate 提前拒答"
                else:
                    cause = (
                        f"gate 决策={change['on_gate_decision']}、"
                        f"model_called={change['on_model_called']}，"
                        "模型自行拒答/输出波动，不是 gate 提前拒答"
                    )
                lines.append(
                    f"  - strict pass 变化：`{change['id']}`"
                    f"（{change['category']}）{label}；{cause}。"
                )

    for item in summary["comparisons"]:
        if not item.get("off_arm"):
            continue
        kind = item.get("kind")
        if kind == "dev":
            false_text = (
                f"{item['false_refusal_count_on']}/{item['answerable_total_on']}"
                + (
                    f"（{item['false_refusal_rate_on']:.2%}）"
                    if item["false_refusal_rate_on"] is not None
                    else ""
                )
            )
            lines.append(
                f"- Dev `{item['on_arm']}` vs `{item['off_arm']}`：strict pass "
                f"{item['strict_pass_off']}→{item['strict_pass_on']}"
                f"（Δ{item['strict_pass_delta']:+d}）；误拒 {false_text}；"
                f"gate 提前拒答 {item['gate_early_refusal_count_on']}；"
                f"省 {item['model_calls_saved']} 次调用 / {item['tokens_saved']} tokens / "
                f"¥{item['cost_saved']:.4f}。"
            )
            _append_strict_changes(item)
        elif kind == "test":
            false_text = (
                f"{item['false_refusal_count_on']}/{item['answerable_total_on']}"
                + (
                    f"（{item['false_refusal_rate_on']:.2%}）"
                    if item["false_refusal_rate_on"] is not None
                    else ""
                )
            )
            lines.append(
                f"- 冻结 test `{item['on_arm']}` vs `{item['off_arm']}`：strict pass "
                f"{item['strict_pass_off']}→{item['strict_pass_on']}"
                f"（Δ{item['strict_pass_delta']:+d}）；误拒 {false_text}；"
                f"gate 提前拒答 {item['gate_early_refusal_count_on']}；"
                f"省 {item['model_calls_saved']} 次调用 / {item['tokens_saved']} tokens / "
                f"¥{item['cost_saved']:.4f}（未参与选点）。"
            )
            _append_strict_changes(item)
        elif kind == "probes":
            lines.append(
                f"- OOD 探针 `{item['on_arm']}` vs `{item['off_arm']}`：拦截 "
                f"{item['ood_intercept_count_on']}/{item['ood_total_on']}，"
                f"省 {item['model_calls_saved']} 次调用 / {item['tokens_saved']} tokens / "
                f"¥{item['cost_saved']:.4f} / 平均延迟 {item['latency_mean_saved']:.0f}ms。"
            )
    frozen_items = summary.get("frozen_validation", {}).get(
        "test_gateon_arms", []
    )
    for item in frozen_items:
        lines.append(
            f"- 冻结一致性：`{item['test_arm']}` ↔ `{item['dev_arm']}`，"
            f"阈值 {item['thresholds'].get('low')}/{item['thresholds'].get('high')}、"
            f"版本 `{item['thresholds'].get('threshold_version')}`，"
            f"配置一致={'是' if item.get('config_match') else '否'}。"
        )
    lines.append(
        "- 口径备注：dev 四臂为 clean 重跑（无并发争用；旧 run1 归档在 "
        "`archive-run1/`，未参与本报告）；test 四臂保持原样。"
        "`task02-full-test-ce-gateoff` 含 API 长停顿（p95≈34.5s，见 slow arms），"
        "test 延迟仅如实记录、不用于调参；其 gateon 的延迟“节省”含该停顿影响。"
        "跨轮次：archive-run1→clean 中 dev CE gateoff strict 由 25/35→26/35"
        "（冲突题 E42 的模型自行拒答波动）；本轮所有 gate 提前拒答均为非 answerable"
        "（topic_missing），未造成误拒。"
    )

    scan = summary.get("scan") or {}
    lines.extend(["", "## 阈值扫描与选点（详见 `gate-scan.md`）", ""])
    if scan.get("available"):
        recommendation = scan.get("recommendation") or {}
        lines.append(
            f"- 推荐：**{recommendation.get('primary_source')} 源、0 误拒候选 "
            f"low={recommendation.get('low')} / high={recommendation.get('high')}**"
            f"（`{recommendation.get('threshold_version')}`）。{recommendation.get('reason', '')}"
        )
        lines.append(
            "- 扫描数据：dev 35 + OOD 8；选点硬约束 5%（≤1/24），目标优先 0 误拒；"
            "allow-one-false 候选仅作对比保留（CE 不增加 OOD 拦截；vector 多拦 1 条 OOD 但误拒 E25）。"
        )
        lines.append(
            "- 完整扫描表、每组分数、auto 切点与冻结候选对拍：`gate-scan.md` / "
            "`gate-scan-summary.json` / `gate-scan-<source>.json`。"
        )
    else:
        lines.append(
            "- 未找到 `gate-scan-summary.json`（需先运行 `--phase scan`）；"
            "本报告的 full 对比仍独立有效。"
        )

    lines.extend(
        [
            "",
            "## Dev：gate on/off 结果对比",
            "",
            "| 臂 | 分数源 | gate | strict pass | answerable | refusal | 误拒题 ID | 误拒率 | gate 提前拒答 | 模型调用 | tokens | 估算成本(¥) | 平均延迟 ms | p95 ms | 运行错误题 | 校验失败题 |",
            "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for arm in arms:
        if arm["kind"] != "dev":
            continue
        m = arm["metrics"]
        lines.append(
            f"| `{arm['arm']}` | {arm['source']} | "
            f"{'on' if arm['gate_enabled'] else 'off'} | "
            f"{m['strict_pass']}/{m['row_count']} | "
            f"{m['answerable_pass']}/{m['answerable_total']} | "
            f"{m['refusal_pass']}/{m['refusal_total']} | "
            f"{', '.join(m['false_refusal_ids']) or '—'} | "
            f"{m['false_refusal_count']}/{m['answerable_total']}"
            + (
                f" ({m['false_refusal_rate']:.2%})"
                if m["false_refusal_rate"] is not None
                else ""
            )
            + f" | {m['gate_early_refusal_count']} | {m['model_calls']} | "
            f"{m['tokens']} | {m['cost']:.6f} | "
            f"{m['latency_ms'].get('mean', 0.0):.1f} | "
            f"{m['latency_ms'].get('p95', 0.0):.1f} | "
            f"{len(m['errors']['runtime_error_question_ids'])} | "
            f"{len(m['errors']['validation_failure_question_ids'])} |"
        )
    lines.append("")
    lines.append(
        "- 误拒率分母为 answerable 题数（dev 24）；strict pass 沿用 V1 严格规则；"
        "gate 提前拒答指 `evidence_gate.decision=refuse`。"
    )
    lines.append(
        "- “误拒题 ID”按回答层统计：answerable 且最终回答为固定拒答文本（包含 gate 提前拒答、"
        "校验失败/模型拒答回退、模型自行拒答）；`gate_false_refusal_ids` 仅统计 gate refuse；"
        "JSON 的 `gate_false_matches_answer_false` 标明两者是否一致，校验失败导致的回退拒答"
        "同时会计入下面的“校验失败”。"
    )

    dev_comparisons = [
        item
        for item in summary["comparisons"]
        if item.get("kind") == "dev" and item.get("off_arm")
    ]
    if dev_comparisons:
        lines.extend(
            [
                "",
                "### Dev：gate-on 相对 gate-off 的节省",
                "",
                "| gate-on 臂 | 对照 gate-off | Δstrict pass | 误拒变化 | 提前拒答 | 省模型调用 | 省 tokens | 省成本(¥) | 省总延迟 ms | 省平均延迟 ms | p95 on/off ms |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for item in dev_comparisons:
            lines.append(
                f"| `{item['on_arm']}` | `{item['off_arm']}` | "
                f"{item['strict_pass_delta']:+d} | "
                f"{item['false_refusal_count_on']}/{item['false_refusal_count_off']} | "
                f"{item['gate_early_refusal_count_on']} | "
                f"{item['model_calls_saved']} | {item['tokens_saved']} | "
                f"{item['cost_saved']:.6f} | "
                f"{item['latency_total_saved']:.0f} | "
                f"{item['latency_mean_saved']:.1f} | "
                f"{item['latency_p95_on']:.0f} / {item['latency_p95_off']:.0f} |"
            )
        dev_caveats = [
            caveat
            for caveat in summary.get("latency_caveats", [])
            if caveat.get("kind") == "dev"
        ]
        if dev_caveats:
            lines.append("")
            lines.append(
                "**延迟争用提示**：以下 gate-off 臂的平均延迟超过对应 gate-on 臂的 1.5 倍，"
                "与跑批期间其他检索/探针任务并发的时间窗一致；质量、调用、tokens、成本不受影响，"
                "但“省延迟”只能作量级参考（上界），以单独复测为准。"
            )
            lines.append("")
            for caveat in dev_caveats:
                lines.append(
                    f"- `{caveat['on_arm']}` vs `{caveat['off_arm']}`："
                    f"mean {caveat['mean_latency_on_ms']:.0f}ms vs "
                    f"{caveat['mean_latency_off_ms']:.0f}ms "
                    f"（off/on={caveat['ratio_off_to_on']:.2f}×）"
                )

    probe_arms = [arm for arm in arms if arm["kind"] == "probes"]
    lines.extend(["", "## OOD 诊断探针（8 题，不参与误拒分母）", ""])
    if probe_arms:
        lines.extend(
            [
                "| 臂 | 分数源 | gate | OOD 拦截 | 模型调用 | tokens | 成本(¥) | 平均延迟 ms | p95 ms | 回答层拒答 | 非空 citations | 运行错误 | 校验失败 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for arm in probe_arms:
            m = arm["metrics"]
            lines.append(
                f"| `{arm['arm']}` | {arm['source']} | "
                f"{'on' if arm['gate_enabled'] else 'off'} | "
                f"{m['gate_early_refusal_count']}/{m['row_count']} | "
                f"{m['model_calls']} | {m['tokens']} | {m['cost']:.6f} | "
                f"{m['latency_ms'].get('mean', 0.0):.1f} | "
                f"{m['latency_ms'].get('p95', 0.0):.1f} | "
                f"{m['answer_refusal_count']} | "
                f"{len(m['citations_nonempty_ids'])} | "
                f"{len(m['errors']['runtime_error_question_ids'])} | "
                f"{len(m['errors']['validation_failure_question_ids'])} |"
            )
        probe_comparisons = [
            item
            for item in summary["comparisons"]
            if item.get("kind") == "probes" and item.get("off_arm")
        ]
        if probe_comparisons:
            lines.extend(
                [
                    "",
                    "| gate-on 臂 | 对照 gate-off | OOD 拦截 on/off | 省模型调用 | 省 tokens | 省成本(¥) | 省平均延迟 ms |",
                    "|---|---|---|---:|---:|---:|---:|",
                ]
            )
            for item in probe_comparisons:
                lines.append(
                    f"| `{item['on_arm']}` | `{item['off_arm']}` | "
                    f"{item['ood_intercept_count_on']}/{item['ood_total_on']} vs "
                    f"{item['ood_intercept_count_off']}/{item['ood_total_on']} | "
                    f"{item['model_calls_saved']} | {item['tokens_saved']} | "
                    f"{item['cost_saved']:.6f} | "
                    f"{item['latency_mean_saved']:.1f} |"
                )
    else:
        lines.append(
            "- 尚无 OOD 探针 full 结果臂（可运行 `--phase probes-full` 生成 "
            "`task02-full-probes-{ce,vector}-{gateoff,gateon}.jsonl`）；"
            "OOD 拦截与调用节省见扫描表与估算。"
        )

    test_arms = [arm for arm in arms if arm["kind"] == "test"]
    lines.extend(
        [
            "",
            "## 冻结测试集独立验证（15 题；仅验证，未参与选点）",
            "",
        ]
    )
    if test_arms:
        lines.extend(
            [
                "| 臂 | 分数源 | gate | strict pass | answerable | refusal | 误拒题 ID | 误拒率 | gate 提前拒答 | 模型调用 | tokens | 成本(¥) | 平均延迟 ms | p95 ms | 运行错误题 | 校验失败题 |",
                "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for arm in test_arms:
            m = arm["metrics"]
            lines.append(
                f"| `{arm['arm']}` | {arm['source']} | "
                f"{'on' if arm['gate_enabled'] else 'off'} | "
                f"{m['strict_pass']}/{m['row_count']} | "
                f"{m['answerable_pass']}/{m['answerable_total']} | "
                f"{m['refusal_pass']}/{m['refusal_total']} | "
                f"{', '.join(m['false_refusal_ids']) or '—'} | "
                f"{m['false_refusal_count']}/{m['answerable_total']}"
                + (
                    f" ({m['false_refusal_rate']:.2%})"
                    if m["false_refusal_rate"] is not None
                    else ""
                )
                + f" | {m['gate_early_refusal_count']} | {m['model_calls']} | "
                f"{m['tokens']} | {m['cost']:.6f} | "
                f"{m['latency_ms'].get('mean', 0.0):.1f} | "
                f"{m['latency_ms'].get('p95', 0.0):.1f} | "
                f"{len(m['errors']['runtime_error_question_ids'])} | "
                f"{len(m['errors']['validation_failure_question_ids'])} |"
            )
        lines.append("")
        lines.append(
            "- 冻结测试集只有 9 道 answerable；不据此调参。若 gate-on 在 test 出现误拒，"
            "如实列出题号与数量，并注明未参与选点。"
        )
        for arm in test_arms:
            m = arm["metrics"]
            if m["gate_early_refusal_ids"]:
                lines.append(
                    f"- `{arm['arm']}` gate 提前拒答 ID："
                    f"{', '.join(m['gate_early_refusal_ids'])}"
                    "（非 answerable 题不计入误拒；误拒题 ID 见上表）。"
                )
        frozen = summary.get("frozen_validation", {}).get("test_gateon_arms", [])
        if frozen:
            lines.extend(
                [
                    "",
                    "| test gate-on 臂 | 对应 dev 臂 | 阈值 | 版本 | 配置一致 |",
                    "|---|---|---|---|---|",
                ]
            )
            for item in frozen:
                lines.append(
                    f"| `{item['test_arm']}` | "
                    f"{('`' + str(item['dev_arm']) + '`') if item['dev_arm'] else '—'} | "
                    f"{item['thresholds'].get('low')}/{item['thresholds'].get('high')} | "
                    f"{item['thresholds'].get('threshold_version')} | "
                    f"{'是' if item.get('config_match') else ('否' if item.get('config_match') is False else '未匹配')} |"
                )
        test_comparisons = [
            item
            for item in summary["comparisons"]
            if item.get("kind") == "test" and item.get("off_arm")
        ]
        if test_comparisons:
            lines.extend(
                [
                    "",
                    "| gate-on 臂 | 对照 gate-off | Δstrict pass | 误拒变化 | 省模型调用 | 省 tokens | 省成本(¥) | 省平均延迟 ms |",
                    "|---|---|---:|---|---:|---:|---:|---:|",
                ]
            )
            for item in test_comparisons:
                lines.append(
                    f"| `{item['on_arm']}` | `{item['off_arm']}` | "
                    f"{item['strict_pass_delta']:+d} | "
                    f"{item['false_refusal_count_on']}/{item['false_refusal_count_off']} | "
                    f"{item['model_calls_saved']} | {item['tokens_saved']} | "
                    f"{item['cost_saved']:.6f} | "
                    f"{item['latency_mean_saved']:.1f} |"
                )
    else:
        lines.append("- 尚未发现 test full 结果臂。")

    lines.extend(
        [
            "",
            "## 正常提前拒答 vs 既有拒答 vs 校验失败 vs 运行错误",
            "",
            "| 臂 | 正常 gate 提前拒答 | 既有拒答（非 gate） | 空上下文标记 | 校验失败题 | 运行错误题 | 提前拒答断言违规 | 调用/tokens 不一致 |",
            "|---|---:|---:|---:|---|---|---:|---:|",
        ]
    )
    for arm in arms:
        m = arm["metrics"]
        lines.append(
            f"| `{arm['arm']}` | {m['gate_early_refusal_count']} | "
            f"{m['normal_existing_refusal_count']} | "
            f"{m['errors']['normal_empty_context_markers']} | "
            f"{len(m['errors']['validation_failure_question_ids'])} | "
            f"{len(m['errors']['runtime_error_question_ids'])} | "
            f"{m['early_refusal_assertion_violation_count']} | "
            f"{m['call_token_mismatch_count']} |"
        )
    lines.extend(
        [
            "",
            "- 正常 gate 提前拒答：`evidence_gate.decision=refuse`；断言为 `model_called=false`、tokens=0、成本=0、claims/citations 为空、回答为固定拒答文本。",
            "- 既有拒答（非 gate）：回答为固定拒答文本但不是 gate refuse（例如空上下文直接拒答、模型自行拒答、校验失败后回退拒答）。",
            "- 校验失败：`invalid_model_response`、`invalid_citation*`、`unsupported_claim`、`missing_claims/citations` 等；运行错误：`llm_error`、`retrieval_error`、`missing_chunk`、`other_error`；`insufficient_evidence` 是空上下文正常标记，不计为错误。",
            "",
            "## 逐题与原始文件",
            "",
            "- 逐题决定/分数/调用/tokens/成本/延迟/错误：`evidence-gate-eval-per-question.jsonl`",
            "- 机器可读汇总：`evidence-gate-eval-summary.json`",
            "- 扫描：`gate-scan.md`、`gate-scan-summary.json`、`gate-scan-<source>.json`、`gate-records-<source>.jsonl`",
            "- full 原始 JSONL 由 lead 跑批写入 `task02-full-*.jsonl`；本报告只读不覆盖。",
            "",
            "## 结论与限制",
            "",
        ]
    )
    assertions = summary.get("assertions", {})
    lines.append(
        f"- 断言汇总：gate 提前拒答共 {assertions.get('gate_early_refusal_total', 0)} 次，"
        f"断言违规 {assertions.get('gate_early_refusal_violations_total', 0)} 次，"
        f"调用/tokens 不一致 {assertions.get('call_token_mismatch_total', 0)} 次。"
    )
    latency_caveats = summary.get("latency_caveats", [])
    if latency_caveats:
        lines.append(
            "- 延迟争用提示：以下臂的 gate-off 平均延迟超过 gate-on 的 1.5 倍，"
            "更可能是跑批期间与其他检索/探针并发导致的延迟膨胀；质量、调用、tokens、"
            "成本不受影响，延迟节省仅作上界参考："
            + "；".join(
                f"`{item['on_arm']}` vs `{item['off_arm']}` "
                f"({item['mean_latency_off_ms']:.0f}ms vs "
                f"{item['mean_latency_on_ms']:.0f}ms)"
                for item in latency_caveats
            )
            + "。"
        )
    slow_arms = summary.get("latency_observations", {}).get(
        "slow_arms", []
    )
    if slow_arms:
        lines.append(
            "- 单轮延迟异常（p95 > 20s，可能来自 API 长停顿/并发/冷启动，质量与成本不受影响）："
            + "；".join(
                f"`{item['arm']}` mean {item['mean_ms']:.0f}ms / "
                f"p95 {item['p95_ms']:.0f}ms"
                for item in slow_arms
            )
            + "。"
        )
    lines.extend(
        [
            "- 成本/延迟为 full 跑批实测值；延迟受并发 CPU 负载、模型冷启动与网络波动影响，单轮结果仅作量级对比。",
            "- strict pass 与模型 tokens 为单轮实测：即使 temperature=0，模型拒答行为与输出长度仍可能运行间波动（如同一 gateoff 配置重跑时模型拒答数 7→8）；gate 提前拒答、误拒、模型调用次数由规则确定，质量差值（尤其 ±1 题）应结合重复轮次解读。",
            "- 误拒只统计 answerable 题；OOD 探针的“拦截”单独统计，不与误拒不混。",
            "- 冻结测试集未参与选点；其误拒/通过表现如实报告，不据此回改阈值。",
            "- `insufficient_evidence` 是既有空上下文拒答标记，非运行错误；校验失败与运行错误分别计数。",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Task 02 evidence-gate evaluation: scan thresholds, run OOD probe "
            "full arms, and report gate on/off results from existing full JSONL."
        )
    )
    parser.add_argument(
        "--phase",
        choices=("scan", "probes-full", "report", "all"),
        default="all",
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--collection", default="week5-v1")
    parser.add_argument("--pool", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-k", type=int, default=5)
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-base")
    parser.add_argument("--rerank-device", default="auto")
    parser.add_argument("--hf-home", type=Path, default=DEFAULT_HF_HOME)
    parser.add_argument("--max-false-refusal-rate", type=float, default=DEFAULT_MAX_FALSE_REFUSAL_RATE)
    parser.add_argument("--max-false-refusals", type=int, default=None)
    parser.add_argument("--dev-vector-jsonl", default=None)
    parser.add_argument("--dev-cross_encoder-jsonl", default=None)
    parser.add_argument("--probe-vector-jsonl", default=None)
    parser.add_argument("--probe-cross_encoder-jsonl", default=None)
    parser.add_argument("--run-probes", action="store_true")
    parser.add_argument(
        "--probe-arms",
        choices=("all", "ce", "vector"),
        default="all",
        help="Which OOD probe full arms to run in --phase probes-full.",
    )
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HOME", str(args.hf_home))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("EVIDENCELAB_EMBEDDING_LOCAL_FILES_ONLY", "true")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.phase in {"scan", "all"}:
        run_scan(args)
    if args.phase == "probes-full":
        run_probes_full(args)
    if args.phase in {"report", "all"}:
        run_report(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
