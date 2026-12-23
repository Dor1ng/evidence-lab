"""Pure threshold calibration for the evidence-sufficiency gate (task 02).

The gate refuses before calling the answer model only when the evidence score
falls strictly below ``low``:

===================================  ==========================================
``score < low``                      fixed refusal; no model call, 0 tokens,
                                    0 cost
``low <= score < high``              gray zone; hand over to the existing
                                    evidence-constrained flow (one model call
                                    in the estimate)
``score >= high``                    proceed as usual (one model call in the
                                    estimate)
``score is None``                    never refused by the gate; the original
                                    flow continues (missing score or empty
                                    library must not cause an early refusal)
===================================  ==========================================

A score exactly equal to ``low`` is *not* refused; a score exactly equal to
``high`` is *not* gray.  When ``high == low`` the gray zone is empty and every
scored record is either refused or proceeds.

Input records
-------------
Each record is a mapping (or :class:`GateRecord`) with:

- ``id`` (required): unique, non-empty record/question ID.
- ``group`` (required): one of :data:`GATE_GROUPS` -- ``answerable``,
  ``topic_missing`` (topic-related but the corpus has no answer), ``conflict``,
  or ``out_of_domain`` (unrelated to the corpus).
- ``score`` (``float | None``): the raw evidence score (for example the top
  raw vector similarity or the reranker's raw score).  It must be an absolute,
  cross-query calibrated score, never a per-query min-max normalised score.
  ``None`` means "no score" and is never refused.
- ``tokens``, ``cost``, ``latency_ms`` (optional): baseline (gate-off)
  per-question measurements.  ``latency`` is accepted as an alias for
  ``latency_ms``.
- ``retrieval_latency_ms`` (optional): retrieval-only latency, used as the
  estimated latency of an early refusal.
- ``baseline_model_called`` (optional bool): whether the baseline run actually
  called the answer model for this question (for example an empty-context
  direct refusal does not).  ``None`` is treated as ``True``.
- ``metadata`` (optional mapping): free-form JSON-serialisable annotations.

Cost, token, and latency numbers in a scan row are **estimates** derived from
those baseline per-question values; every row carries ``is_estimate=True`` and
the result carries ``estimate=True`` plus ``estimate_basis``.  A refused record
is estimated to spend zero model tokens/cost and to take
``retrieval_latency_ms`` (0 when absent, flagged in
``latency_missing_records``) instead of its baseline ``latency_ms``.  Records
with ``baseline_model_called=False`` are excluded from both baseline and
gate-on model spend/savings.  Missing per-record data is counted in
``*_missing_records`` and flagged by ``*_complete``.  Actual gate-on
measurements belong to ``evals/scripts/evidence_gate_eval.py``.

Threshold scan and selection
----------------------------
:func:`scan_thresholds` and :func:`calibrate_gate` produce a complete scan
table: one :class:`ThresholdScanRow` per ``(low, high)`` pair, with per-group
counts, scores, refused IDs, gray/high counts, and the estimated model calls,
tokens, cost and latency.

The default selection policy (:func:`select_threshold`) is:

1. Hard constraint: answerable false refusals stay within
   ``max_false_refusal_rate`` (default 5%, which allows at most 1 of 24 on the
   current dev split) and within ``max_false_refusals`` when explicitly given.
2. ``prefer_zero_false_refusals=True`` (default): a candidate with 0 false
   refusals always beats one with 1+ false refusals, even when the latter
   intercepts more out-of-domain questions.
3. Among candidates tied on that preference, maximize the out-of-domain early
   refusal rate, then the topic-missing rate, then the conflict rate.
4. Tie-breakers: fewer false refusals, more total early refusals (more calls /
   tokens / cost avoided), lower ``low`` (more conservative for unseen
   scores), lower ``high`` (narrower gray zone).

If no zero-false-refusal candidate is feasible, the best candidate within the
hard limit is selected.  If no candidate is feasible at all, or there are no
scored records, the gate cannot be calibrated: the selection status explains
why and no ``low``/``high`` is returned, so the gate should stay disabled.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

GATE_GROUPS: tuple[str, ...] = (
    "answerable",
    "topic_missing",
    "conflict",
    "out_of_domain",
)
ANSWERABLE = "answerable"
TOPIC_MISSING = "topic_missing"
CONFLICT = "conflict"
OUT_OF_DOMAIN = "out_of_domain"

DECISION_REFUSE = "refuse"
DECISION_GRAY = "gray"
DECISION_PROCEED = "proceed"
DECISION_NO_SCORE = "no_score"

DEFAULT_MAX_FALSE_REFUSAL_RATE = 0.05
SCHEMA_VERSION = "gate-calibration-v1"

BOUNDARY_SEMANTICS: dict[str, str] = {
    "refuse": "score < low: fixed refusal; the answer model is not called (0 tokens, 0 cost)",
    "gray": "low <= score < high: hand over to the existing evidence-constrained flow; counted as a model call in estimates",
    "proceed": "score >= high: proceed as usual; counted as a model call in estimates",
    "no_score": "score is None (missing score or empty library): never refused by the gate; the original flow continues; counted as a baseline model call when baseline_model_called is not False",
    "equality": "score equal to low is NOT refused; score equal to high is NOT gray",
    "high_equals_low": "when high == low the gray zone is empty and score >= low proceeds",
}

ESTIMATE_BASIS = (
    "Tokens/cost/latency are estimates from baseline per-question records. "
    "Refused records are estimated to spend 0 model tokens/cost and to take "
    "retrieval_latency_ms (0 when absent) instead of baseline latency_ms; "
    "non-refused records keep baseline values. model_calls counts records not "
    "refused by the gate whose baseline_model_called is not False; "
    "baseline_model_calls counts baseline_model_called records. Missing data "
    "is counted in *_missing_records and flagged by *_complete. Actual gate-on "
    "measurements are produced by evals/scripts/evidence_gate_eval.py."
)


def _jsonable(value: Any) -> Any:
    """Recursively convert tuples to lists so ``to_dict`` is JSON-native."""
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Input records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateRecord:
    """One per-question calibration record (baseline measurements + score)."""

    id: str
    group: str
    score: float | None = None
    tokens: int | None = None
    cost: float | None = None
    latency_ms: float | None = None
    retrieval_latency_ms: float | None = None
    baseline_model_called: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def _coerce_finite_float(
    value: Any,
    label: str,
    *,
    allow_none: bool = False,
    minimum: float | None = None,
) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{label} must be a finite number, got None")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{label} must be a finite number, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {value!r}")
    return number


def _coerce_tokens(value: Any, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(
            f"{label} must be a non-negative integer, got {value!r}"
        )
    if isinstance(value, int):
        if value < 0:
            raise ValueError(
                f"{label} must be a non-negative integer, got {value!r}"
            )
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        if value < 0:
            raise ValueError(
                f"{label} must be a non-negative integer, got {value!r}"
            )
        return int(value)
    raise ValueError(
        f"{label} must be a non-negative integer, got {value!r}"
    )


def _coerce_record(raw: Any, position: int) -> GateRecord:
    label = f"record at index {position}"
    if isinstance(raw, GateRecord):
        raw = raw.to_dict()
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{label} must be a mapping or GateRecord, "
            f"got {type(raw).__name__}"
        )
    if "id" not in raw or raw["id"] is None:
        raise ValueError(f"{label} is missing 'id'")
    record_id = str(raw["id"])
    if not record_id.strip():
        raise ValueError(f"{label} has an empty 'id'")
    label = f"record {record_id!r}"

    if "group" not in raw or raw["group"] is None:
        raise ValueError(f"{label} is missing 'group'")
    group = raw["group"]
    if not isinstance(group, str) or group not in GATE_GROUPS:
        raise ValueError(
            f"{label} has invalid group {group!r}; expected one of "
            + ", ".join(GATE_GROUPS)
        )

    score = _coerce_finite_float(
        raw.get("score"),
        f"{label} score",
        allow_none=True,
    )
    tokens = _coerce_tokens(raw.get("tokens"), f"{label} tokens")
    cost = _coerce_finite_float(
        raw.get("cost"),
        f"{label} cost",
        allow_none=True,
        minimum=0.0,
    )
    if "latency_ms" in raw and raw["latency_ms"] is not None:
        raw_latency = raw["latency_ms"]
    else:
        raw_latency = raw.get("latency")
    latency_ms = _coerce_finite_float(
        raw_latency,
        f"{label} latency_ms/latency",
        allow_none=True,
        minimum=0.0,
    )
    retrieval_latency_ms = _coerce_finite_float(
        raw.get("retrieval_latency_ms"),
        f"{label} retrieval_latency_ms",
        allow_none=True,
        minimum=0.0,
    )
    baseline_model_called = raw.get("baseline_model_called")
    if baseline_model_called is not None and not isinstance(
        baseline_model_called,
        bool,
    ):
        raise ValueError(
            f"{label} baseline_model_called must be a bool or None"
        )
    raw_metadata = raw.get("metadata")
    if raw_metadata is None:
        metadata: dict[str, Any] = {}
    elif isinstance(raw_metadata, Mapping):
        metadata = dict(raw_metadata)
    else:
        raise ValueError(f"{label} metadata must be a mapping or None")

    return GateRecord(
        id=record_id,
        group=group,
        score=score,
        tokens=tokens,
        cost=cost,
        latency_ms=latency_ms,
        retrieval_latency_ms=retrieval_latency_ms,
        baseline_model_called=baseline_model_called,
        metadata=metadata,
    )


def coerce_gate_records(
    records: Iterable[GateRecord | Mapping[str, Any]],
) -> tuple[GateRecord, ...]:
    """Validate and normalise records; duplicate/invalid IDs raise."""
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise ValueError(
            "records must be an iterable of mappings or GateRecord"
        )
    try:
        iterator = iter(records)
    except TypeError as exc:
        raise ValueError(
            "records must be an iterable of mappings or GateRecord"
        ) from exc

    normalized: list[GateRecord] = []
    seen: set[str] = set()
    for position, raw in enumerate(iterator):
        record = _coerce_record(raw, position)
        if record.id in seen:
            raise ValueError(f"duplicate record id: {record.id!r}")
        seen.add(record.id)
        normalized.append(record)
    return tuple(normalized)


# ---------------------------------------------------------------------------
# Boundary decision helpers
# ---------------------------------------------------------------------------


def _validate_bounds(low: Any, high: Any) -> tuple[float, float]:
    low_value = _coerce_finite_float(low, "low")
    high_value = _coerce_finite_float(high, "high")
    assert low_value is not None and high_value is not None
    if high_value < low_value:
        raise ValueError(
            "high must be >= low, got "
            f"low={low_value!r}, high={high_value!r}"
        )
    return low_value, high_value


def _decision_for(
    score: float | None,
    low: float,
    high: float,
) -> str:
    if score is None:
        return DECISION_NO_SCORE
    if score < low:
        return DECISION_REFUSE
    if score < high:
        return DECISION_GRAY
    return DECISION_PROCEED


def gate_decision(score: float | None, low: float, high: float) -> str:
    """Return ``refuse`` / ``gray`` / ``proceed`` / ``no_score``.

    ``score < low`` refuses, ``low <= score < high`` is gray, ``score >= high``
    proceeds, and ``score is None`` (missing score / empty library) is
    ``no_score`` -- never a refusal.
    """
    low_value, high_value = _validate_bounds(low, high)
    if score is None:
        return DECISION_NO_SCORE
    score_value = _coerce_finite_float(score, "score")
    assert score_value is not None
    return _decision_for(score_value, low_value, high_value)


def should_refuse(score: float | None, low: float) -> bool:
    """Return whether the gate refuses the score (``score < low``).

    ``None`` (no score / empty library) is never refused.  This mirrors the
    app-side low-score rule so evaluation and runtime can share one boundary
    definition.
    """
    low_value = _coerce_finite_float(low, "low")
    assert low_value is not None
    if score is None:
        return False
    score_value = _coerce_finite_float(score, "score")
    assert score_value is not None
    return score_value < low_value


# ---------------------------------------------------------------------------
# Threshold candidates
# ---------------------------------------------------------------------------


def _dedupe_floats(values: Iterable[float]) -> tuple[float, ...]:
    seen: set[float] = set()
    result: list[float] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return tuple(result)


def _dedupe_pairs(
    pairs: Iterable[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    seen: set[tuple[float, float]] = set()
    result: list[tuple[float, float]] = []
    for pair in pairs:
        if pair not in seen:
            seen.add(pair)
            result.append(pair)
    return tuple(result)


def _as_threshold_list(value: Any, label: str) -> tuple[float, ...]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (_coerce_finite_float(value, label),)  # type: ignore[return-value]
    if value is None or isinstance(value, (str, bytes, Mapping)):
        raise ValueError(
            f"{label} must be a number or an iterable of numbers"
        )
    try:
        raw_values = list(value)
    except TypeError as exc:
        raise ValueError(
            f"{label} must be a number or an iterable of numbers"
        ) from exc
    return _dedupe_floats(
        _coerce_finite_float(item, f"{label}[{index}]")  # type: ignore[arg-type]
        for index, item in enumerate(raw_values)
    )


def _coerce_threshold_pair(pair: Any) -> tuple[float, float]:
    if isinstance(pair, (str, bytes, Mapping)):
        raise ValueError(
            "each threshold pair must be a (low, high) pair of numbers"
        )
    try:
        items = list(pair)
    except TypeError as exc:
        raise ValueError(
            "each threshold pair must be a (low, high) pair of numbers"
        ) from exc
    if len(items) != 2:
        raise ValueError(
            "each threshold pair must be a (low, high) pair of numbers, "
            f"got {len(items)} item(s)"
        )
    low_value = _coerce_finite_float(items[0], "threshold pair low")
    high_value = _coerce_finite_float(items[1], "threshold pair high")
    assert low_value is not None and high_value is not None
    if high_value < low_value:
        raise ValueError(
            "threshold pair must have high >= low, got "
            f"low={low_value!r}, high={high_value!r}"
        )
    return low_value, high_value


def _default_low_thresholds_for(
    records: tuple[GateRecord, ...],
) -> tuple[float, ...]:
    observed = sorted(
        {record.score for record in records if record.score is not None}
    )
    if not observed:
        return ()
    candidates: list[float] = list(observed)
    candidates.extend(
        (left + right) / 2.0
        for left, right in zip(observed, observed[1:])
    )
    above_max = observed[-1] + 1.0
    if not math.isfinite(above_max) or above_max <= observed[-1]:
        above_max = math.nextafter(observed[-1], math.inf)
    candidates.append(above_max)
    return tuple(sorted(set(candidates)))


def default_low_thresholds(
    records: Iterable[GateRecord | Mapping[str, Any]],
) -> tuple[float, ...]:
    """Return a complete default ``low`` candidate set derived from scores.

    Every distinct refusal set ``{score < low}`` is realised: each observed
    score, the midpoint between adjacent observed scores, and one value above
    the maximum (refuse-all).  The minimum observed score already realises
    "refuse none".  Returns ``()`` when there are no finite scores.
    """
    return _default_low_thresholds_for(coerce_gate_records(records))


def _build_pairs(
    records: tuple[GateRecord, ...],
    *,
    low_thresholds: Any,
    high_thresholds: Any,
    threshold_pairs: Any,
) -> tuple[tuple[float, float], ...]:
    if threshold_pairs is not None:
        if low_thresholds is not None or high_thresholds is not None:
            raise ValueError(
                "threshold_pairs cannot be combined with low_thresholds or "
                "high_thresholds"
            )
        if isinstance(threshold_pairs, (str, bytes, Mapping)):
            raise ValueError(
                "threshold_pairs must be an iterable of (low, high) pairs"
            )
        try:
            raw_pairs = list(threshold_pairs)
        except TypeError as exc:
            raise ValueError(
                "threshold_pairs must be an iterable of (low, high) pairs"
            ) from exc
        return _dedupe_pairs(
            _coerce_threshold_pair(pair) for pair in raw_pairs
        )

    if low_thresholds is None:
        lows = _default_low_thresholds_for(records)
    else:
        lows = _as_threshold_list(low_thresholds, "low_thresholds")
    if not lows:
        return ()

    if high_thresholds is None:
        return tuple((low, low) for low in lows)

    highs = _as_threshold_list(high_thresholds, "high_thresholds")
    if not highs:
        return ()
    pairs = [
        (low, high)
        for low in lows
        for high in highs
        if high >= low
    ]
    if not pairs:
        raise ValueError(
            "no valid threshold pairs: high must be >= low "
            f"(low range {min(lows)!r}..{max(lows)!r}, "
            f"high range {min(highs)!r}..{max(highs)!r})"
        )
    return _dedupe_pairs(pairs)


# ---------------------------------------------------------------------------
# Scan rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupScan:
    """Per-group outcome and score summary at one (low, high) pair."""

    group: str
    total: int
    scored: int
    no_score: int
    refused: int
    refused_ids: tuple[str, ...]
    gray: int
    high: int
    model_calls: int
    scores: tuple[float, ...]
    min_score: float | None
    max_score: float | None
    mean_score: float | None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class ThresholdScanRow:
    """Outcome of one ``(low, high)`` pair over all records."""

    low: float
    high: float
    groups: dict[str, GroupScan]
    refused_count: int
    false_refusal_count: int
    false_refusal_ids: tuple[str, ...]
    false_refusal_rate: float | None
    out_of_domain_intercept_count: int
    out_of_domain_intercept_ids: tuple[str, ...]
    out_of_domain_intercept_rate: float | None
    topic_missing_intercept_count: int
    topic_missing_intercept_ids: tuple[str, ...]
    topic_missing_intercept_rate: float | None
    conflict_intercept_count: int
    conflict_intercept_ids: tuple[str, ...]
    conflict_intercept_rate: float | None
    gray_count: int
    high_count: int
    no_score_count: int
    baseline_model_calls: int
    model_calls: int
    model_calls_saved: int
    tokens: int
    tokens_saved: int
    tokens_missing_records: int
    tokens_complete: bool
    cost: float
    cost_saved: float
    cost_missing_records: int
    cost_complete: bool
    latency_ms: float
    baseline_latency_ms: float
    latency_saved_ms: float
    latency_missing_records: int
    latency_complete: bool
    is_estimate: bool = True

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def _rate(count: int, total: int) -> float | None:
    return count / total if total else None


def _evaluate_records(
    records: tuple[GateRecord, ...],
    low: float,
    high: float,
) -> ThresholdScanRow:
    group_buckets: dict[str, dict[str, Any]] = {
        group: {
            "total": 0,
            "scored": 0,
            "no_score": 0,
            "refused": 0,
            "refused_ids": [],
            "gray": 0,
            "high": 0,
            "model_calls": 0,
            "scores": [],
        }
        for group in GATE_GROUPS
    }
    false_refusal_ids: list[str] = []
    out_of_domain_intercept_ids: list[str] = []
    topic_missing_intercept_ids: list[str] = []
    conflict_intercept_ids: list[str] = []
    refused_count = 0
    gray_count = 0
    high_count = 0
    no_score_count = 0
    baseline_model_calls = 0
    model_calls = 0
    tokens_spent = 0
    tokens_saved = 0
    tokens_missing = 0
    cost_spent = 0.0
    cost_saved = 0.0
    cost_missing = 0
    baseline_latency = 0.0
    refused_baseline_latency = 0.0
    refused_retrieval_latency = 0.0
    latency_missing = 0

    for record in records:
        decision = _decision_for(record.score, low, high)
        bucket = group_buckets[record.group]
        bucket["total"] += 1
        if record.score is None:
            bucket["no_score"] += 1
        else:
            bucket["scored"] += 1
            bucket["scores"].append(record.score)

        refused = decision == DECISION_REFUSE
        baseline_called = record.baseline_model_called is not False
        if baseline_called:
            baseline_model_calls += 1

        if refused:
            refused_count += 1
            bucket["refused"] += 1
            bucket["refused_ids"].append(record.id)
            if record.group == ANSWERABLE:
                false_refusal_ids.append(record.id)
            elif record.group == OUT_OF_DOMAIN:
                out_of_domain_intercept_ids.append(record.id)
            elif record.group == TOPIC_MISSING:
                topic_missing_intercept_ids.append(record.id)
            elif record.group == CONFLICT:
                conflict_intercept_ids.append(record.id)
        elif decision == DECISION_GRAY:
            gray_count += 1
            bucket["gray"] += 1
            if baseline_called:
                model_calls += 1
                bucket["model_calls"] += 1
        elif decision == DECISION_PROCEED:
            high_count += 1
            bucket["high"] += 1
            if baseline_called:
                model_calls += 1
                bucket["model_calls"] += 1
        else:  # DECISION_NO_SCORE: never refused; original flow continues
            no_score_count += 1
            if baseline_called:
                model_calls += 1
                bucket["model_calls"] += 1

        if not baseline_called:
            # Baseline never invoked the model (e.g. empty-context refusal):
            # no baseline spend and no gate-on saving to estimate.
            continue

        if record.tokens is None:
            tokens_missing += 1
        elif refused:
            tokens_saved += record.tokens
        else:
            tokens_spent += record.tokens

        if record.cost is None:
            cost_missing += 1
        elif refused:
            cost_saved += record.cost
        else:
            cost_spent += record.cost

        record_latency_missing = False
        if record.latency_ms is None:
            record_latency_missing = True
        else:
            baseline_latency += record.latency_ms
            if refused:
                refused_baseline_latency += record.latency_ms
        if refused:
            if record.retrieval_latency_ms is None:
                record_latency_missing = True
            else:
                refused_retrieval_latency += record.retrieval_latency_ms
        if record_latency_missing:
            latency_missing += 1

    groups: dict[str, GroupScan] = {}
    for group in GATE_GROUPS:
        bucket = group_buckets[group]
        scores = tuple(sorted(bucket["scores"]))
        mean_score = sum(scores) / len(scores) if scores else None
        groups[group] = GroupScan(
            group=group,
            total=bucket["total"],
            scored=bucket["scored"],
            no_score=bucket["no_score"],
            refused=bucket["refused"],
            refused_ids=tuple(bucket["refused_ids"]),
            gray=bucket["gray"],
            high=bucket["high"],
            model_calls=bucket["model_calls"],
            scores=scores,
            min_score=scores[0] if scores else None,
            max_score=scores[-1] if scores else None,
            mean_score=mean_score,
        )

    answerable_total = groups[ANSWERABLE].total
    out_of_domain_total = groups[OUT_OF_DOMAIN].total
    topic_missing_total = groups[TOPIC_MISSING].total
    conflict_total = groups[CONFLICT].total

    latency_saved_ms = refused_baseline_latency - refused_retrieval_latency
    estimated_latency_ms = baseline_latency - latency_saved_ms

    return ThresholdScanRow(
        low=low,
        high=high,
        groups=groups,
        refused_count=refused_count,
        false_refusal_count=len(false_refusal_ids),
        false_refusal_ids=tuple(false_refusal_ids),
        false_refusal_rate=_rate(len(false_refusal_ids), answerable_total),
        out_of_domain_intercept_count=len(out_of_domain_intercept_ids),
        out_of_domain_intercept_ids=tuple(out_of_domain_intercept_ids),
        out_of_domain_intercept_rate=_rate(
            len(out_of_domain_intercept_ids),
            out_of_domain_total,
        ),
        topic_missing_intercept_count=len(topic_missing_intercept_ids),
        topic_missing_intercept_ids=tuple(topic_missing_intercept_ids),
        topic_missing_intercept_rate=_rate(
            len(topic_missing_intercept_ids),
            topic_missing_total,
        ),
        conflict_intercept_count=len(conflict_intercept_ids),
        conflict_intercept_ids=tuple(conflict_intercept_ids),
        conflict_intercept_rate=_rate(
            len(conflict_intercept_ids),
            conflict_total,
        ),
        gray_count=gray_count,
        high_count=high_count,
        no_score_count=no_score_count,
        baseline_model_calls=baseline_model_calls,
        model_calls=model_calls,
        model_calls_saved=baseline_model_calls - model_calls,
        tokens=tokens_spent,
        tokens_saved=tokens_saved,
        tokens_missing_records=tokens_missing,
        tokens_complete=tokens_missing == 0,
        cost=cost_spent,
        cost_saved=cost_saved,
        cost_missing_records=cost_missing,
        cost_complete=cost_missing == 0,
        latency_ms=estimated_latency_ms,
        baseline_latency_ms=baseline_latency,
        latency_saved_ms=latency_saved_ms,
        latency_missing_records=latency_missing,
        latency_complete=latency_missing == 0,
        is_estimate=True,
    )


def evaluate_threshold(
    records: Iterable[GateRecord | Mapping[str, Any]],
    low: float,
    high: float,
) -> ThresholdScanRow:
    """Return the scan row for one ``(low, high)`` pair."""
    low_value, high_value = _validate_bounds(low, high)
    normalized = coerce_gate_records(records)
    return _evaluate_records(normalized, low_value, high_value)


def scan_thresholds(
    records: Iterable[GateRecord | Mapping[str, Any]],
    *,
    low_thresholds: Iterable[float] | float | None = None,
    high_thresholds: Iterable[float] | float | None = None,
    threshold_pairs: Iterable[tuple[float, float]] | None = None,
) -> tuple[ThresholdScanRow, ...]:
    """Scan every candidate ``(low, high)`` pair and return all rows.

    - ``low_thresholds``: candidate low values; ``None`` derives a complete
      candidate set from the observed scores (see :func:`default_low_thresholds`).
    - ``high_thresholds``: candidate gray-zone upper bounds.  ``None`` makes
      ``high == low`` for each low (single-threshold mode, empty gray zone).
      When provided, every pair with ``high >= low`` is scanned.
    - ``threshold_pairs``: explicit ``(low, high)`` pairs; cannot be combined
      with ``low_thresholds``/``high_thresholds``.
    """
    normalized = coerce_gate_records(records)
    pairs = _build_pairs(
        normalized,
        low_thresholds=low_thresholds,
        high_thresholds=high_thresholds,
        threshold_pairs=threshold_pairs,
    )
    return tuple(
        _evaluate_records(normalized, low, high)
        for low, high in pairs
    )


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ThresholdSelection:
    """Reviewable result of the threshold selection policy."""

    status: str
    row_index: int | None
    low: float | None
    high: float | None
    reason: str
    feasible_count: int
    candidate_count: int
    policy: dict[str, Any]

    @property
    def selected(self) -> bool:
        return self.row_index is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "selected": self.selected,
            "row_index": self.row_index,
            "low": self.low,
            "high": self.high,
            "reason": self.reason,
            "feasible_count": self.feasible_count,
            "candidate_count": self.candidate_count,
            "policy": _jsonable(self.policy),
        }


def _validate_max_false_refusal_rate(value: Any) -> float | None:
    if value is None:
        return None
    number = _coerce_finite_float(
        value,
        "max_false_refusal_rate",
    )
    assert number is not None
    if number < 0.0 or number > 1.0:
        raise ValueError(
            "max_false_refusal_rate must be between 0 and 1, "
            f"got {value!r}"
        )
    return number


def _validate_max_false_refusals(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            "max_false_refusals must be a non-negative integer or None, "
            f"got {value!r}"
        )
    return value


def _build_selection_policy(
    *,
    max_false_refusal_rate: Any,
    max_false_refusals: Any,
    prefer_zero_false_refusals: Any,
) -> dict[str, Any]:
    rate = _validate_max_false_refusal_rate(max_false_refusal_rate)
    count = _validate_max_false_refusals(max_false_refusals)
    if not isinstance(prefer_zero_false_refusals, bool):
        raise ValueError(
            "prefer_zero_false_refusals must be a bool, "
            f"got {prefer_zero_false_refusals!r}"
        )
    return {
        "max_false_refusal_rate": rate,
        "max_false_refusals": count,
        "prefer_zero_false_refusals": prefer_zero_false_refusals,
        "false_refusal_definition": (
            "answerable records whose score is not None and score < low; "
            "denominator = all answerable records"
        ),
        "hard_constraint": (
            "false_refusal_rate <= max_false_refusal_rate (when set) and "
            "false_refusal_count <= max_false_refusals (when set); a zero "
            "answerable denominator is treated as feasible"
        ),
        "objective": (
            "maximize out_of_domain early-refusal rate, then topic_missing, "
            "then conflict, within the hard constraint"
        ),
        "ranking_order": [
            "prefer 0 false refusals when prefer_zero_false_refusals is true",
            "higher out_of_domain interception rate",
            "higher topic_missing interception rate",
            "higher conflict interception rate",
            "fewer false refusals",
            "more total early refusals (more model calls / tokens / cost avoided)",
            "lower low (more conservative when observed outcomes tie)",
            "lower high (narrower gray zone when observed outcomes tie)",
        ],
    }


def _is_feasible(
    row: ThresholdScanRow,
    max_false_refusal_rate: float | None,
    max_false_refusals: int | None,
) -> bool:
    if (
        max_false_refusal_rate is not None
        and row.false_refusal_rate is not None
        and row.false_refusal_rate > max_false_refusal_rate + 1e-12
    ):
        return False
    if (
        max_false_refusals is not None
        and row.false_refusal_count > max_false_refusals
    ):
        return False
    return True


def _selection_key(
    row: ThresholdScanRow,
    *,
    prefer_zero_false_refusals: bool,
) -> tuple[float, ...]:
    return (
        1.0
        if prefer_zero_false_refusals and row.false_refusal_count == 0
        else 0.0,
        row.out_of_domain_intercept_rate
        if row.out_of_domain_intercept_rate is not None
        else -1.0,
        row.topic_missing_intercept_rate
        if row.topic_missing_intercept_rate is not None
        else -1.0,
        row.conflict_intercept_rate
        if row.conflict_intercept_rate is not None
        else -1.0,
        float(-row.false_refusal_count),
        float(row.refused_count),
        -row.low,
        -row.high,
    )


def _limit_text(
    max_false_refusal_rate: float | None,
    max_false_refusals: int | None,
    answerable_total: int,
) -> str:
    pieces: list[str] = []
    if max_false_refusal_rate is not None:
        allowed = (
            math.floor(max_false_refusal_rate * answerable_total + 1e-9)
            if answerable_total
            else 0
        )
        pieces.append(
            f"<= {max_false_refusal_rate:.2%} of answerable "
            f"({allowed}/{answerable_total} max)"
        )
    if max_false_refusals is not None:
        pieces.append(f"<= {max_false_refusals} false refusals")
    return " and ".join(pieces) if pieces else "no hard limit"


def _rate_text(count: int, total: int, rate: float | None) -> str:
    if total == 0 or rate is None:
        return f"{count}/{total} (n/a)"
    return f"{count}/{total} ({rate:.2%})"


def _row_summary(row: ThresholdScanRow) -> str:
    answerable_total = row.groups[ANSWERABLE].total
    return (
        f"false refusals {_rate_text(row.false_refusal_count, answerable_total, row.false_refusal_rate)}; "
        f"out_of_domain intercepted {_rate_text(row.out_of_domain_intercept_count, row.groups[OUT_OF_DOMAIN].total, row.out_of_domain_intercept_rate)}; "
        f"topic_missing intercepted {_rate_text(row.topic_missing_intercept_count, row.groups[TOPIC_MISSING].total, row.topic_missing_intercept_rate)}; "
        f"conflict intercepted {_rate_text(row.conflict_intercept_count, row.groups[CONFLICT].total, row.conflict_intercept_rate)}; "
        f"model calls {row.model_calls}/{row.baseline_model_calls} "
        f"(saved {row.model_calls_saved}); "
        f"estimated saved tokens={row.tokens_saved}, cost={row.cost_saved:.6f}, "
        f"latency_ms={row.latency_saved_ms:.1f}"
    )


def select_threshold(
    rows: Iterable[ThresholdScanRow],
    *,
    max_false_refusal_rate: float | None = DEFAULT_MAX_FALSE_REFUSAL_RATE,
    max_false_refusals: int | None = None,
    prefer_zero_false_refusals: bool = True,
) -> ThresholdSelection:
    """Select one scan row using the documented policy.

    Returns a :class:`ThresholdSelection`; ``status`` is ``selected`` when a
    threshold was chosen, otherwise one of ``no_candidates``,
    ``no_scored_records``, or ``no_feasible_candidate`` with a reviewable
    ``reason``.
    """
    policy = _build_selection_policy(
        max_false_refusal_rate=max_false_refusal_rate,
        max_false_refusals=max_false_refusals,
        prefer_zero_false_refusals=prefer_zero_false_refusals,
    )
    rate_limit = policy["max_false_refusal_rate"]
    count_limit = policy["max_false_refusals"]

    materialized = tuple(rows)
    for index, row in enumerate(materialized):
        if not isinstance(row, ThresholdScanRow):
            raise ValueError(
                f"rows[{index}] must be a ThresholdScanRow, "
                f"got {type(row).__name__}"
            )
    if not materialized:
        return ThresholdSelection(
            status="no_candidates",
            row_index=None,
            low=None,
            high=None,
            reason=(
                "no threshold rows to select from; pass low_thresholds or "
                "threshold_pairs, or provide scored records for automatic "
                "candidates"
            ),
            feasible_count=0,
            candidate_count=0,
            policy=policy,
        )

    first = materialized[0]
    answerable_total = first.groups[ANSWERABLE].total
    scored_total = sum(
        group.scored for group in first.groups.values()
    )
    feasible = [
        row
        for row in materialized
        if _is_feasible(row, rate_limit, count_limit)
    ]

    if scored_total == 0:
        return ThresholdSelection(
            status="no_scored_records",
            row_index=None,
            low=None,
            high=None,
            reason=(
                "no finite scores in records; every threshold produces the "
                "same decisions (no refusals); the gate cannot be calibrated "
                "and missing scores must not be refused -- keep the gate "
                "disabled or fall back to the existing flow"
            ),
            feasible_count=len(feasible),
            candidate_count=len(materialized),
            policy=policy,
        )

    if not feasible:
        limit_text = _limit_text(rate_limit, count_limit, answerable_total)
        best_relaxed = min(
            materialized,
            key=lambda row: (
                row.false_refusal_count,
                row.false_refusal_rate
                if row.false_refusal_rate is not None
                else 1.0,
                row.low,
                row.high,
            ),
        )
        return ThresholdSelection(
            status="no_feasible_candidate",
            row_index=None,
            low=None,
            high=None,
            reason=(
                "no candidate satisfies the false-refusal constraint "
                f"({limit_text}); minimum observed false refusals is "
                f"{best_relaxed.false_refusal_count}/{answerable_total} at "
                f"low={best_relaxed.low!r}, high={best_relaxed.high!r}; "
                "keep the gate disabled or widen the threshold range / raise "
                "the limit"
            ),
            feasible_count=0,
            candidate_count=len(materialized),
            policy=policy,
        )

    best = max(
        feasible,
        key=lambda row: _selection_key(
            row,
            prefer_zero_false_refusals=prefer_zero_false_refusals,
        ),
    )
    row_index = next(
        index
        for index, row in enumerate(materialized)
        if row is best
    )

    zero_feasible = any(
        row.false_refusal_count == 0 for row in feasible
    )
    if best.false_refusal_count == 0:
        target_note = "zero-false-refusal target met"
    elif prefer_zero_false_refusals and not zero_feasible:
        target_note = (
            "no zero-false-refusal candidate is feasible; selected the best "
            "candidate within the hard limit"
        )
    elif not prefer_zero_false_refusals:
        target_note = (
            "zero-false-refusal preference disabled; maximized interception "
            "within the hard limit"
        )
    else:
        target_note = "zero-false-refusal target not met"

    ranking_note = (
        "0 false refusals first, then out_of_domain interception, "
        "topic_missing, conflict, fewer false refusals, more early refusals, "
        "lower low, lower high"
        if prefer_zero_false_refusals
        else "out_of_domain interception, topic_missing, conflict, fewer "
        "false refusals, more early refusals, lower low, lower high"
    )
    limit_text = _limit_text(rate_limit, count_limit, answerable_total)
    reason = (
        f"selected low={best.low!r}, high={best.high!r}: "
        f"{_row_summary(best)}; "
        f"false-refusal limit {limit_text}; {target_note}; "
        f"chosen from {len(feasible)} feasible candidates of "
        f"{len(materialized)}; ranking: {ranking_note}."
    )
    return ThresholdSelection(
        status="selected",
        row_index=row_index,
        low=best.low,
        high=best.high,
        reason=reason,
        feasible_count=len(feasible),
        candidate_count=len(materialized),
        policy=policy,
    )


# ---------------------------------------------------------------------------
# Calibration result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreEntry:
    """One record's score in the result-level group score listing."""

    id: str
    score: float | None

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class GateCalibrationResult:
    """Complete scan, selection, and review metadata for one calibration."""

    schema_version: str
    score_type: str | None
    rows: tuple[ThresholdScanRow, ...]
    selection: ThresholdSelection
    record_count: int
    group_counts: dict[str, int]
    group_scores: dict[str, tuple[ScoreEntry, ...]]
    boundary_semantics: dict[str, str]
    estimate: bool
    estimate_basis: str
    metadata: dict[str, Any]

    @property
    def selected_row(self) -> ThresholdScanRow | None:
        index = self.selection.row_index
        return self.rows[index] if index is not None else None

    @property
    def selected_low(self) -> float | None:
        return self.selection.low

    @property
    def selected_high(self) -> float | None:
        return self.selection.high

    @property
    def selection_status(self) -> str:
        return self.selection.status

    def to_dict(self) -> dict[str, Any]:
        selected_row = self.selected_row
        return {
            "schema_version": self.schema_version,
            "score_type": self.score_type,
            "estimate": self.estimate,
            "estimate_basis": self.estimate_basis,
            "boundary_semantics": dict(self.boundary_semantics),
            "records": {
                "total": self.record_count,
                "group_counts": dict(self.group_counts),
            },
            "group_scores": {
                group: [entry.to_dict() for entry in entries]
                for group, entries in self.group_scores.items()
            },
            "selection_status": self.selection.status,
            "selected_low": self.selected_low,
            "selected_high": self.selected_high,
            "selected_row_index": self.selection.row_index,
            "selection": self.selection.to_dict(),
            "selected_row": (
                selected_row.to_dict()
                if selected_row is not None
                else None
            ),
            "rows": [row.to_dict() for row in self.rows],
            "metadata": _jsonable(self.metadata),
        }


def _group_scores(
    records: tuple[GateRecord, ...],
) -> dict[str, tuple[ScoreEntry, ...]]:
    return {
        group: tuple(
            ScoreEntry(id=record.id, score=record.score)
            for record in sorted(
                (record for record in records if record.group == group),
                key=lambda record: (
                    record.score is None,
                    record.score if record.score is not None else 0.0,
                    record.id,
                ),
            )
        )
        for group in GATE_GROUPS
    }


def calibrate_gate(
    records: Iterable[GateRecord | Mapping[str, Any]],
    *,
    low_thresholds: Iterable[float] | float | None = None,
    high_thresholds: Iterable[float] | float | None = None,
    threshold_pairs: Iterable[tuple[float, float]] | None = None,
    max_false_refusal_rate: float | None = DEFAULT_MAX_FALSE_REFUSAL_RATE,
    max_false_refusals: int | None = None,
    prefer_zero_false_refusals: bool = True,
    score_type: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> GateCalibrationResult:
    """Run the full threshold scan and selection in one call.

    This is the entry point intended for the gate evaluation script: build one
    record per question (``id``, ``group``, ``score`` plus optional baseline
    ``tokens``/``cost``/``latency_ms``/``retrieval_latency_ms``), then call
    ``calibrate_gate`` and serialise ``result.to_dict()`` to JSON.
    """
    policy = _build_selection_policy(
        max_false_refusal_rate=max_false_refusal_rate,
        max_false_refusals=max_false_refusals,
        prefer_zero_false_refusals=prefer_zero_false_refusals,
    )
    rate_limit = policy["max_false_refusal_rate"]
    count_limit = policy["max_false_refusals"]
    if score_type is not None and not isinstance(score_type, str):
        raise ValueError(
            f"score_type must be a string or None, got {score_type!r}"
        )
    if metadata is None:
        metadata_dict: dict[str, Any] = {}
    elif isinstance(metadata, Mapping):
        metadata_dict = dict(metadata)
    else:
        raise ValueError("metadata must be a mapping or None")

    normalized = coerce_gate_records(records)
    group_counts = {
        group: sum(1 for record in normalized if record.group == group)
        for group in GATE_GROUPS
    }
    group_scores = _group_scores(normalized)

    if not normalized:
        rows: tuple[ThresholdScanRow, ...] = ()
        selection = ThresholdSelection(
            status="no_records",
            row_index=None,
            low=None,
            high=None,
            reason=(
                "no records provided; nothing to calibrate; keep the gate "
                "disabled"
            ),
            feasible_count=0,
            candidate_count=0,
            policy=policy,
        )
    else:
        pairs = _build_pairs(
            normalized,
            low_thresholds=low_thresholds,
            high_thresholds=high_thresholds,
            threshold_pairs=threshold_pairs,
        )
        rows = tuple(
            _evaluate_records(normalized, low, high)
            for low, high in pairs
        )
        if not rows:
            scored_total = sum(
                1 for record in normalized if record.score is not None
            )
            if scored_total == 0:
                selection = ThresholdSelection(
                    status="no_scored_records",
                    row_index=None,
                    low=None,
                    high=None,
                    reason=(
                        "no finite scores in records; every threshold produces "
                        "the same decisions (no refusals); the gate cannot be "
                        "calibrated and missing scores must not be refused -- "
                        "keep the gate disabled or fall back to the existing "
                        "flow"
                    ),
                    feasible_count=0,
                    candidate_count=0,
                    policy=policy,
                )
            else:
                selection = ThresholdSelection(
                    status="no_candidates",
                    row_index=None,
                    low=None,
                    high=None,
                    reason=(
                        "no threshold candidates were produced; pass "
                        "low_thresholds/threshold_pairs or provide scored "
                        "records for automatic candidates"
                    ),
                    feasible_count=0,
                    candidate_count=0,
                    policy=policy,
                )
        else:
            selection = select_threshold(
                rows,
                max_false_refusal_rate=rate_limit,
                max_false_refusals=count_limit,
                prefer_zero_false_refusals=prefer_zero_false_refusals,
            )

    return GateCalibrationResult(
        schema_version=SCHEMA_VERSION,
        score_type=score_type,
        rows=rows,
        selection=selection,
        record_count=len(normalized),
        group_counts=group_counts,
        group_scores=group_scores,
        boundary_semantics=dict(BOUNDARY_SEMANTICS),
        estimate=True,
        estimate_basis=ESTIMATE_BASIS,
        metadata=metadata_dict,
    )


def load_gate_records(
    path: str | Path,
) -> tuple[GateRecord, ...]:
    """Load calibration records from a JSONL file or a JSON array file."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return ()
    if stripped.startswith("["):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{file_path}: invalid JSON: {exc.msg}"
            ) from exc
        if not isinstance(payload, list):
            raise ValueError(
                f"{file_path}: expected a JSON array of records"
            )
        return coerce_gate_records(payload)

    raw_records: list[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{file_path}:{line_number}: invalid JSON: {exc.msg}"
            ) from exc
        raw_records.append(payload)
    return coerce_gate_records(raw_records)
