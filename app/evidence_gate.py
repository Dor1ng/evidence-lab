"""Pre-answer evidence sufficiency gate using raw retrieval scores.

The gate is deliberately independent of candidate-set min-max scores.  It
reads the raw cross-encoder score produced by task 01 when that reranker
actually ran, and otherwise the raw vector similarity retained on each hit.
Missing scores, a rerank fallback, or missing thresholds keep the existing
evidence-constrained answer flow unchanged.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

from app.config import Settings
from app.models import RetrievalHit, RetrievalTrace


GATE_DECISIONS = {
    "refuse",
    "gray",
    "answer",
    "skipped_missing_score",
    "skipped_missing_threshold",
    "skipped_invalid_threshold",
    "skipped_fallback",
    "empty_context",
}


def evaluate_evidence_gate(
    trace: RetrievalTrace,
    settings: Settings,
) -> dict[str, Any] | None:
    """Return the gate record for one trace, or ``None`` when disabled.

    The returned mapping always has ``enabled=True`` and
    ``model_called=False``; the answer service updates ``model_called`` once
    it knows whether the answer model was invoked.
    """
    if not settings.evidence_gate_enabled:
        return None

    requested_mode = str(
        trace.config.get(
            "rerank_mode",
            settings.rerank_mode,
        )
    )
    effective_mode = str(
        trace.config.get(
            "effective_rerank_mode",
            requested_mode,
        )
    )
    fallback = bool(
        trace.config.get("rerank_fallback", False)
        or (
            requested_mode == "cross_encoder"
            and effective_mode != "cross_encoder"
        )
    )
    base: dict[str, Any] = {
        "enabled": True,
        "requested_rerank_mode": requested_mode,
        "effective_rerank_mode": effective_mode,
        "rerank_fallback": fallback,
        "score_source": None,
        "score": None,
        "score_aggregation": None,
        "score_hit_chunk_id": None,
        "low_threshold": None,
        "high_threshold": None,
        "threshold_version": settings.evidence_gate_threshold_version,
        "decision": "empty_context",
        "model_called": False,
        "reason": "no_selected_evidence",
    }

    if not trace.selected_hits:
        return base

    requested_source = settings.evidence_gate_score_source
    score_source: str | None
    source_skip_reason: str | None = None
    if requested_source == "vector":
        score_source = "vector"
    elif requested_source == "cross_encoder":
        score_source = (
            "cross_encoder" if effective_mode == "cross_encoder" else None
        )
        if score_source is None:
            source_skip_reason = (
                "cross-encoder score unavailable; "
                "keeping the original answer flow"
            )
    else:  # auto
        if effective_mode == "cross_encoder":
            score_source = "cross_encoder"
        elif requested_mode == "cross_encoder":
            # A cross-encoder request that fell back or did not run must not
            # silently switch to a vector threshold calibrated for another
            # score scale.
            score_source = None
            source_skip_reason = (
                "cross-encoder score unavailable; "
                "keeping the original answer flow"
            )
        elif effective_mode == "linear":
            score_source = "vector"
        else:
            # The vector profile was calibrated on rerank_mode=linear.
            # Applying it automatically to rrf/none would silently use a
            # threshold for a different selected-hit distribution.
            score_source = None
            source_skip_reason = (
                f"no calibrated gate profile for rerank mode "
                f"{effective_mode}; use linear or set an explicit vector "
                "score source"
            )

    if fallback:
        return {
            **base,
            "score_source": score_source,
            "decision": "skipped_fallback",
            "reason": "cross-encoder fallback; keeping the original answer flow",
        }
    if score_source is None:
        return {
            **base,
            "decision": "skipped_missing_score",
            "reason": source_skip_reason
            or (
                "cross-encoder score unavailable; "
                "keeping the original answer flow"
            ),
        }

    score, hit_chunk_id, score_error = _gate_score(
        trace.selected_hits,
        score_source,
    )
    low, high = _resolve_thresholds(settings, score_source)
    thresholds = {
        "score_source": score_source,
        "score": score,
        "score_aggregation": "max_selected_raw" if score is not None else None,
        "score_hit_chunk_id": hit_chunk_id,
        "low_threshold": low,
        "high_threshold": high,
    }
    if score_error is not None or score is None:
        return {
            **base,
            **thresholds,
            "decision": "skipped_missing_score",
            "reason": score_error or "no raw score on selected evidence",
        }
    if low is None:
        return {
            **base,
            **thresholds,
            "decision": "skipped_missing_threshold",
            "reason": "evidence gate threshold is not configured",
        }
    if high is None:
        high = low
    if high < low:
        return {
            **base,
            **thresholds,
            "decision": "skipped_invalid_threshold",
            "reason": "high threshold is below low threshold",
        }

    if score < low:
        decision = "refuse"
        reason = "raw score is below the low threshold"
    elif score < high:
        decision = "gray"
        reason = "raw score is inside the grey zone"
    else:
        decision = "answer"
        reason = "raw score is at or above the high threshold"

    return {
        **base,
        "score_source": score_source,
        "score": score,
        "score_aggregation": "max_selected_raw",
        "score_hit_chunk_id": hit_chunk_id,
        "low_threshold": low,
        "high_threshold": high,
        "decision": decision,
        "reason": reason,
    }


def _gate_score(
    hits: list[RetrievalHit],
    score_source: str,
) -> tuple[float | None, str | None, str | None]:
    """Return ``(max raw score, chunk_id, error)`` for selected evidence."""
    if score_source == "cross_encoder":
        values: list[tuple[float, str]] = []
        for hit in hits:
            raw = hit.metadata.get("rerank_raw_score")
            if raw is None:
                return (
                    None,
                    None,
                    "selected evidence is missing the cross-encoder raw score",
                )
            try:
                score = float(raw)
            except (TypeError, ValueError):
                return (
                    None,
                    None,
                    "selected evidence has a non-numeric cross-encoder score",
                )
            if not isfinite(score):
                return (
                    None,
                    None,
                    "selected evidence has a non-finite cross-encoder score",
                )
            values.append((score, hit.chunk.chunk_id))
    else:
        values = []
        for hit in hits:
            raw = hit.metadata.get("vector_score")
            if raw is None:
                continue
            try:
                score = float(raw)
            except (TypeError, ValueError):
                continue
            if isfinite(score):
                values.append((score, hit.chunk.chunk_id))
        if not values:
            return (
                None,
                None,
                "selected evidence is missing raw vector similarity",
            )

    best_score, best_chunk_id = max(
        values,
        key=lambda item: (item[0], item[1]),
    )
    return best_score, best_chunk_id, None


def _resolve_thresholds(
    settings: Settings,
    score_source: str,
) -> tuple[float | None, float | None]:
    generic_low = settings.evidence_gate_low_threshold
    generic_high = settings.evidence_gate_high_threshold
    if score_source == "cross_encoder":
        source_low = settings.evidence_gate_cross_encoder_low_threshold
        source_high = settings.evidence_gate_cross_encoder_high_threshold
    else:
        source_low = settings.evidence_gate_vector_low_threshold
        source_high = settings.evidence_gate_vector_high_threshold
    # Override field-by-field: setting only the generic low keeps the
    # configured per-source high (and vice versa) instead of silently
    # collapsing the grey zone or dropping the low threshold.
    low = generic_low if generic_low is not None else source_low
    high = generic_high if generic_high is not None else source_high
    return low, high


def mark_model_called(gate: dict[str, Any], *, called: bool) -> dict[str, Any]:
    """Return a copy of ``gate`` with the model-call flag recorded."""
    return {**gate, "model_called": called}
