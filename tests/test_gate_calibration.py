"""Offline tests for evals.gate_calibration (task 02)."""

from __future__ import annotations

import json

import pytest

from evals.gate_calibration import (
    ANSWERABLE,
    BOUNDARY_SEMANTICS,
    CONFLICT,
    DEFAULT_MAX_FALSE_REFUSAL_RATE,
    DECISION_GRAY,
    DECISION_NO_SCORE,
    DECISION_PROCEED,
    DECISION_REFUSE,
    ESTIMATE_BASIS,
    GATE_GROUPS,
    OUT_OF_DOMAIN,
    SCHEMA_VERSION,
    TOPIC_MISSING,
    GateRecord,
    calibrate_gate,
    coerce_gate_records,
    default_low_thresholds,
    evaluate_threshold,
    gate_decision,
    load_gate_records,
    scan_thresholds,
    select_threshold,
    should_refuse,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def rec(
    record_id: str,
    group: str,
    score: float | None,
    **extra: object,
) -> dict:
    return {"id": record_id, "group": group, "score": score, **extra}


def dev_like_records() -> list[dict]:
    """Mirror the 24 answerable / 3 topic-missing / 2 conflict / 4 OOD dev shape.

    Answerable: 23 at 0.60 and 1 at 0.35.  Out-of-domain: 0.20, 0.30, 0.40,
    0.45.  Topic-missing: 0.22, 0.28, 0.55.  Conflict: 0.33, 0.70.
    """
    records: list[dict] = []
    for index in range(1, 24):
        records.append(
            rec(
                f"A{index:02d}",
                ANSWERABLE,
                0.60,
                tokens=100,
                cost=0.01,
                latency_ms=1000.0,
                retrieval_latency_ms=100.0,
            )
        )
    records.append(
        rec(
            "A24",
            ANSWERABLE,
            0.35,
            tokens=100,
            cost=0.01,
            latency_ms=1000.0,
            retrieval_latency_ms=100.0,
        )
    )
    for index, score in enumerate([0.20, 0.30, 0.40, 0.45], start=1):
        records.append(
            rec(
                f"O{index}",
                OUT_OF_DOMAIN,
                score,
                tokens=80,
                cost=0.008,
                latency_ms=800.0,
                retrieval_latency_ms=80.0,
            )
        )
    for index, score in enumerate([0.22, 0.28, 0.55], start=1):
        records.append(
            rec(
                f"T{index}",
                TOPIC_MISSING,
                score,
                tokens=90,
                cost=0.009,
                latency_ms=900.0,
                retrieval_latency_ms=90.0,
            )
        )
    for index, score in enumerate([0.33, 0.70], start=1):
        records.append(
            rec(
                f"C{index}",
                CONFLICT,
                score,
                tokens=70,
                cost=0.007,
                latency_ms=700.0,
                retrieval_latency_ms=70.0,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Boundary semantics
# ---------------------------------------------------------------------------


def test_gate_decision_boundaries_and_equality() -> None:
    assert gate_decision(0.399, 0.4, 0.6) == DECISION_REFUSE
    assert gate_decision(0.4, 0.4, 0.6) == DECISION_GRAY
    assert gate_decision(0.599, 0.4, 0.6) == DECISION_GRAY
    assert gate_decision(0.6, 0.4, 0.6) == DECISION_PROCEED
    assert gate_decision(0.7, 0.4, 0.6) == DECISION_PROCEED
    assert gate_decision(None, 0.4, 0.6) == DECISION_NO_SCORE
    assert gate_decision(0.4, low=0.4, high=0.6) == DECISION_GRAY
    assert gate_decision(None, low=0.4, high=0.6) == DECISION_NO_SCORE

    # high == low: no gray zone; a score equal to low proceeds.
    assert gate_decision(0.399, 0.4, 0.4) == DECISION_REFUSE
    assert gate_decision(0.4, 0.4, 0.4) == DECISION_PROCEED
    assert gate_decision(0.5, 0.4, 0.4) == DECISION_PROCEED
    assert gate_decision(None, 0.4, 0.4) == DECISION_NO_SCORE


def test_should_refuse_matches_strict_less_than_rule() -> None:
    assert should_refuse(0.399, 0.4) is True
    assert should_refuse(0.4, 0.4) is False
    assert should_refuse(0.401, 0.4) is False
    assert should_refuse(0.4, low=0.4) is False
    # No score (missing score or empty library) is never refused.
    assert should_refuse(None, 0.4) is False
    assert should_refuse(None, 100.0) is False
    assert should_refuse(-0.5, 0.0) is True


def test_gate_decision_rejects_invalid_thresholds_and_scores() -> None:
    with pytest.raises(ValueError, match="high must be >= low"):
        gate_decision(0.5, 0.6, 0.4)
    with pytest.raises(ValueError, match="low must be finite"):
        gate_decision(0.5, float("nan"), 0.6)
    with pytest.raises(ValueError, match="high must be finite"):
        gate_decision(0.5, 0.4, float("inf"))
    with pytest.raises(ValueError, match="score must be finite"):
        gate_decision(float("nan"), 0.4, 0.6)
    with pytest.raises(ValueError, match="score must be finite"):
        gate_decision(float("inf"), 0.4, 0.6)
    with pytest.raises(ValueError, match="score must be a finite number"):
        gate_decision("0.5", 0.4, 0.6)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="score must be a finite number"):
        gate_decision(True, 0.4, 0.6)  # bool is not accepted
    with pytest.raises(ValueError, match="low must be finite"):
        should_refuse(0.5, float("nan"))
    with pytest.raises(ValueError, match="score must be finite"):
        should_refuse(float("nan"), 0.4)


# ---------------------------------------------------------------------------
# Hand-computed scan rows and estimates
# ---------------------------------------------------------------------------


def test_evaluate_threshold_hand_computed_row() -> None:
    records = [
        rec(
            "A1",
            ANSWERABLE,
            0.80,
            tokens=100,
            cost=0.01,
            latency_ms=1000.0,
            retrieval_latency_ms=100.0,
        ),
        rec(
            "A2",
            ANSWERABLE,
            0.40,
            tokens=200,
            cost=0.02,
            latency_ms=2000.0,
            retrieval_latency_ms=200.0,
        ),
        rec(
            "N1",
            ANSWERABLE,
            None,
            tokens=80,
            cost=0.008,
            latency_ms=800.0,
            retrieval_latency_ms=80.0,
        ),
        rec(
            "T1",
            TOPIC_MISSING,
            0.30,
            tokens=50,
            cost=0.005,
            latency_ms=500.0,
            retrieval_latency_ms=50.0,
        ),
        rec(
            "C1",
            CONFLICT,
            0.50,
            tokens=60,
            cost=0.006,
            latency_ms=600.0,
            retrieval_latency_ms=60.0,
        ),
        rec(
            "O1",
            OUT_OF_DOMAIN,
            0.20,
            tokens=40,
            cost=0.004,
            latency_ms=400.0,
            retrieval_latency_ms=40.0,
        ),
        rec(
            "O2",
            OUT_OF_DOMAIN,
            0.90,
            tokens=70,
            cost=0.007,
            latency_ms=700.0,
            retrieval_latency_ms=70.0,
        ),
    ]

    row = evaluate_threshold(records, 0.5, 0.7)

    assert row.low == 0.5
    assert row.high == 0.7
    assert row.refused_count == 3
    assert row.false_refusal_count == 1
    assert row.false_refusal_ids == ("A2",)
    assert row.false_refusal_rate == pytest.approx(1 / 3)
    assert row.out_of_domain_intercept_count == 1
    assert row.out_of_domain_intercept_ids == ("O1",)
    assert row.out_of_domain_intercept_rate == pytest.approx(0.5)
    assert row.topic_missing_intercept_count == 1
    assert row.topic_missing_intercept_ids == ("T1",)
    assert row.topic_missing_intercept_rate == pytest.approx(1.0)
    assert row.conflict_intercept_count == 0
    assert row.conflict_intercept_ids == ()
    assert row.conflict_intercept_rate == pytest.approx(0.0)
    assert row.gray_count == 1
    assert row.high_count == 2
    assert row.no_score_count == 1

    assert row.baseline_model_calls == 7
    assert row.model_calls == 4  # A1, C1, N1 (no score), O2
    assert row.model_calls_saved == 3
    assert row.tokens == 310
    assert row.tokens_saved == 290
    assert row.tokens_missing_records == 0
    assert row.tokens_complete is True
    assert row.cost == pytest.approx(0.031)
    assert row.cost_saved == pytest.approx(0.029)
    assert row.cost_missing_records == 0
    assert row.cost_complete is True
    assert row.latency_ms == pytest.approx(3390.0)
    assert row.baseline_latency_ms == pytest.approx(6000.0)
    assert row.latency_saved_ms == pytest.approx(2610.0)
    assert row.latency_missing_records == 0
    assert row.latency_complete is True
    assert row.is_estimate is True

    assert set(row.groups) == set(GATE_GROUPS)
    answerable = row.groups[ANSWERABLE]
    assert (
        answerable.total,
        answerable.scored,
        answerable.no_score,
        answerable.refused,
        answerable.gray,
        answerable.high,
        answerable.model_calls,
    ) == (3, 2, 1, 1, 0, 1, 2)
    assert answerable.refused_ids == ("A2",)
    assert answerable.scores == (0.4, 0.8)
    assert answerable.min_score == 0.4
    assert answerable.max_score == 0.8
    assert answerable.mean_score == pytest.approx(0.6)

    topic = row.groups[TOPIC_MISSING]
    assert (topic.total, topic.refused, topic.refused_ids, topic.model_calls) == (
        1,
        1,
        ("T1",),
        0,
    )
    assert topic.scores == (0.3,)

    conflict = row.groups[CONFLICT]
    assert (
        conflict.total,
        conflict.refused,
        conflict.gray,
        conflict.high,
        conflict.model_calls,
    ) == (1, 0, 1, 0, 1)
    assert conflict.scores == (0.5,)

    ood = row.groups[OUT_OF_DOMAIN]
    assert (
        ood.total,
        ood.refused,
        ood.refused_ids,
        ood.high,
        ood.model_calls,
    ) == (2, 1, ("O1",), 1, 1)
    assert ood.scores == (0.2, 0.9)
    assert ood.mean_score == pytest.approx(0.55)

    payload = row.to_dict()
    assert payload["low"] == 0.5
    assert payload["false_refusal_ids"] == ["A2"]
    assert payload["groups"][ANSWERABLE]["scores"] == [0.4, 0.8]
    assert json.loads(json.dumps(payload, allow_nan=False))["high"] == 0.7


def test_equal_low_and_high_has_no_gray_zone() -> None:
    records = [
        rec("A1", ANSWERABLE, 0.50),
        rec("A2", ANSWERABLE, 0.49),
        rec("T1", TOPIC_MISSING, 0.50),
        rec("O1", OUT_OF_DOMAIN, 0.49),
    ]

    row = evaluate_threshold(records, 0.5, 0.5)

    assert row.gray_count == 0
    assert row.high_count == 2  # A1 and T1 are equal to low: not refused
    assert row.refused_count == 2
    assert row.false_refusal_ids == ("A2",)
    assert row.out_of_domain_intercept_ids == ("O1",)
    assert row.groups[TOPIC_MISSING].refused == 0
    assert row.groups[TOPIC_MISSING].high == 1
    assert row.model_calls == 2
    assert row.baseline_model_calls == 4
    assert row.model_calls_saved == 2


def test_missing_scores_are_never_refused() -> None:
    records = [
        rec("A1", ANSWERABLE, 0.8),
        rec("A2", ANSWERABLE, None),
        rec("T1", TOPIC_MISSING, 0.9),
        rec("O1", OUT_OF_DOMAIN, 0.1),
        rec("O2", OUT_OF_DOMAIN, None),
    ]

    # Even an absurdly high threshold cannot refuse a missing score.
    row = evaluate_threshold(records, 100.0, 100.0)

    assert row.no_score_count == 2
    assert row.refused_count == 3
    assert row.false_refusal_ids == ("A1",)
    assert row.topic_missing_intercept_ids == ("T1",)
    assert row.out_of_domain_intercept_ids == ("O1",)
    assert "A2" not in row.false_refusal_ids
    assert "O2" not in row.out_of_domain_intercept_ids
    assert row.model_calls == 2  # A2 and O2 still follow the original flow
    assert row.baseline_model_calls == 5
    assert row.model_calls_saved == 3
    assert row.groups[ANSWERABLE].no_score == 1
    assert row.groups[ANSWERABLE].refused_ids == ("A1",)
    assert row.groups[OUT_OF_DOMAIN].no_score == 1


def test_all_missing_scores_produce_no_refusals() -> None:
    records = [
        rec("A1", ANSWERABLE, None),
        rec("O1", OUT_OF_DOMAIN, None),
    ]

    row = evaluate_threshold(records, 0.5, 0.9)

    assert row.refused_count == 0
    assert row.false_refusal_count == 0
    assert row.false_refusal_rate == 0.0
    assert row.out_of_domain_intercept_count == 0
    assert row.out_of_domain_intercept_rate == 0.0
    assert row.gray_count == 0
    assert row.high_count == 0
    assert row.no_score_count == 2
    assert row.model_calls == 2
    assert row.groups[ANSWERABLE].scores == ()
    assert row.groups[ANSWERABLE].min_score is None
    assert row.groups[ANSWERABLE].max_score is None
    assert row.groups[ANSWERABLE].mean_score is None


def test_estimate_fields_and_missing_data_flags() -> None:
    records = [
        rec(
            "A1",
            ANSWERABLE,
            0.80,
            tokens=100,
            cost=0.01,
            latency_ms=1000.0,
            retrieval_latency_ms=100.0,
        ),
        rec(
            "A2",
            ANSWERABLE,
            0.30,
            tokens=None,
            cost=None,
            latency_ms=None,
            retrieval_latency_ms=None,
        ),
        rec(
            "A3",
            ANSWERABLE,
            0.80,
            tokens=None,
            cost=0.02,
            latency_ms=2000.0,
            retrieval_latency_ms=200.0,
        ),
        rec(
            "O1",
            OUT_OF_DOMAIN,
            0.20,
            tokens=50,
            cost=None,
            latency_ms=500.0,
            retrieval_latency_ms=None,
        ),
        rec(
            "N1",
            ANSWERABLE,
            None,
            tokens=10,
            cost=0.001,
            latency_ms=100.0,
            retrieval_latency_ms=100.0,
        ),
    ]

    row = evaluate_threshold(records, 0.4, 0.6)

    assert row.false_refusal_ids == ("A2",)
    assert row.out_of_domain_intercept_ids == ("O1",)
    assert row.model_calls == 3  # A1, A3, N1
    assert row.baseline_model_calls == 5
    assert row.model_calls_saved == 2

    # Known values are summed; missing values are counted, not invented.
    assert row.tokens == 110  # A1 100 + N1 10
    assert row.tokens_saved == 50  # O1 only
    assert row.tokens_missing_records == 2  # A2, A3
    assert row.tokens_complete is False

    assert row.cost == pytest.approx(0.031)  # A1 + A3 + N1
    assert row.cost_saved == 0.0
    assert row.cost_missing_records == 2  # A2, O1
    assert row.cost_complete is False

    assert row.baseline_latency_ms == pytest.approx(3600.0)
    assert row.latency_ms == pytest.approx(3100.0)
    assert row.latency_saved_ms == pytest.approx(500.0)
    assert row.latency_missing_records == 2  # A2 and O1
    assert row.latency_complete is False


def test_baseline_model_called_false_is_excluded_from_estimates() -> None:
    records = [
        rec(
            "NOCALL",
            ANSWERABLE,
            0.80,
            baseline_model_called=False,
            tokens=None,
            cost=None,
            latency_ms=None,
            retrieval_latency_ms=50.0,
        ),
        rec(
            "A1",
            ANSWERABLE,
            0.80,
            tokens=100,
            cost=0.01,
            latency_ms=1000.0,
            retrieval_latency_ms=100.0,
        ),
        rec(
            "O1",
            OUT_OF_DOMAIN,
            0.20,
            tokens=50,
            cost=0.005,
            latency_ms=500.0,
            retrieval_latency_ms=50.0,
        ),
    ]

    row = evaluate_threshold(records, 0.4, 0.6)

    assert row.baseline_model_calls == 2  # A1 and O1 only
    assert row.model_calls == 1  # A1
    assert row.model_calls_saved == 1
    assert row.tokens == 100
    assert row.tokens_saved == 50
    assert row.tokens_missing_records == 0
    assert row.tokens_complete is True
    assert row.cost == pytest.approx(0.01)
    assert row.cost_saved == pytest.approx(0.005)
    assert row.baseline_latency_ms == pytest.approx(1500.0)
    assert row.latency_ms == pytest.approx(1050.0)  # A1 1000 + O1 retrieval 50
    assert row.latency_saved_ms == pytest.approx(450.0)
    assert row.latency_missing_records == 0
    assert row.groups[ANSWERABLE].model_calls == 1


# ---------------------------------------------------------------------------
# Empty / missing data
# ---------------------------------------------------------------------------


def test_empty_records_are_safe() -> None:
    row = evaluate_threshold([], 0.4, 0.6)
    assert row.refused_count == 0
    assert row.false_refusal_rate is None
    assert row.out_of_domain_intercept_rate is None
    assert row.topic_missing_intercept_rate is None
    assert row.conflict_intercept_rate is None
    assert row.baseline_model_calls == 0
    assert row.model_calls == 0
    assert row.tokens == 0
    assert row.tokens_complete is True
    assert row.cost == 0.0
    assert row.cost_complete is True
    assert row.latency_ms == 0.0
    assert row.baseline_latency_ms == 0.0
    assert row.latency_saved_ms == 0.0
    assert row.latency_complete is True
    assert all(group.total == 0 for group in row.groups.values())
    assert all(group.scores == () for group in row.groups.values())

    rows = scan_thresholds([], low_thresholds=[0.4, 0.6])
    assert len(rows) == 2
    assert all(r.refused_count == 0 and r.model_calls == 0 for r in rows)
    assert scan_thresholds([]) == ()

    result = calibrate_gate([])
    assert result.rows == ()
    assert result.selection_status == "no_records"
    assert result.selected_row is None
    assert result.selected_low is None
    assert result.selected_high is None
    assert "no records" in result.selection.reason
    assert result.record_count == 0
    assert result.group_counts == {group: 0 for group in GATE_GROUPS}
    assert all(entries == () for entries in result.group_scores.values())
    payload = result.to_dict()
    assert payload["rows"] == []
    assert payload["selected_row"] is None
    assert json.loads(
        json.dumps(payload, allow_nan=False)
    )["selection_status"] == "no_records"


def test_default_low_thresholds_cover_every_cut_point() -> None:
    records = [
        rec("A", ANSWERABLE, 0.5),
        rec("O", OUT_OF_DOMAIN, 0.2),
        rec("B", ANSWERABLE, 0.8),
        rec("C", OUT_OF_DOMAIN, 0.5),
    ]
    assert default_low_thresholds(records) == pytest.approx(
        (0.2, 0.35, 0.5, 0.65, 0.8, 1.8)
    )
    assert default_low_thresholds([rec("N", ANSWERABLE, None)]) == ()
    assert default_low_thresholds([rec("A", ANSWERABLE, 0.5)]) == pytest.approx(
        (0.5, 1.5)
    )


# ---------------------------------------------------------------------------
# Selection policy
# ---------------------------------------------------------------------------


def test_auto_scan_selects_zero_false_low_and_respects_equality() -> None:
    records = [
        rec("A1", ANSWERABLE, 0.50),
        rec("A2", ANSWERABLE, 0.80),
        rec("O1", OUT_OF_DOMAIN, 0.20),
        rec("O2", OUT_OF_DOMAIN, 0.50),
    ]

    result = calibrate_gate(records)

    assert result.selection_status == "selected"
    assert result.selected_low == pytest.approx(0.35)
    assert result.selected_high == pytest.approx(0.35)
    row = result.selected_row
    assert row is not None
    assert row.false_refusal_count == 0
    # O2 has score 0.50: equal to low, so it is NOT refused.  A threshold
    # just above 0.50 would also refuse answerable A1 (0.50) and be infeasible.
    assert row.out_of_domain_intercept_ids == ("O1",)
    assert row.out_of_domain_intercept_rate == pytest.approx(0.5)
    assert row.topic_missing_intercept_rate is None
    assert row.conflict_intercept_rate is None
    assert len(result.rows) == 6

    aggressive = evaluate_threshold(records, 0.65, 0.65)
    assert aggressive.false_refusal_ids == ("A1",)
    assert aggressive.false_refusal_rate == pytest.approx(0.5)
    assert aggressive.out_of_domain_intercept_ids == ("O1", "O2")

    at_boundary = evaluate_threshold(records, 0.50, 0.50)
    assert at_boundary.false_refusal_count == 0
    assert at_boundary.out_of_domain_intercept_ids == ("O1",)


def test_dev_like_selection_prefers_zero_false_over_higher_interception() -> None:
    records = dev_like_records()

    result = calibrate_gate(
        records,
        score_type="vector_similarity",
        metadata={"split": "dev", "threshold_version": "v1"},
    )

    assert result.selection_status == "selected"
    assert result.selected_low == pytest.approx(0.34)
    assert result.selected_high == pytest.approx(0.34)
    row = result.selected_row
    assert row is not None
    assert row.false_refusal_count == 0
    assert row.false_refusal_ids == ()
    assert row.false_refusal_rate == 0.0
    assert row.out_of_domain_intercept_count == 2
    assert row.out_of_domain_intercept_ids == ("O1", "O2")
    assert row.topic_missing_intercept_ids == ("T1", "T2")
    assert row.conflict_intercept_ids == ("C1",)
    assert row.model_calls == 28
    assert row.baseline_model_calls == 33
    assert row.model_calls_saved == 5
    assert row.tokens_saved == 410
    assert row.cost_saved == pytest.approx(0.041)
    assert row.latency_saved_ms == pytest.approx(3690.0)

    # A candidate with 1 false refusal (within the 5% hard limit) can intercept
    # all four out-of-domain questions.  The default policy deliberately does
    # NOT choose it because 0 false refusals is preferred.
    aggressive = evaluate_threshold(records, 0.5, 0.5)
    assert aggressive.false_refusal_ids == ("A24",)
    assert aggressive.false_refusal_rate == pytest.approx(1 / 24)
    assert aggressive.false_refusal_rate <= DEFAULT_MAX_FALSE_REFUSAL_RATE
    assert aggressive.out_of_domain_intercept_count == 4
    assert row.out_of_domain_intercept_count == 2

    reason = result.selection.reason
    for fragment in [
        "selected low=",
        "false refusals 0/24 (0.00%)",
        "out_of_domain intercepted 2/4 (50.00%)",
        "topic_missing intercepted 2/3 (66.67%)",
        "conflict intercepted 1/2 (50.00%)",
        "model calls 28/33 (saved 5)",
        "1/24 max",
        "zero-false-refusal target met",
    ]:
        assert fragment in reason
    assert result.selection.policy["prefer_zero_false_refusals"] is True
    assert (
        result.selection.policy["max_false_refusal_rate"]
        == DEFAULT_MAX_FALSE_REFUSAL_RATE
    )
    assert result.score_type == "vector_similarity"
    assert result.metadata == {"split": "dev", "threshold_version": "v1"}


def test_relaxed_preference_allows_one_false_refusal_for_full_interception() -> None:
    records = dev_like_records()

    result = calibrate_gate(records, prefer_zero_false_refusals=False)

    assert result.selection_status == "selected"
    row = result.selected_row
    assert row is not None
    assert result.selected_low == pytest.approx(0.575)
    assert row.false_refusal_count == 1
    assert row.false_refusal_ids == ("A24",)
    assert row.false_refusal_rate == pytest.approx(1 / 24)
    assert row.out_of_domain_intercept_count == 4
    assert row.topic_missing_intercept_count == 3
    assert row.conflict_intercept_count == 1
    assert "zero-false-refusal preference disabled" in result.selection.reason


def test_one_false_refusal_is_allowed_but_two_are_rejected() -> None:
    one_false = [
        *[rec(f"A{index:02d}", ANSWERABLE, 0.60) for index in range(1, 24)],
        rec("A24", ANSWERABLE, 0.35),
        rec("O1", OUT_OF_DOMAIN, 0.20),
    ]
    allowed = calibrate_gate(one_false, low_thresholds=[0.40])
    assert allowed.selection_status == "selected"
    row = allowed.selected_row
    assert row is not None
    assert allowed.selected_low == 0.4
    assert row.false_refusal_count == 1
    assert row.false_refusal_rate == pytest.approx(1 / 24)
    assert row.out_of_domain_intercept_count == 1
    assert (
        "no zero-false-refusal candidate is feasible"
        in allowed.selection.reason
    )
    assert "1/24 (4.17%)" in allowed.selection.reason

    two_false = [
        *[rec(f"A{index:02d}", ANSWERABLE, 0.60) for index in range(1, 23)],
        rec("A23", ANSWERABLE, 0.35),
        rec("A24", ANSWERABLE, 0.38),
        rec("O1", OUT_OF_DOMAIN, 0.20),
    ]
    rejected = calibrate_gate(two_false, low_thresholds=[0.40])
    assert rejected.selection_status == "no_feasible_candidate"
    assert rejected.selected_row is None
    assert rejected.selected_low is None
    assert rejected.selected_high is None
    assert rejected.selection.feasible_count == 0
    assert rejected.selection.candidate_count == 1
    assert "2/24" in rejected.selection.reason
    assert "5.00%" in rejected.selection.reason

    # An explicit count limit can allow 2 false refusals, or reject them
    # independently of the rate limit.
    relaxed = calibrate_gate(
        two_false,
        low_thresholds=[0.40],
        max_false_refusal_rate=None,
        max_false_refusals=2,
    )
    assert relaxed.selection_status == "selected"
    assert relaxed.selected_row is not None
    assert relaxed.selected_row.false_refusal_count == 2
    assert "<= 2 false refusals" in relaxed.selection.reason

    still_rejected = calibrate_gate(
        two_false,
        low_thresholds=[0.40],
        max_false_refusals=1,
    )
    assert still_rejected.selection_status == "no_feasible_candidate"


def test_full_refusal_row_and_selection() -> None:
    records = dev_like_records()

    row = evaluate_threshold(records, 1.7, 1.7)
    assert row.refused_count == 33
    assert row.false_refusal_count == 24
    assert row.false_refusal_rate == pytest.approx(1.0)
    assert row.out_of_domain_intercept_count == 4
    assert row.out_of_domain_intercept_rate == pytest.approx(1.0)
    assert row.topic_missing_intercept_count == 3
    assert row.conflict_intercept_count == 2
    assert row.gray_count == 0
    assert row.high_count == 0
    assert row.no_score_count == 0
    assert row.model_calls == 0
    assert row.model_calls_saved == 33
    assert row.tokens == 0
    assert row.tokens_saved == 3130
    assert row.cost == 0.0
    assert row.cost_saved == pytest.approx(0.313)
    assert row.latency_ms == pytest.approx(3130.0)  # retrieval only
    assert row.baseline_latency_ms == pytest.approx(31300.0)
    assert row.latency_saved_ms == pytest.approx(28170.0)

    result = calibrate_gate(records, low_thresholds=[1.7])
    assert result.selection_status == "no_feasible_candidate"
    assert result.selected_row is None
    assert "24/24" in result.selection.reason
    assert "5.00%" in result.selection.reason

    # With no answerable records, refusing every scored question is feasible
    # and maximal: the false-refusal rate is undefined (0/0) and not a blocker.
    only_unanswerable = [
        rec("O1", OUT_OF_DOMAIN, 0.2),
        rec("O2", OUT_OF_DOMAIN, 0.3),
        rec("T1", TOPIC_MISSING, 0.4),
    ]
    result = calibrate_gate(only_unanswerable, low_thresholds=[1.0])
    assert result.selection_status == "selected"
    assert result.selected_low == 1.0
    row = result.selected_row
    assert row is not None
    assert row.false_refusal_count == 0
    assert row.false_refusal_rate is None
    assert row.out_of_domain_intercept_rate == pytest.approx(1.0)
    assert row.topic_missing_intercept_rate == pytest.approx(1.0)
    assert row.model_calls == 0
    assert row.tokens == 0
    assert "0/0 (n/a)" in result.selection.reason


# ---------------------------------------------------------------------------
# Threshold grids, explicit pairs and validation
# ---------------------------------------------------------------------------


def test_scan_grid_high_thresholds_and_threshold_pairs() -> None:
    records = [
        rec("A1", ANSWERABLE, 0.35),
        rec("A2", ANSWERABLE, 0.45),
        rec("O1", OUT_OF_DOMAIN, 0.32),
        rec("N1", ANSWERABLE, None),
    ]

    rows = scan_thresholds(
        records,
        low_thresholds=[0.3, 0.5],
        high_thresholds=[0.4, 0.6],
    )
    assert [(row.low, row.high) for row in rows] == [
        (0.3, 0.4),
        (0.3, 0.6),
        (0.5, 0.6),
    ]
    first, second, third = rows
    assert (
        first.refused_count,
        first.gray_count,
        first.high_count,
        first.no_score_count,
    ) == (0, 2, 1, 1)
    assert first.out_of_domain_intercept_count == 0
    assert first.model_calls == 4
    assert (
        second.refused_count,
        second.gray_count,
        second.high_count,
        second.no_score_count,
    ) == (0, 3, 0, 1)
    assert (
        third.refused_count,
        third.gray_count,
        third.high_count,
        third.no_score_count,
    ) == (3, 0, 0, 1)
    assert third.false_refusal_ids == ("A1", "A2")
    assert third.out_of_domain_intercept_ids == ("O1",)
    assert third.model_calls == 1

    pairs = scan_thresholds(
        records,
        threshold_pairs=[(0.4, 0.6), (0.4, 0.6), (0.5, 0.5)],
    )
    assert [(row.low, row.high) for row in pairs] == [
        (0.4, 0.6),
        (0.5, 0.5),
    ]
    assert pairs[1].false_refusal_ids == ("A1", "A2")

    scalar_rows = scan_thresholds(
        records,
        low_thresholds=0.5,
        high_thresholds=0.6,
    )
    assert [(row.low, row.high) for row in scalar_rows] == [(0.5, 0.6)]

    assert len(scan_thresholds(records, low_thresholds=[0.3, 0.3])) == 1


def test_threshold_argument_validation() -> None:
    records = [rec("A1", ANSWERABLE, 0.5)]

    with pytest.raises(ValueError, match="no valid threshold pairs"):
        scan_thresholds(records, low_thresholds=[0.6], high_thresholds=[0.4])
    with pytest.raises(
        ValueError,
        match="threshold pair must have high >= low",
    ):
        scan_thresholds(records, threshold_pairs=[(0.6, 0.4)])
    with pytest.raises(ValueError, match="cannot be combined"):
        scan_thresholds(
            records,
            low_thresholds=[0.5],
            threshold_pairs=[(0.5, 0.5)],
        )
    with pytest.raises(ValueError, match="pair"):
        scan_thresholds(records, threshold_pairs=[(0.5,)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="high must be >= low"):
        evaluate_threshold(records, 0.6, 0.5)
    with pytest.raises(ValueError, match="low must be finite"):
        evaluate_threshold(records, float("nan"), 0.6)
    with pytest.raises(
        ValueError,
        match=r"low_thresholds\[1\] must be finite",
    ):
        scan_thresholds(records, low_thresholds=[0.4, float("inf")])
    assert scan_thresholds(records, low_thresholds=[]) == ()
    assert (
        scan_thresholds(
            records,
            low_thresholds=[0.4],
            high_thresholds=[],
        )
        == ()
    )


def test_no_candidates_and_no_scored_records_statuses() -> None:
    scored_records = [rec("A1", ANSWERABLE, 0.5)]
    no_candidates = calibrate_gate(scored_records, low_thresholds=[])
    assert no_candidates.selection_status == "no_candidates"
    assert no_candidates.rows == ()
    assert no_candidates.selected_row is None
    assert no_candidates.selected_low is None
    assert "no threshold candidates" in no_candidates.selection.reason

    all_missing = [
        rec("A1", ANSWERABLE, None),
        rec("O1", OUT_OF_DOMAIN, None),
    ]
    auto = calibrate_gate(all_missing)
    assert auto.selection_status == "no_scored_records"
    assert auto.rows == ()
    assert auto.selected_row is None
    assert "no finite scores" in auto.selection.reason

    explicit = calibrate_gate(all_missing, low_thresholds=[0.5, 0.9])
    assert explicit.selection_status == "no_scored_records"
    assert len(explicit.rows) == 2
    assert all(
        row.refused_count == 0 and row.model_calls == 2
        for row in explicit.rows
    )
    assert explicit.selection.feasible_count == 2
    assert explicit.selected_row is None


def test_select_threshold_direct_api_and_empty_rows() -> None:
    assert select_threshold([]).status == "no_candidates"

    records = [
        rec("A1", ANSWERABLE, 0.8),
        rec("A2", ANSWERABLE, 0.5),
        rec("O1", OUT_OF_DOMAIN, 0.2),
    ]
    rows = scan_thresholds(records, low_thresholds=[0.3, 0.6])
    selection = select_threshold(rows)
    assert selection.status == "selected"
    assert selection.selected is True
    assert selection.row_index == 0
    assert selection.low == 0.3
    assert selection.high == 0.3
    assert selection.candidate_count == 2
    assert selection.feasible_count == 1  # low=0.6 refuses A2 too (1/2 > 5%)
    assert selection.policy["max_false_refusal_rate"] == 0.05
    assert selection.to_dict()["selected"] is True

    with pytest.raises(ValueError, match="must be a ThresholdScanRow"):
        select_threshold([{"low": 0.3}])  # type: ignore[list-item]


def test_tie_breakers_prefer_lower_high_when_outcomes_tie() -> None:
    records = [
        rec("A1", ANSWERABLE, 0.5),
        rec("O1", OUT_OF_DOMAIN, 0.2),
    ]
    rows = scan_thresholds(
        records,
        low_thresholds=[0.3],
        high_thresholds=[0.4, 0.6],
    )
    assert [(row.low, row.high) for row in rows] == [
        (0.3, 0.4),
        (0.3, 0.6),
    ]
    assert rows[0].high_count == 1  # A1 0.5 >= 0.4
    assert rows[0].gray_count == 0
    assert rows[1].high_count == 0  # A1 0.5 is in [0.3, 0.6)
    assert rows[1].gray_count == 1
    assert rows[0].model_calls == rows[1].model_calls == 1
    assert rows[0].false_refusal_count == rows[1].false_refusal_count == 0
    assert (
        rows[0].out_of_domain_intercept_count
        == rows[1].out_of_domain_intercept_count
        == 1
    )

    result = calibrate_gate(
        records,
        low_thresholds=[0.3],
        high_thresholds=[0.4, 0.6],
    )
    assert result.selected_low == 0.3
    assert result.selected_high == 0.4  # lower high wins the tie


def test_groups_absent_from_records_report_none_rates() -> None:
    records = [
        rec("A1", ANSWERABLE, 0.8),
        rec("A2", ANSWERABLE, 0.5),
        rec("O1", OUT_OF_DOMAIN, 0.2),
    ]
    result = calibrate_gate(records)
    row = result.selected_row
    assert row is not None
    assert row.false_refusal_count == 0
    assert row.out_of_domain_intercept_ids == ("O1",)
    assert row.topic_missing_intercept_rate is None
    assert row.conflict_intercept_rate is None
    assert row.groups[TOPIC_MISSING].total == 0
    assert row.groups[TOPIC_MISSING].scores == ()
    assert row.groups[TOPIC_MISSING].mean_score is None
    assert result.group_counts[TOPIC_MISSING] == 0
    assert result.group_scores[TOPIC_MISSING] == ()
    assert "topic_missing intercepted 0/0 (n/a)" in result.selection.reason


# ---------------------------------------------------------------------------
# Input coercion, aliases and serialisation
# ---------------------------------------------------------------------------


def test_latency_alias_and_gate_record_inputs() -> None:
    records = [
        GateRecord(
            id="A1",
            group=ANSWERABLE,
            score=0.8,
            tokens=100,
            cost=0.01,
            latency_ms=1000.0,
            retrieval_latency_ms=100.0,
        ),
        {
            "id": "O1",
            "group": OUT_OF_DOMAIN,
            "score": 0.2,
            "latency": 500.0,
            "retrieval_latency_ms": 50.0,
            "tokens": 50,
        },
        {
            "id": "O2",
            "group": OUT_OF_DOMAIN,
            "score": 0.2,
            "latency_ms": 700.0,
            "latency": 999.0,  # latency_ms wins when both are present
        },
    ]

    normalized = coerce_gate_records(records)
    assert normalized[0].latency_ms == 1000.0
    assert normalized[1].latency_ms == 500.0
    assert normalized[2].latency_ms == 700.0
    assert normalized[0].to_dict()["retrieval_latency_ms"] == 100.0

    row = evaluate_threshold(records, 0.4, 0.6)
    assert row.out_of_domain_intercept_ids == ("O1", "O2")
    assert row.false_refusal_count == 0
    assert row.model_calls == 1
    assert row.baseline_model_calls == 3
    assert row.baseline_latency_ms == pytest.approx(2200.0)
    assert row.latency_ms == pytest.approx(1050.0)
    assert row.latency_saved_ms == pytest.approx(1150.0)
    assert row.latency_missing_records == 1  # O2 has no retrieval latency
    assert row.tokens == 100
    assert row.tokens_saved == 50
    assert row.tokens_missing_records == 1  # O2 has no tokens


def test_load_gate_records_jsonl_and_json_array(tmp_path) -> None:
    jsonl = tmp_path / "records.jsonl"
    jsonl.write_text(
        '{"id": "A1", "group": "answerable", "score": 0.8, "tokens": 100}\n'
        "\n"
        '{"id": "O1", "group": "out_of_domain", "score": 0.2, '
        '"latency": 500}\n',
        encoding="utf-8",
    )
    loaded = load_gate_records(jsonl)
    assert [record.id for record in loaded] == ["A1", "O1"]
    assert loaded[0].score == 0.8
    assert loaded[0].tokens == 100
    assert loaded[1].latency_ms == 500.0
    assert loaded[1].group == OUT_OF_DOMAIN

    array = tmp_path / "records.json"
    array.write_text(
        json.dumps([{"id": "A1", "group": "answerable", "score": 0.8}]),
        encoding="utf-8",
    )
    assert [record.id for record in load_gate_records(array)] == ["A1"]

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    assert load_gate_records(empty) == ()

    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        '{"id": "A1", "group": "answerable", "score": 0.8}\n{broken\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"bad\.jsonl:2: invalid JSON"):
        load_gate_records(bad)

    bad_group = tmp_path / "bad_group.jsonl"
    bad_group.write_text(
        '{"id": "A1", "group": "unanswerable", "score": 0.8}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid group 'unanswerable'"):
        load_gate_records(bad_group)

    bad_array = tmp_path / "bad_array.json"
    bad_array.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping or GateRecord"):
        load_gate_records(bad_array)


def test_record_validation_errors() -> None:
    with pytest.raises(ValueError, match="records must be an iterable"):
        coerce_gate_records(
            {"id": "A1", "group": "answerable", "score": 0.5}
        )  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="records must be an iterable"):
        coerce_gate_records(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate record id: 'A1'"):
        coerce_gate_records(
            [
                rec("A1", ANSWERABLE, 0.5),
                rec("A1", ANSWERABLE, 0.6),
            ]
        )
    with pytest.raises(ValueError, match="is missing 'id'"):
        coerce_gate_records([{"group": "answerable", "score": 0.5}])
    with pytest.raises(ValueError, match="empty 'id'"):
        coerce_gate_records(
            [{"id": "  ", "group": "answerable", "score": 0.5}]
        )
    with pytest.raises(ValueError, match="is missing 'group'"):
        coerce_gate_records([{"id": "A1", "score": 0.5}])
    with pytest.raises(ValueError, match="invalid group 'unanswerable'"):
        coerce_gate_records(
            [{"id": "A1", "group": "unanswerable", "score": 0.5}]
        )
    with pytest.raises(ValueError, match="score must be finite"):
        coerce_gate_records([rec("A1", ANSWERABLE, float("nan"))])
    with pytest.raises(ValueError, match="score must be a finite number"):
        coerce_gate_records([rec("A1", ANSWERABLE, "0.5")])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tokens must be a non-negative integer"):
        coerce_gate_records([rec("A1", ANSWERABLE, 0.5, tokens=-1)])
    with pytest.raises(ValueError, match="tokens must be a non-negative integer"):
        coerce_gate_records([rec("A1", ANSWERABLE, 0.5, tokens=1.5)])
    with pytest.raises(ValueError, match="cost must be >="):
        coerce_gate_records([rec("A1", ANSWERABLE, 0.5, cost=-0.01)])
    with pytest.raises(ValueError, match="latency_ms/latency must be >="):
        coerce_gate_records([rec("A1", ANSWERABLE, 0.5, latency_ms=-1.0)])
    with pytest.raises(
        ValueError,
        match="baseline_model_called must be a bool",
    ):
        coerce_gate_records(
            [rec("A1", ANSWERABLE, 0.5, baseline_model_called="yes")]
        )
    with pytest.raises(ValueError, match="metadata must be a mapping"):
        coerce_gate_records([rec("A1", ANSWERABLE, 0.5, metadata=[1, 2])])
    with pytest.raises(ValueError, match="must be a mapping or GateRecord"):
        coerce_gate_records(["not-a-record"])  # type: ignore[list-item]


def test_selection_policy_argument_validation() -> None:
    records = [rec("A1", ANSWERABLE, 0.5)]

    with pytest.raises(
        ValueError,
        match="max_false_refusal_rate must be between 0 and 1",
    ):
        calibrate_gate(records, max_false_refusal_rate=1.5)
    with pytest.raises(
        ValueError,
        match="max_false_refusal_rate must be between 0 and 1",
    ):
        calibrate_gate(records, max_false_refusal_rate=-0.1)
    with pytest.raises(
        ValueError,
        match="max_false_refusals must be a non-negative integer",
    ):
        calibrate_gate(records, max_false_refusals=-1)
    with pytest.raises(
        ValueError,
        match="max_false_refusals must be a non-negative integer",
    ):
        calibrate_gate(records, max_false_refusals=True)  # type: ignore[arg-type]
    with pytest.raises(
        ValueError,
        match="prefer_zero_false_refusals must be a bool",
    ):
        calibrate_gate(
            records,
            prefer_zero_false_refusals="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="score_type must be a string"):
        calibrate_gate(records, score_type=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metadata must be a mapping"):
        calibrate_gate(records, metadata=[1])  # type: ignore[arg-type]


def test_result_to_dict_is_json_serializable_and_reviewable() -> None:
    records = dev_like_records()
    result = calibrate_gate(
        records,
        score_type="vector_similarity",
        metadata={"split": "dev", "threshold_version": "v1"},
    )

    payload = result.to_dict()
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    decoded = json.loads(encoded)

    assert decoded["schema_version"] == SCHEMA_VERSION
    assert decoded["score_type"] == "vector_similarity"
    assert decoded["estimate"] is True
    assert decoded["estimate_basis"] == ESTIMATE_BASIS
    assert decoded["boundary_semantics"] == BOUNDARY_SEMANTICS
    assert decoded["records"] == {
        "total": 33,
        "group_counts": {
            ANSWERABLE: 24,
            TOPIC_MISSING: 3,
            CONFLICT: 2,
            OUT_OF_DOMAIN: 4,
        },
    }
    assert decoded["selection_status"] == "selected"
    assert decoded["selected_low"] == pytest.approx(result.selected_low)
    assert decoded["selected_high"] == pytest.approx(result.selected_high)
    assert decoded["selected_row_index"] == result.selection.row_index
    assert decoded["selection"]["status"] == "selected"
    assert decoded["selection"]["selected"] is True
    assert (
        decoded["selection"]["policy"]["prefer_zero_false_refusals"] is True
    )
    assert decoded["selected_row"]["low"] == pytest.approx(result.selected_low)
    assert len(decoded["rows"]) == len(result.rows) == 22

    answerable_scores = decoded["group_scores"][ANSWERABLE]
    assert len(answerable_scores) == 24
    assert answerable_scores[0] == {"id": "A24", "score": 0.35}
    assert answerable_scores[-1] == {"id": "A23", "score": 0.6}
    assert decoded["group_scores"][OUT_OF_DOMAIN][0] == {
        "id": "O1",
        "score": 0.2,
    }
    assert decoded["metadata"] == {
        "split": "dev",
        "threshold_version": "v1",
    }
    assert "selected low=" in decoded["selection"]["reason"]
    assert len(encoded) > 1000

    # Convenience properties stay in sync with the selection.
    assert result.selected_row is result.rows[result.selection.row_index]
    assert result.selected_low == result.selection.low
    assert result.selected_high == result.selection.high
    assert result.selection_status == "selected"
