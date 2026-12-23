"""Offline tests for evals.retrieval_metrics (task 01)."""

from __future__ import annotations

import json
import math
import sys
import tracemalloc

import pytest

import evals.retrieval_metrics as retrieval_metrics
from evals.scripts.build_v1_report import (
    heading_matches as report_heading_matches,
    retrieval_evidence_is_covered as report_retrieval_evidence_is_covered,
    source_matches as report_source_matches,
)
from evals.retrieval_metrics import (
    RELEVANCE_LABEL_DEFINITION,
    PeakMemory,
    covered_expected_indices,
    evaluate_retrieval,
    evidence_is_covered,
    evidence_matches_hit,
    heading_matches,
    hit_is_relevant,
    load_jsonl,
    measure_peak_memory,
    read_peak_working_set_bytes,
    relevance_labels,
    score_question,
    source_matches,
)


# ---------------------------------------------------------------------------
# Helpers that mirror the evals/run_eval.py serialized shapes
# ---------------------------------------------------------------------------


def make_hit(
    source: str,
    heading: list[str],
    *,
    score: float = 0.5,
    chunk_id: str = "chunk-1",
    rank: int = 1,
) -> dict:
    return {
        "rank": rank,
        "score": score,
        "chunk_id": chunk_id,
        "source": source,
        "heading_path": list(heading),
        "text": "chunk text",
        "retriever": "hybrid-linear",
        "metadata": {"source": source},
    }


def make_evidence(source: str, *heading: str) -> dict:
    return {"source": source, "heading": list(heading), "quote": "quote"}


def make_question(question_id: str, *evidence: dict) -> dict:
    return {"id": question_id, "expected_sources": list(evidence)}


def make_result(
    result_id: str,
    *hits: dict,
    hits_field: str = "candidate_hits",
) -> dict:
    return {
        "id": result_id,
        "category": "single_fact",
        "collection": "week5-v1",
        "query": "question?",
        "answer": "answer",
        "citations": [],
        "claims": [],
        "token_usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "estimated_cost": 0.0001,
        },
        "selected_hits": list(hits) if hits_field == "selected_hits" else [],
        "candidate_hits": list(hits) if hits_field == "candidate_hits" else [],
        "errors": [],
    }


# ---------------------------------------------------------------------------
# Relevance labels: mirror build_v1_report and expected_sources matching
# ---------------------------------------------------------------------------


def test_source_and_heading_matching_mirror_build_v1_report() -> None:
    source_cases = [
        ("docs/architecture.md", "docs/architecture.md"),
        ("docs/architecture.md", "architecture.md"),
        ("docs/architecture.md", "other/architecture.md"),
        ("docs/architecture.md", "docs/retrieval-design.md"),
        ("docs\\architecture.md", "docs/architecture.md"),
        ("README.md", "README.md"),
        ("docs/architecture.md", ""),
    ]
    for expected, actual in source_cases:
        assert source_matches(expected, actual) == report_source_matches(
            expected,
            actual,
        ), (expected, actual)

    heading_cases = [
        (["Alpha", "Beta"], ["Alpha", "Beta"]),
        (["Alpha", "Beta"], ["Root", "Alpha", "Middle", "Beta"]),
        (["Beta", "Alpha"], ["Alpha", "Beta"]),
        (["Alpha", "Beta"], ["Alpha"]),
        ([], ["Anything"]),
        (["`Alpha`", "API contract"], ["alpha", "api   contract"]),
        (
            ["API contract", "POST /api/v1/retrieve"],
            ["root", "`API contract`", "`POST /api/v1/retrieve`"],
        ),
        (["Alpha", "Alpha"], ["Alpha", "Beta"]),
        (["Alpha"], ["alpha "]),
    ]
    for expected, actual in heading_cases:
        assert heading_matches(expected, actual) == report_heading_matches(
            expected,
            actual,
        ), (expected, actual)

    # Direct assertions for the semantics a reader cares about.
    assert source_matches("docs/architecture.md", "architecture.md") is True
    assert source_matches("docs/architecture.md", "docs/other.md") is False
    assert heading_matches(["Alpha", "Beta"], ["Root", "Alpha", "Beta"]) is True
    assert heading_matches(["Alpha", "Beta"], ["Root", "Beta", "Alpha"]) is False
    assert heading_matches([], ["Any heading"]) is True

    evidence = {
        "source": "docs/architecture.md",
        "heading": ["API contract", "POST /api/v1/retrieve"],
    }
    hits = [
        make_hit("docs/other.md", ["API contract"], rank=1),
        make_hit(
            "architecture.md",
            ["Root", "API contract", "POST /api/v1/retrieve"],
            rank=2,
        ),
    ]
    assert evidence_is_covered(evidence, hits) is True
    assert evidence_is_covered(evidence, hits) == (
        report_retrieval_evidence_is_covered(evidence, hits)
    )
    assert evidence_is_covered(evidence, hits[:1]) is False


def test_evidence_matching_multi_evidence_and_coverage() -> None:
    expected = [
        make_evidence("docs/a.md", "Alpha", "Beta"),
        make_evidence("docs/b.md", "Gamma"),
    ]
    hits = [
        make_hit("b.md", ["Root", "Gamma", "Detail"]),
        make_hit("x.md", ["Other"]),
    ]

    assert covered_expected_indices(expected, hits) == (1,)
    assert evidence_is_covered(expected[0], hits) is False
    assert evidence_is_covered(expected[1], hits) is True
    assert evidence_matches_hit(expected[1], hits[0]) is True
    assert evidence_matches_hit(expected[0], hits[0]) is False
    assert hit_is_relevant(hits[0], expected) is True
    assert hit_is_relevant(hits[1], expected) is False

    # Coverage does not depend on hit order.
    assert covered_expected_indices(expected, list(reversed(hits))) == (1,)
    assert covered_expected_indices(expected, []) == ()


# ---------------------------------------------------------------------------
# Hand-computed Recall / MRR / nDCG
# ---------------------------------------------------------------------------


def test_recall_mrr_ndcg_hand_computed_at_k3() -> None:
    expected = [
        make_evidence("docs/a.md", "Alpha"),
        make_evidence("docs/b.md", "Gamma", "Delta"),
    ]
    hits = [
        make_hit("docs/x.md", ["Other"], score=0.9, rank=1),
        make_hit("docs/a.md", ["Root", "Alpha"], score=0.8, rank=2),
        make_hit("docs/b.md", ["Gamma", "Delta"], score=0.7, rank=3),
    ]

    score = score_question("Q1", expected, hits, k=3)

    assert score.id == "Q1"
    assert score.expected_count == 2
    assert score.covered_count == 2
    assert score.covered_expected_indices == (0, 1)
    assert score.recall == pytest.approx(1.0)
    assert score.relevance == (0, 1, 1)
    assert score.first_relevant_rank == 2
    assert score.reciprocal_rank == pytest.approx(1.0 / 2)

    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(4)
    idcg = 1.0 + 1.0 / math.log2(3)
    assert score.dcg == pytest.approx(dcg)
    assert score.idcg == pytest.approx(idcg)
    assert score.ndcg == pytest.approx(dcg / idcg)
    assert score.ndcg == pytest.approx(0.6934264036172708, rel=1e-9)


def test_k_truncation_changes_recall_mrr_and_ndcg() -> None:
    expected = [
        make_evidence("docs/a.md", "Alpha"),
        make_evidence("docs/b.md", "Gamma", "Delta"),
    ]
    hits = [
        make_hit("docs/x.md", ["Other"], rank=1),
        make_hit("docs/a.md", ["Root", "Alpha"], rank=2),
        make_hit("docs/b.md", ["Gamma", "Delta"], rank=3),
    ]

    score_k1 = score_question("Q1", expected, hits, k=1)
    assert score_k1.covered_count == 0
    assert score_k1.recall == 0.0
    assert score_k1.relevance == (0,)
    assert score_k1.first_relevant_rank is None
    assert score_k1.reciprocal_rank == 0.0
    assert score_k1.dcg == 0.0
    assert score_k1.idcg == pytest.approx(1.0)
    assert score_k1.ndcg == 0.0

    score_k2 = score_question("Q1", expected, hits, k=2)
    assert score_k2.covered_count == 1
    assert score_k2.recall == pytest.approx(0.5)
    assert score_k2.relevance == (0, 1)
    assert score_k2.first_relevant_rank == 2
    assert score_k2.reciprocal_rank == pytest.approx(0.5)
    assert score_k2.dcg == pytest.approx(1.0 / math.log2(3))
    assert score_k2.idcg == pytest.approx(1.0 + 1.0 / math.log2(3))
    assert score_k2.ndcg == pytest.approx(
        (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))
    )

    # k larger than the hit list keeps all hits and the same two ideal slots.
    score_k5 = score_question("Q1", expected, hits, k=5)
    assert score_k5.relevance == (0, 1, 1)
    assert score_k5.idcg == pytest.approx(1.0 + 1.0 / math.log2(3))
    assert score_k5.ndcg == pytest.approx(0.6934264036172708, rel=1e-9)


def test_single_hit_can_cover_two_expected_entries() -> None:
    expected = [
        make_evidence("docs/a.md", "Alpha"),
        make_evidence("docs/a.md", "Alpha", "Beta"),
    ]
    hits = [make_hit("docs/a.md", ["Root", "Alpha", "Beta"], rank=1)]

    score = score_question("Q1", expected, hits, k=2)
    assert score.covered_count == 2
    assert score.covered_expected_indices == (0, 1)
    assert score.recall == pytest.approx(1.0)
    # Binary per-hit relevance: one hit gives gain 1, while IDCG has two slots.
    assert score.relevance == (1,)
    assert score.first_relevant_rank == 1
    assert score.reciprocal_rank == pytest.approx(1.0)
    assert score.dcg == pytest.approx(1.0)
    idcg = 1.0 + 1.0 / math.log2(3)
    assert score.idcg == pytest.approx(idcg)
    assert score.ndcg == pytest.approx(1.0 / idcg)
    assert 0.0 <= score.ndcg <= 1.0


def test_duplicate_hits_for_same_expected_entry_use_first_coverage() -> None:
    expected = [
        make_evidence("docs/a.md", "Alpha"),
        make_evidence("docs/b.md", "Gamma"),
    ]
    hits = [
        make_hit("docs/a.md", ["Alpha"], rank=1),
        make_hit("docs/a.md", ["Alpha", "Detail"], rank=2),
        make_hit("docs/x.md", ["Other"], rank=3),
        make_hit("docs/b.md", ["Gamma"], rank=4),
    ]

    assert relevance_labels(expected, hits, k=4) == (1, 0, 0, 1)

    score = score_question("Q1", expected, hits, k=4)
    assert score.covered_count == 2
    assert score.recall == pytest.approx(1.0)
    assert score.first_relevant_rank == 1
    assert score.reciprocal_rank == pytest.approx(1.0)
    dcg = 1.0 + 1.0 / math.log2(5)
    idcg = 1.0 + 1.0 / math.log2(3)
    assert score.dcg == pytest.approx(dcg)
    assert score.idcg == pytest.approx(idcg)
    assert score.ndcg == pytest.approx(dcg / idcg)
    assert 0.0 <= score.ndcg <= 1.0

    # Repeating the only expected hit does not push nDCG above 1.
    one_expected = [make_evidence("docs/a.md", "Alpha")]
    repeated = [
        make_hit("docs/a.md", ["Alpha"], rank=1),
        make_hit("docs/a.md", ["Alpha", "Detail"], rank=2),
    ]
    repeated_score = score_question("Q2", one_expected, repeated, k=2)
    assert repeated_score.relevance == (1, 0)
    assert repeated_score.recall == pytest.approx(1.0)
    assert repeated_score.ndcg == pytest.approx(1.0)


def test_ties_keep_returned_list_order_and_ignore_scores_and_ranks() -> None:
    expected = [make_evidence("docs/a.md", "Alpha")]
    hits = [
        # Equal scores: the returned order decides rank. The "rank" field is
        # also deliberately inconsistent to prove it is not used for sorting.
        make_hit("docs/x.md", ["Other"], score=0.9, rank=3),
        make_hit("docs/a.md", ["Alpha"], score=0.9, rank=2),
        make_hit("docs/a.md", ["Alpha", "Detail"], score=0.9, rank=1),
    ]

    score = score_question("Q1", expected, hits, k=3)
    assert score.relevance == (0, 1, 0)
    assert score.first_relevant_rank == 2
    assert score.reciprocal_rank == pytest.approx(0.5)
    assert score.recall == pytest.approx(1.0)
    assert score.dcg == pytest.approx(1.0 / math.log2(3))
    assert score.idcg == pytest.approx(1.0)
    assert score.ndcg == pytest.approx(1.0 / math.log2(3))


def test_no_relevant_hits_and_empty_hit_list() -> None:
    expected = [make_evidence("docs/a.md", "Alpha")]
    hits = [
        make_hit("docs/x.md", ["Other"], rank=1),
        make_hit("docs/y.md", ["Other"], rank=2),
    ]

    score = score_question("Q1", expected, hits, k=3)
    assert score.covered_count == 0
    assert score.recall == 0.0
    assert score.relevance == (0, 0)
    assert score.first_relevant_rank is None
    assert score.reciprocal_rank == 0.0
    assert score.dcg == 0.0
    assert score.idcg == pytest.approx(1.0)
    assert score.ndcg == 0.0

    empty_hits = score_question("Q1", expected, [], k=5)
    assert empty_hits.covered_count == 0
    assert empty_hits.recall == 0.0
    assert empty_hits.relevance == ()
    assert empty_hits.first_relevant_rank is None
    assert empty_hits.reciprocal_rank == 0.0
    assert empty_hits.dcg == 0.0
    assert empty_hits.idcg == pytest.approx(1.0)
    assert empty_hits.ndcg == 0.0


def test_score_question_without_expected_sources_is_zero() -> None:
    score = score_question("Q1", [], [make_hit("docs/a.md", ["Alpha"])], k=3)
    assert score.expected_count == 0
    assert score.covered_count == 0
    assert score.recall == 0.0
    assert score.relevance == (0,)
    assert score.first_relevant_rank is None
    assert score.reciprocal_rank == 0.0
    assert score.dcg == 0.0
    assert score.idcg == 0.0
    assert score.ndcg == 0.0


# ---------------------------------------------------------------------------
# Aggregate evaluation over run_eval-shaped questions/results
# ---------------------------------------------------------------------------


def test_aggregate_skips_questions_without_expected_sources() -> None:
    questions = [
        make_question("Q1", make_evidence("docs/a.md", "Alpha")),
        make_question("Q2"),  # no expected evidence: skipped entirely
        make_question(
            "Q3",
            make_evidence("docs/a.md", "Alpha"),
            make_evidence("docs/b.md", "Gamma"),
        ),
    ]
    results = [
        make_result("Q1", make_hit("docs/a.md", ["Alpha"], rank=1)),
        # Q2 has no hits field at all: skipped questions are not inspected.
        {"id": "Q2"},
        make_result("Q3", make_hit("docs/x.md", ["Other"], rank=1)),
    ]

    metrics = evaluate_retrieval(questions, results, k=5)

    assert metrics.k == 5
    assert metrics.hits_field == "candidate_hits"
    assert metrics.question_count == 3
    assert metrics.evaluated_question_count == 2
    assert metrics.skipped_question_ids == ("Q2",)
    assert metrics.expected_evidence_count == 3
    assert metrics.covered_evidence_count == 1
    assert metrics.recall_at_k == pytest.approx(1 / 3)
    assert metrics.mrr_at_k == pytest.approx((1.0 + 0.0) / 2)
    assert metrics.ndcg_at_k == pytest.approx((1.0 + 0.0) / 2)
    assert [item.id for item in metrics.per_question] == ["Q1", "Q3"]


def test_aggregate_metrics_hand_computed_over_two_questions() -> None:
    questions = [
        make_question("Q1", make_evidence("docs/a.md", "Alpha")),
        make_question(
            "Q2",
            make_evidence("docs/a.md", "Alpha"),
            make_evidence("docs/b.md", "Gamma"),
        ),
    ]
    results = [
        make_result(
            "Q1",
            make_hit("docs/a.md", ["Root", "Alpha"], rank=1),
            hits_field="selected_hits",
        ),
        make_result(
            "Q2",
            make_hit("docs/x.md", ["Other"], rank=1),
            make_hit("docs/b.md", ["Gamma"], rank=2),
            hits_field="selected_hits",
        ),
    ]

    metrics = evaluate_retrieval(questions, results, k=2, hits_field="selected_hits")

    q2_ndcg = (1.0 / math.log2(3)) / (1.0 + 1.0 / math.log2(3))
    assert metrics.expected_evidence_count == 3
    assert metrics.covered_evidence_count == 2
    assert metrics.recall_at_k == pytest.approx(2 / 3)
    assert metrics.mrr_at_k == pytest.approx((1.0 + 0.5) / 2)
    assert metrics.ndcg_at_k == pytest.approx((1.0 + q2_ndcg) / 2)

    q1, q2 = metrics.per_question
    assert q1.covered_count == 1
    assert q2.covered_count == 1
    assert q2.relevance == (0, 1)
    assert q2.reciprocal_rank == pytest.approx(0.5)
    assert q2.ndcg == pytest.approx(q2_ndcg)


def test_candidate_hits_and_selected_hits_are_separate_rankings() -> None:
    questions = [make_question("Q1", make_evidence("docs/a.md", "Alpha"))]
    results = [
        {
            "id": "Q1",
            "candidate_hits": [
                make_hit("docs/x.md", ["Other"], rank=1),
                make_hit("docs/a.md", ["Alpha"], rank=2),
            ],
            "selected_hits": [make_hit("docs/a.md", ["Alpha"], rank=1)],
        }
    ]

    candidate_metrics = evaluate_retrieval(questions, results, k=1)
    selected_metrics = evaluate_retrieval(
        questions,
        results,
        k=1,
        hits_field="selected_hits",
    )

    assert candidate_metrics.recall_at_k == 0.0
    assert candidate_metrics.mrr_at_k == 0.0
    assert selected_metrics.recall_at_k == 1.0
    assert selected_metrics.mrr_at_k == 1.0
    assert selected_metrics.ndcg_at_k == 1.0
    assert selected_metrics.hits_field == "selected_hits"


def test_results_are_joined_by_id_regardless_of_order() -> None:
    questions = [
        make_question("Q1", make_evidence("docs/a.md", "Alpha")),
        make_question("Q2", make_evidence("docs/b.md", "Gamma")),
    ]
    results = [
        make_result("Q2", make_hit("docs/b.md", ["Gamma"], rank=1)),
        make_result("Q1", make_hit("docs/a.md", ["Alpha"], rank=1)),
    ]

    metrics = evaluate_retrieval(questions, results, k=5)
    assert [item.id for item in metrics.per_question] == ["Q1", "Q2"]
    assert metrics.recall_at_k == pytest.approx(1.0)
    assert metrics.mrr_at_k == pytest.approx(1.0)
    assert metrics.ndcg_at_k == pytest.approx(1.0)


def test_all_questions_skipped_and_empty_inputs_return_zero_counts() -> None:
    questions = [make_question("Q1"), make_question("Q2")]
    results = [{"id": "Q1"}, {"id": "Q2"}]

    metrics = evaluate_retrieval(questions, results, k=5)
    assert metrics.question_count == 2
    assert metrics.evaluated_question_count == 0
    assert metrics.skipped_question_ids == ("Q1", "Q2")
    assert metrics.expected_evidence_count == 0
    assert metrics.covered_evidence_count == 0
    assert metrics.recall_at_k == 0.0
    assert metrics.mrr_at_k == 0.0
    assert metrics.ndcg_at_k == 0.0
    assert metrics.per_question == ()

    empty = evaluate_retrieval([], [], k=5)
    assert empty.question_count == 0
    assert empty.evaluated_question_count == 0
    assert empty.skipped_question_ids == ()
    assert empty.per_question == ()
    assert empty.recall_at_k == 0.0
    assert empty.mrr_at_k == 0.0
    assert empty.ndcg_at_k == 0.0


def test_to_dict_is_json_serializable_and_keeps_label_definition() -> None:
    questions = [make_question("Q1", make_evidence("docs/a.md", "Alpha"))]
    results = [make_result("Q1", make_hit("docs/a.md", ["Alpha"], rank=1))]

    metrics = evaluate_retrieval(questions, results, k=5)
    payload = metrics.to_dict()
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    decoded = json.loads(encoded)

    assert decoded["k"] == 5
    assert decoded["hits_field"] == "candidate_hits"
    assert decoded["recall_at_k"] == pytest.approx(1.0)
    assert decoded["mrr_at_k"] == pytest.approx(1.0)
    assert decoded["ndcg_at_k"] == pytest.approx(1.0)
    assert decoded["relevance_label_definition"] == RELEVANCE_LABEL_DEFINITION
    assert decoded["per_question"][0]["id"] == "Q1"
    assert decoded["per_question"][0]["relevance"] == [1]
    assert json.loads(json.dumps(metrics.per_question[0].to_dict()))


# ---------------------------------------------------------------------------
# Validation: missing / duplicate / extra IDs and malformed inputs
# ---------------------------------------------------------------------------


def test_missing_result_id_is_rejected() -> None:
    questions = [
        make_question("Q1", make_evidence("docs/a.md", "Alpha")),
        make_question("Q2", make_evidence("docs/b.md", "Gamma")),
    ]
    results = [make_result("Q1", make_hit("docs/a.md", ["Alpha"]))]

    with pytest.raises(ValueError, match="missing results for question ids: Q2"):
        evaluate_retrieval(questions, results)


def test_extra_result_id_is_rejected() -> None:
    questions = [make_question("Q1", make_evidence("docs/a.md", "Alpha"))]
    results = [
        make_result("Q1", make_hit("docs/a.md", ["Alpha"])),
        make_result("Q2", make_hit("docs/b.md", ["Gamma"])),
    ]

    with pytest.raises(
        ValueError,
        match="results contain ids not present in questions: Q2",
    ):
        evaluate_retrieval(questions, results)


def test_duplicate_question_or_result_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate question id: 'Q1'"):
        evaluate_retrieval(
            [
                make_question("Q1", make_evidence("docs/a.md", "Alpha")),
                make_question("Q1", make_evidence("docs/a.md", "Alpha")),
            ],
            [make_result("Q1", make_hit("docs/a.md", ["Alpha"]))],
        )

    with pytest.raises(ValueError, match="duplicate result id: 'Q1'"):
        evaluate_retrieval(
            [make_question("Q1", make_evidence("docs/a.md", "Alpha"))],
            [
                make_result("Q1", make_hit("docs/a.md", ["Alpha"])),
                make_result("Q1", make_hit("docs/a.md", ["Alpha"])),
            ],
        )


def test_missing_and_empty_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="missing 'id'"):
        evaluate_retrieval([{"expected_sources": []}], [])

    with pytest.raises(ValueError, match="empty 'id'"):
        evaluate_retrieval([{"id": "   ", "expected_sources": []}], [])

    with pytest.raises(ValueError, match="result at index 0 is missing 'id'"):
        evaluate_retrieval([], [{"answer": "no id"}])


def test_hits_field_validation_only_applies_to_evaluated_questions() -> None:
    questions = [
        make_question("Q1", make_evidence("docs/a.md", "Alpha")),
        make_question("Q2"),
    ]

    with pytest.raises(
        ValueError,
        match="result 'Q1' is missing hits field 'candidate_hits'",
    ):
        evaluate_retrieval(questions, [{"id": "Q1"}, {"id": "Q2"}])

    with pytest.raises(ValueError, match="must be a list"):
        evaluate_retrieval(
            questions,
            [{"id": "Q1", "candidate_hits": "not-a-list"}, {"id": "Q2"}],
        )

    with pytest.raises(ValueError, match="hits\\[1\\] must be a mapping"):
        evaluate_retrieval(
            questions,
            [
                {"id": "Q1", "candidate_hits": [{"source": "a"}, "bad"]},
                {"id": "Q2"},
            ],
        )

    # A skipped question with no hits field is fine.
    metrics = evaluate_retrieval(
        questions,
        [
            {
                "id": "Q1",
                "candidate_hits": [make_hit("docs/a.md", ["Alpha"])],
            },
            {"id": "Q2"},
        ],
    )
    assert metrics.evaluated_question_count == 1


def test_malformed_expected_sources_are_rejected() -> None:
    with pytest.raises(ValueError, match="expected_sources must be a list"):
        score_question("Q1", "docs/a.md", [])

    with pytest.raises(ValueError, match="expected_sources\\[0\\] is missing 'source'"):
        score_question("Q1", [{"heading": ["Alpha"]}], [])

    with pytest.raises(
        ValueError,
        match="expected_sources\\[0\\]\\.heading must be a list",
    ):
        score_question(
            "Q1",
            [{"source": "docs/a.md", "heading": "Alpha"}],
            [],
        )

    with pytest.raises(ValueError, match="heading_path must be a list"):
        score_question(
            "Q1",
            [make_evidence("docs/a.md", "Alpha")],
            [{"source": "docs/a.md", "heading_path": "Alpha"}],
        )


@pytest.mark.parametrize("bad_k", [0, -1, True, 1.5, "5", None])
def test_invalid_k_is_rejected(bad_k: object) -> None:
    with pytest.raises(ValueError, match="k must be"):
        evaluate_retrieval([], [], k=bad_k)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="k must be"):
        score_question("Q1", [], [], k=bad_k)  # type: ignore[arg-type]


def test_evals_load_jsonl_helper(tmp_path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"id": "Q1", "a": 1}\n\n{"id": "Q2", "a": 2}\n',
        encoding="utf-8",
    )
    assert load_jsonl(path) == [
        {"id": "Q1", "a": 1},
        {"id": "Q2", "a": 2},
    ]

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text('{"id": "Q1"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2: invalid JSON"):
        load_jsonl(bad_json)

    bad_shape = tmp_path / "shape.jsonl"
    bad_shape.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"shape\.jsonl:1: expected a JSON object"):
        load_jsonl(bad_shape)


# ---------------------------------------------------------------------------
# Peak memory helper
# ---------------------------------------------------------------------------


def test_read_peak_working_set_bytes_platform_behaviour() -> None:
    value = read_peak_working_set_bytes()
    if sys.platform == "win32":
        assert isinstance(value, int)
        assert value > 0
    else:
        assert value is None


def test_measure_peak_memory_uses_psapi_when_available(monkeypatch) -> None:
    readings = iter([1000, 2500])
    monkeypatch.setattr(
        retrieval_metrics,
        "read_peak_working_set_bytes",
        lambda: next(readings),
    )

    result, memory = measure_peak_memory(lambda: "run-result")

    assert result == "run-result"
    assert memory.method == "psapi"
    assert memory.scope == "process_lifetime"
    assert memory.peak_bytes == 2500
    assert memory.peak_megabytes == pytest.approx(2500 / (1024.0 * 1024.0))


def test_measure_peak_memory_falls_back_to_tracemalloc(monkeypatch) -> None:
    monkeypatch.setattr(
        retrieval_metrics,
        "read_peak_working_set_bytes",
        lambda: None,
    )

    result, memory = measure_peak_memory(lambda: [0] * 100_000)

    assert len(result) == 100_000
    assert memory.method == "tracemalloc"
    assert memory.scope == "call"
    assert memory.peak_bytes > 0
    assert tracemalloc.is_tracing() is False


def test_measure_peak_memory_stops_tracemalloc_on_error(monkeypatch) -> None:
    monkeypatch.setattr(
        retrieval_metrics,
        "read_peak_working_set_bytes",
        lambda: None,
    )

    def boom() -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        measure_peak_memory(boom)
    assert tracemalloc.is_tracing() is False


def test_measure_peak_memory_smoke_and_to_dict() -> None:
    result, memory = measure_peak_memory(lambda: 42)
    assert result == 42
    assert memory.method in {"psapi", "tracemalloc"}
    assert memory.peak_bytes > 0
    payload = memory.to_dict()
    assert payload["peak_bytes"] == memory.peak_bytes
    assert payload["method"] == memory.method
    assert payload["scope"] == memory.scope
    assert json.loads(json.dumps(payload, allow_nan=False))

    synthetic = PeakMemory(
        peak_bytes=2 * 1024 * 1024,
        method="psapi",
        scope="process_lifetime",
    )
    assert synthetic.peak_megabytes == pytest.approx(2.0)
    assert synthetic.to_dict()["peak_megabytes"] == pytest.approx(2.0)
