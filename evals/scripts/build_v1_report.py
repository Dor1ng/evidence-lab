"""Build the Week 5 baseline v1 report from raw evaluation results."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import json
import math
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer import INSUFFICIENT_EVIDENCE_ANSWER


QUESTIONS_PATH = PROJECT_ROOT / "evals" / "datasets" / "questions.jsonl"
SPLITS_PATH = PROJECT_ROOT / "evals" / "splits.json"
DEFAULT_RESULTS_PATH = (
    PROJECT_ROOT / "evals" / "results" / "baseline-v1.jsonl"
)
DEFAULT_REPORT_PATH = PROJECT_ROOT / "evals" / "reports" / "baseline-v1.md"
CORPUS_FILES = [
    "README.md",
    "docs/architecture.md",
    "docs/product-requirements.md",
    "docs/retrieval-design.md",
    "docs/evaluation-guide.md",
    "docs/operations-runbook.md",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def normalize_heading(value: str) -> str:
    return normalize_whitespace(value).strip("`").casefold()


def source_matches(expected: str, actual: str) -> bool:
    normalized_expected = expected.replace("\\", "/")
    normalized_actual = actual.replace("\\", "/")
    return (
        normalized_expected == normalized_actual
        or Path(normalized_expected).name == Path(normalized_actual).name
    )


def heading_matches(expected: list[str], actual: list[str]) -> bool:
    expected_parts = [normalize_heading(part) for part in expected]
    actual_parts = [normalize_heading(part) for part in actual]
    if not expected_parts:
        return True

    expected_index = 0
    for actual_part in actual_parts:
        if actual_part == expected_parts[expected_index]:
            expected_index += 1
            if expected_index == len(expected_parts):
                return True
    return False


def citation_evidence_is_covered(
    evidence: dict[str, Any],
    citations: list[dict[str, Any]],
) -> bool:
    return any(
        source_matches(
            str(evidence["source"]),
            str(citation.get("source", "")),
        )
        and heading_matches(
            [str(part) for part in evidence.get("heading", [])],
            [str(part) for part in citation.get("heading_path", [])],
        )
        for citation in citations
    )


def retrieval_evidence_is_covered(
    evidence: dict[str, Any],
    hits: list[dict[str, Any]],
) -> bool:
    return any(
        source_matches(
            str(evidence["source"]),
            str(hit.get("source", "")),
        )
        and heading_matches(
            [str(part) for part in evidence.get("heading", [])],
            [str(part) for part in hit.get("heading_path", [])],
        )
        for hit in hits
    )


def score_result(
    question: dict[str, Any],
    result: dict[str, Any],
) -> tuple[bool, list[str]]:
    answer = normalize_whitespace(str(result["answer"]))
    citations = result["citations"]
    reasons: list[str] = []

    if bool(question["answerable"]):
        if answer == normalize_whitespace(INSUFFICIENT_EVIDENCE_ANSWER):
            reasons.append("answerable question was refused")
        if not citations:
            reasons.append("no citations returned")

        missing_evidence = [
            evidence
            for evidence in question["expected_sources"]
            if not citation_evidence_is_covered(evidence, citations)
        ]
        if missing_evidence:
            reasons.append(
                "expected evidence not cited: "
                + ", ".join(
                    f"{evidence['source']} > "
                    + " > ".join(evidence["heading"])
                    for evidence in missing_evidence
                )
            )
    else:
        if answer != normalize_whitespace(INSUFFICIENT_EVIDENCE_ANSWER):
            reasons.append("unanswerable question did not use refusal text")
        if citations:
            reasons.append("unanswerable question returned citations")

    if result["errors"]:
        reasons.append(
            "runtime errors: " + "; ".join(map(str, result["errors"]))
        )

    return not reasons, reasons


def calculate_recall_at_5(
    questions: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> tuple[int, int]:
    covered = 0
    total = 0
    for question, result in zip(questions, results, strict=True):
        expected_sources = question["expected_sources"]
        if not expected_sources:
            continue
        top_hits = result["candidate_hits"][:5]
        total += len(expected_sources)
        covered += sum(
            1
            for evidence in expected_sources
            if retrieval_evidence_is_covered(evidence, top_hits)
        )
    return covered, total


def calculate_citation_validity(
    results: list[dict[str, Any]],
) -> tuple[int, int]:
    valid = 0
    total = 0
    for result in results:
        selected_ids = {
            str(hit["chunk_id"]) for hit in result["selected_hits"]
        }
        for citation in result["citations"]:
            total += 1
            if str(citation["chunk_id"]) in selected_ids:
                valid += 1
    return valid, total


def calculate_supported_claim_ratio(
    results: list[dict[str, Any]],
) -> tuple[int, int]:
    claims = [
        claim
        for result in results
        for claim in result.get("claims", [])
    ]
    supported = sum(
        1
        for claim in claims
        if claim["support_status"] == "supported"
    )
    return supported, len(claims)


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(
        0,
        min(
            len(ordered) - 1,
            math.ceil(percentile_value * len(ordered)) - 1,
        ),
    )
    return ordered[index]


def format_citations(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return "- none"
    return "\n".join(
        "- "
        + str(citation["source"])
        + " > "
        + " > ".join(str(part) for part in citation["heading_path"])
        for citation in citations
    )


def build_report(
    *,
    run_date: str,
    unit_tests: int | None,
    results_path: Path = DEFAULT_RESULTS_PATH,
    title: str = "Week 5 Evaluation Baseline v1",
) -> str:
    questions = load_jsonl(QUESTIONS_PATH)
    results = load_jsonl(results_path)
    questions_by_id = {str(question["id"]): question for question in questions}
    experiment_config = results[0].get("experiment_config")
    if not isinstance(experiment_config, dict):
        raise ValueError(
            "raw results do not contain an experiment_config snapshot; "
            "rerun the experiment before building the report"
        )
    if experiment_config.get("evaluation_mode", "full") != "full":
        raise ValueError(
            "retrieval-only results cannot be used for the end-to-end report"
        )
    dataset_split = str(experiment_config.get("dataset_split", "all"))
    questions = _filter_questions(questions, dataset_split)

    if [question["id"] for question in questions] != [
        result["id"] for result in results
    ]:
        raise ValueError(
            "questions and results must contain the same ordered IDs"
        )

    scored: list[tuple[dict[str, Any], dict[str, Any], bool, list[str]]] = []
    for result in results:
        question = questions_by_id[str(result["id"])]
        passed, reasons = score_result(question, result)
        scored.append((question, result, passed, reasons))

    passed_count = sum(1 for _, _, passed, _ in scored if passed)
    category_totals = Counter(
        str(question["category"]) for question, _, _, _ in scored
    )
    category_passed = Counter(
        str(question["category"])
        for question, _, passed, _ in scored
        if passed
    )
    answerable_totals = sum(
        1 for question, _, _, _ in scored if bool(question["answerable"])
    )
    answerable_passed = sum(
        1
        for question, _, passed, _ in scored
        if bool(question["answerable"]) and passed
    )
    unanswerable_totals = len(scored) - answerable_totals
    unanswerable_passed = passed_count - answerable_passed
    recall_covered, recall_total = calculate_recall_at_5(
        questions,
        results,
    )
    citation_valid, citation_total = calculate_citation_validity(results)
    supported_claims, total_claims = calculate_supported_claim_ratio(results)
    total_tokens = sum(
        int(result["token_usage"]["total_tokens"]) for _, result, _, _ in scored
    )
    estimated_cost = sum(
        float(result["token_usage"]["estimated_cost"])
        for _, result, _, _ in scored
    )
    latencies = [float(result["latency_ms"]) for _, result, _, _ in scored]
    average_latency_ms = sum(latencies) / len(latencies)
    p95_latency_ms = percentile(latencies, 0.95)
    total_errors = sum(len(result["errors"]) for _, result, _, _ in scored)
    answer_model = str(results[0]["model"])
    collections = sorted(
        {
            str(result.get("collection", "default"))
            for result in results
        }
    )

    lines = [
        f"# {title}",
        "",
        f"Run date: {run_date}",
        "",
        "Corpus:",
        "",
        *[f"- `{path}`" for path in CORPUS_FILES],
        "",
        "Configuration:",
        "",
        f"- Embedding model: `{experiment_config['embedding_model']}`",
        f"- Answer model: `{answer_model}`",
        (
            "- Candidate pool: "
            f"`{experiment_config['candidate_pool_size']}` chunks before "
            "reranking"
        ),
        (
            "- Candidate retrieval: "
            f"`top_k={experiment_config['top_k']}`"
        ),
        (
            "- Selected context: "
            f"`context_k={experiment_config['context_k']}`"
        ),
        f"- Rerank mode: `{experiment_config['rerank_mode']}`",
        (
            "- Rerank weights: "
            f"`vector={experiment_config['rerank_vector_weight']}`, "
            f"`lexical={experiment_config['rerank_lexical_weight']}`"
        ),
        f"- RRF k: `{experiment_config['rrf_k']}`",
        f"- Collection: `{', '.join(collections)}`",
        f"- Dataset split: `{dataset_split}`",
        f"- Questions: `{len(scored)}`",
        "",
        "Scoring is strict: an answerable question passes only when it returns an",
        "answer whose citations cover every expected source and heading. An",
        "unanswerable or conflicting question passes only when it returns the",
        "shared refusal and no citations.",
        "",
        "## Summary",
        "",
        "| ID | Category | Result |",
        "|---|---|---|",
    ]
    lines.extend(
        f"| {question['id']} | {question['category']} | "
        f"{'PASS' if passed else 'FAIL'} |"
        for question, _, passed, _ in scored
    )
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            (
                "- Strict pass rate: "
                f"{passed_count}/{len(scored)} "
                f"({_ratio(passed_count, len(scored)):.2%})"
            ),
            f"- Answerable: {answerable_passed}/{answerable_totals} passed",
            f"- Unanswerable/conflict: "
            f"{unanswerable_passed}/{unanswerable_totals} passed",
            (
                "- Category pass rates: "
                + ", ".join(
                    f"`{category}` "
                    f"{category_passed[category]}/{category_totals[category]}"
                    for category in sorted(category_totals)
                )
            ),
            (
                "- Recall@5: "
                f"{recall_covered}/{recall_total} "
                f"({_ratio(recall_covered, recall_total):.2%})"
            ),
            (
                "- Citation validity: "
                f"{citation_valid}/{citation_total} "
                f"({_ratio(citation_valid, citation_total):.2%})"
            ),
            (
                "- Supported Claim ratio: "
                f"{supported_claims}/{total_claims} "
                f"({_ratio(supported_claims, total_claims):.2%})"
            ),
            f"- Total tokens: {total_tokens:,}",
            f"- Estimated cost: ¥{estimated_cost:.5f}",
            (
                "- Average cost per question: "
                f"¥{_ratio(estimated_cost, len(scored)):.5f}"
            ),
            f"- Average latency: {average_latency_ms:.1f} ms",
            f"- p95 latency: {p95_latency_ms:.1f} ms",
            f"- Retrieval or answer errors: {total_errors}",
        ]
    )
    if unit_tests is not None:
        lines.append(f"- Unit tests: {unit_tests} passed")

    failed = [
        (question, reasons)
        for question, _, passed, reasons in scored
        if not passed
    ]
    if failed:
        lines.extend(["", "## Failed Cases", ""])
        for question, reasons in failed:
            lines.append(f"- `{question['id']}`: {'; '.join(reasons)}")

    lines.extend(["", "## Outputs", ""])
    for question, result, passed, reasons in scored:
        lines.extend(
            [
                f"### {question['id']} {'PASS' if passed else 'FAIL'}",
                "",
                f"Question: {question['query']}",
                "",
                f"Expected: {question['expected_answer']}",
                "",
                f"Answer: {result['answer']}",
                "",
                "Claims:",
                "",
                _format_claims(result.get("claims", [])),
                "",
                "Citations:",
                "",
                format_citations(result["citations"]),
            ]
        )
        if reasons:
            lines.extend(["", "Failure reason: " + "; ".join(reasons)])
        lines.append("")

    lines.extend(
        [
            "Raw outputs, retrieval hits, citations, Claims, token usage, and",
            f"trace IDs are stored in `{results_path.relative_to(PROJECT_ROOT)}`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-date",
        default=date.today().isoformat(),
    )
    parser.add_argument("--unit-tests", type=int)
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
    )
    parser.add_argument(
        "--title",
        default="Week 5 Evaluation Baseline v1",
    )
    args = parser.parse_args()

    report = build_report(
        run_date=args.run_date,
        unit_tests=args.unit_tests,
        results_path=args.results,
        title=args.title,
    )
    args.report.write_text(report, encoding="utf-8")
    print(f"report written to {args.report}")
    return 0


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _filter_questions(
    questions: list[dict[str, Any]],
    split: str,
) -> list[dict[str, Any]]:
    if split == "all":
        return questions
    if split not in {"dev", "test"}:
        raise ValueError(f"unsupported dataset split: {split}")
    payload = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    split_ids = {str(item) for item in payload[split]}
    return [
        question
        for question in questions
        if str(question["id"]) in split_ids
    ]


def _format_claims(claims: list[dict[str, Any]]) -> str:
    if not claims:
        return "- none"
    return "\n".join(
        "- "
        + str(claim["text"])
        + " ["
        + ", ".join(
            str(link["citation_id"]) for link in claim["evidence"]
        )
        + "]"
        + f" ({claim['support_status']})"
        for claim in claims
    )


if __name__ == "__main__":
    raise SystemExit(main())
