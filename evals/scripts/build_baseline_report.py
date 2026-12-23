"""Build a readable baseline report from the raw evaluation results."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer import INSUFFICIENT_EVIDENCE_ANSWER
from app.config import get_settings


QUESTIONS_PATH = PROJECT_ROOT / "evals" / "datasets" / "questions.jsonl"
RESULTS_PATH = PROJECT_ROOT / "evals" / "results" / "baseline.jsonl"
REPORT_PATH = PROJECT_ROOT / "evals" / "reports" / "baseline.md"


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


def evidence_is_covered(
    evidence: dict[str, Any],
    citations: list[dict[str, Any]],
) -> bool:
    expected_heading = [
        str(part) for part in evidence.get("heading", [])
    ]

    for citation in citations:
        if not source_matches(
            str(evidence["source"]),
            str(citation.get("source", "")),
        ):
            continue
        if not heading_matches(
            expected_heading,
            [str(part) for part in citation.get("heading_path", [])],
        ):
            continue
        return True
    return False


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
            if not evidence_is_covered(evidence, citations)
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
        reasons.append("runtime errors: " + "; ".join(map(str, result["errors"])))

    return not reasons, reasons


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
) -> str:
    questions = load_jsonl(QUESTIONS_PATH)
    results = load_jsonl(RESULTS_PATH)
    questions_by_id = {str(question["id"]): question for question in questions}
    settings = get_settings()

    if [question["id"] for question in questions] != [
        result["id"] for result in results
    ]:
        raise ValueError("questions and results must contain the same ordered IDs")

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
    total_tokens = sum(
        int(result["token_usage"]["total_tokens"]) for _, result, _, _ in scored
    )
    estimated_cost = sum(
        float(result["token_usage"]["estimated_cost"])
        for _, result, _, _ in scored
    )
    average_latency_ms = (
        sum(float(result["latency_ms"]) for _, result, _, _ in scored)
        / len(scored)
    )
    total_errors = sum(len(result["errors"]) for _, result, _, _ in scored)
    answer_model = str(results[0]["model"])

    lines = [
        "# Week 4 Evaluation Baseline",
        "",
        f"Run date: {run_date}",
        "",
        "Corpus:",
        "",
        "- `README.md`",
        "- `docs/architecture.md`",
        "",
        "Configuration:",
        "",
        f"- Embedding model: `{settings.embedding_model}`",
        f"- Answer model: `{answer_model}`",
        (
            "- Candidate pool: "
            f"`{max(settings.top_k * 4, 20)}` chunks before reranking"
        ),
        f"- Candidate retrieval: `top_k={settings.top_k}`",
        f"- Selected context: `context_k={settings.context_k}`",
        f"- Questions: `{len(scored)}`",
        "",
        "Scoring is strict: an answerable question passes only when it returns an",
        "answer with citations that cover every expected source and heading. An",
        "unanswerable question passes only when it returns the shared refusal and",
        "no citations.",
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
            f"- Overall: {passed_count}/{len(scored)} passed",
            (
                "- Answerable: "
                f"{answerable_passed}/{answerable_totals} passed"
            ),
            (
                "- Unanswerable: "
                f"{unanswerable_passed}/{unanswerable_totals} passed"
            ),
            (
                "- Category pass rates: "
                + ", ".join(
                    f"`{category}` "
                    f"{category_passed[category]}/{category_totals[category]}"
                    for category in sorted(category_totals)
                )
            ),
            f"- Total tokens: {total_tokens:,}",
            f"- Estimated cost: ¥{estimated_cost:.5f}",
            f"- Average latency: {average_latency_ms:.1f} ms",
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
            "Raw outputs, retrieval hits, citations, token usage, and trace IDs are",
            "stored in `evals/results/baseline.jsonl`.",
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
    args = parser.parse_args()

    report = build_report(
        run_date=args.run_date,
        unit_tests=args.unit_tests,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"report written to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
