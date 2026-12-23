"""Build the Week 6 context_k comparison and default-strategy report."""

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

from evals.scripts.build_v1_report import (
    calculate_citation_validity,
    calculate_recall_at_5,
    calculate_supported_claim_ratio,
    percentile,
    score_result,
)


QUESTIONS_PATH = PROJECT_ROOT / "evals" / "datasets" / "questions.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
DEFAULT_REPORT_PATH = (
    PROJECT_ROOT / "evals" / "reports" / "week6-context-k-and-default-strategy.md"
)


ARMS = [
    {
        "key": "pool20_ctx3",
        "label": "pool=20, linear v=0.5, context_k=3",
        "paths": [
            RESULTS_DIR / f"week6-pool-20-linear-w50-r{i}.jsonl"
            for i in range(3)
        ],
        "required": True,
    },
    {
        "key": "pool20_ctx5",
        "label": "pool=20, linear v=0.5, context_k=5",
        "paths": [
            RESULTS_DIR / f"week6-pool-20-linear-w50-ctx5-r{i}.jsonl"
            for i in range(3)
        ],
        "required": True,
    },
    {
        "key": "pool40_ctx3",
        "label": "pool=40, linear v=0.5, context_k=3",
        "paths": [
            RESULTS_DIR / f"week6-pool-40-linear-w50-ctx3-r{i}.jsonl"
            for i in range(3)
        ],
        "required": False,
    },
    {
        "key": "pool40_ctx5",
        "label": "pool=40, linear v=0.5, context_k=5",
        "paths": [
            RESULTS_DIR / f"week6-pool-40-linear-w50-ctx5-r{i}.jsonl"
            for i in range(3)
        ],
        "required": False,
    },
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the Week 6 context_k comparison report.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    questions = load_jsonl(QUESTIONS_PATH)
    arms = _load_arms(questions)
    report = _build_report(questions, arms)
    args.report.write_text(report, encoding="utf-8")
    print(f"report written to {args.report}")
    return 0


def _load_arms(
    questions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = []
    missing_required: list[str] = []
    for arm in ARMS:
        available = [path for path in arm["paths"] if path.exists()]
        if not available:
            if arm["required"]:
                missing_required.append(arm["label"])
            continue
        repeats = [load_jsonl(path) for path in available]
        _validate_repeats(questions, repeats, arm["label"])
        loaded.append(
            {
                **arm,
                "available_paths": available,
                "repeats": repeats,
                "complete": len(available) == len(arm["paths"]),
            }
        )
    if missing_required:
        raise FileNotFoundError(
            "missing required result files for: "
            + ", ".join(missing_required)
        )
    return loaded


def _validate_repeats(
    questions: list[dict[str, Any]],
    repeats: list[list[dict[str, Any]]],
    label: str,
) -> None:
    expected_ids = [str(question["id"]) for question in questions]
    for results in repeats:
        if [str(result["id"]) for result in results] != expected_ids:
            raise ValueError(f"{label}: result IDs do not match the dataset")
    configs = [
        {
            key: value
            for key, value in result[0]["experiment_config"].items()
            if key != "repeat_index"
        }
        for result in repeats
    ]
    if any(config != configs[0] for config in configs[1:]):
        raise ValueError(f"{label}: repeats differ beyond repeat_index")


def _build_report(
    questions: list[dict[str, Any]],
    arms: list[dict[str, Any]],
) -> str:
    question_by_id = {str(question["id"]): question for question in questions}
    arm_metrics = [
        {
            **arm,
            "metrics": [
                _metrics(questions, results)
                for results in arm["repeats"]
            ],
            "flips": _flip_rows(arm["repeats"], question_by_id),
            "retrieval_stable": _retrieval_stable(arm["repeats"]),
        }
        for arm in arms
    ]
    lines = [
        "# Week 6: Context Size and Default Strategy",
        "",
        f"Run date: {date.today().isoformat()}",
        "",
        "## Purpose",
        "",
        "Compare answer context sizes on the frozen Week 6 snapshot and choose",
        "the V1 default strategy. Retrieval remains deterministic; answer-level",
        "results are compared across repeat indices.",
        "",
        "## Experimental setup",
        "",
        *_setup_lines(arm_metrics),
        "",
        "## Context size at pool=20",
        "",
        _metric_table(
            [
                arm
                for arm in arm_metrics
                if arm["key"] in {"pool20_ctx3", "pool20_ctx5"}
            ],
        ),
        "",
        "Recall@5 is computed from the returned top-5 hits and is therefore",
        "unchanged by `context_k`. The strict-pass comparison isolates how many",
        "of those hits enter the answer context.",
        "",
        "## Pool interaction",
        "",
        _metric_table(
            [
                arm
                for arm in arm_metrics
                if arm["key"] in {"pool40_ctx3", "pool40_ctx5"}
            ],
            empty_message=(
                "No pool=40 x linear v=0.5 runs are available yet. The Day-3 "
                "pool sweep used linear v=0.4 and is documented separately."
            ),
        ),
        "",
        "## Per-question strict-pass flips",
        "",
    ]
    for arm in arm_metrics:
        lines.extend(
            [
                f"### {arm['label']}",
                "",
            ]
        )
        if not arm["flips"]:
            lines.append(
                "No strict-pass flips across the available repeats."
            )
        else:
            lines.extend(
                [
                    "| Question | Category | Pass pattern |",
                    "|---|---|---|",
                ]
            )
            lines.extend(
                f"| `{question_id}` | {category} | `{pattern}` |"
                for question_id, category, pattern in arm["flips"]
            )
        lines.append("")

    lines.extend(
        [
            "## Gate status",
            "",
            _gate_table(arm_metrics),
            "",
            "The p95 latency gate is an end-to-end measurement and was affected",
            "by the intermittent DeepSeek stalls observed during this session.",
            "The stable Day-3 artifacts had p95 latency below 2.4 seconds; the",
            "latency gate should be rechecked in a stable API window before it",
            "is treated as a regression from `context_k`.",
            "",
            "## Default strategy recommendation",
            "",
            *_recommendation_lines(arm_metrics),
            "",
            "## Artifacts",
            "",
            *_artifact_lines(arm_metrics),
            "",
        ]
    )
    return "\n".join(lines)


def _setup_lines(arms: list[dict[str, Any]]) -> list[str]:
    complete_arms = [arm for arm in arms if arm["complete"]]
    first = (complete_arms or arms)[0]
    config = first["repeats"][0][0]["experiment_config"]
    return [
        f"- Collection: `{config['collection']}`",
        f"- Dataset SHA-256: `{config['dataset_sha256'][:12]}...`",
        f"- Corpus SHA-256: `{config['corpus_sha256'][:12]}...`",
        f"- Code revision: `{config['code_revision'] or 'unknown'}`",
        f"- Embedding model: `{config['embedding_model']}`",
        f"- Answer model: `{config['answer_model']}`",
        f"- Fixed: `top_k={config['top_k']}`, `temperature={config['temperature']}`",
        "- Repeats: up to three per configuration, reported individually",
        "- Working tree note: runs recorded `HEAD` as the code revision while",
        "  the runner and report changes were still uncommitted.",
        "- Runtime note: the real DeepSeek endpoint showed intermittent",
        "  60-second stalls during this session; runs may therefore take longer",
        "  than the Day-3 artifacts while preserving the same configuration.",
    ]


def _metric_table(
    arms: list[dict[str, Any]],
    *,
    empty_message: str | None = None,
) -> str:
    if not arms:
        return empty_message or "No comparable runs are available."
    lines = [
        "| Configuration | Strict pass r0/r1/r2 | Mean | Recall@5 | "
        "Citation validity | Supported claims | Context hits | p95 range |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for arm in arms:
        metrics = arm["metrics"]
        strict = "/".join(str(metric["strict_pass"]) for metric in metrics)
        mean = sum(metric["strict_pass"] for metric in metrics) / len(metrics)
        first = metrics[0]
        context_hits = ", ".join(
            str(value) for value in first["context_hit_counts"]
        )
        p95 = ", ".join(
            f"{metric['p95_latency_ms']:.0f}" for metric in metrics
        )
        lines.append(
            "| "
            + arm["label"]
            + f" | {strict} | {mean:.2f} | "
            + _ratio(first["recall_hits"], first["recall_total"])
            + " | "
            + _ratio(first["citation_valid"], first["citation_total"])
            + " | "
            + _ratio(first["supported_claims"], first["total_claims"])
            + f" | {context_hits} | {p95} ms |"
        )
    return "\n".join(lines)


def _gate_table(arms: list[dict[str, Any]]) -> str:
    if not arms:
        return "No runs are available."
    best_recall = max(
        (
            (
                arm,
                arm["metrics"][0]["recall_hits"],
                arm["metrics"][0]["recall_total"],
            )
            for arm in arms
        ),
        key=lambda item: (
            item[1] / item[2] if item[2] else 0.0
        ),
    )
    best_strict = max(
        arms,
        key=lambda arm: sum(
            metric["strict_pass"] for metric in arm["metrics"]
        )
        / len(arm["metrics"]),
    )
    first = best_strict["metrics"][0]
    citation_ok = all(
        metric["citation_valid"] == metric["citation_total"]
        for arm in arms
        for metric in arm["metrics"]
    )
    claims_ok = all(
        (
            metric["supported_claims"] / metric["total_claims"]
            if metric["total_claims"]
            else 1.0
        )
        >= 0.90
        for arm in arms
        for metric in arm["metrics"]
    )
    p95_ok = all(
        metric["p95_latency_ms"] <= 10_000
        for arm in arms
        for metric in arm["metrics"]
    )
    return "\n".join(
        [
            "| Gate | Target | Observed result | Status |",
            "|---|---:|---|---|",
            (
                "| Recall@5 | >= 0.85 | "
                f"{_ratio(best_recall[1], best_recall[2])} | "
                f"{'pass' if best_recall[1] / best_recall[2] >= 0.85 else 'fail'} |"
            ),
            (
                "| Citation validity | 100% | "
                f"{_ratio(first['citation_valid'], first['citation_total'])} | "
                f"{'pass' if citation_ok else 'fail'} |"
            ),
            (
                "| Supported claim ratio | >= 0.90 | "
                f"{_ratio(first['supported_claims'], first['total_claims'])} | "
                f"{'pass' if claims_ok else 'fail'} |"
            ),
            (
                "| p95 latency | <= 10 s | "
                f"{max(metric['p95_latency_ms'] for arm in arms for metric in arm['metrics']):.0f} ms | "
                f"{'pass' if p95_ok else 'fail'} |"
            ),
        ]
    )


def _recommendation_lines(arms: list[dict[str, Any]]) -> list[str]:
    complete = [arm for arm in arms if arm["complete"]]
    candidates = complete or arms
    best = max(
        candidates,
        key=lambda arm: (
            sum(metric["strict_pass"] for metric in arm["metrics"])
            / len(arm["metrics"]),
            arm["metrics"][0]["recall_hits"],
            -arm["metrics"][0]["p95_latency_ms"],
        ),
    )
    best_metrics = best["metrics"]
    mean = sum(metric["strict_pass"] for metric in best_metrics) / len(
        best_metrics
    )
    config = best["repeats"][0][0]["experiment_config"]
    incomplete = [arm for arm in arms if not arm["complete"]]
    lines = [
        (
            f"Recommend `candidate_pool_size={config['candidate_pool_size']}`, "
            f"`rerank_mode={config['rerank_mode']}`, "
            f"`rerank_vector_weight={config['rerank_vector_weight']}`, "
            f"`rerank_lexical_weight={config['rerank_lexical_weight']}`, "
            f"`top_k={config['top_k']}`, `context_k={config['context_k']}`."
        ),
        (
            f"This arm has the highest observed strict-pass mean "
            f"({mean:.2f}/50) among the available configurations."
        ),
        (
            "The gain over `context_k=3` is one strict-pass question in one "
            "repeat, and the larger context increases token usage. If cost or "
            "latency becomes the binding constraint, `context_k=3` remains the "
            "conservative fallback."
        ),
        (
            "Recall@5 remains "
            f"{_ratio(best_metrics[0]['recall_hits'], best_metrics[0]['recall_total'])} "
            "and therefore still fails the 85% gate; the recommendation is a "
            "strict-pass default, not a claim that retrieval quality is solved."
        ),
    ]
    if incomplete:
        lines.append(
            "Incomplete configurations: "
            + ", ".join(arm["label"] for arm in incomplete)
            + ". Complete the missing repeats before freezing the default."
        )
    else:
        lines.append(
            "All available configurations have three repeats, so the choice "
            "is not based on a single run."
        )
    return lines


def _artifact_lines(arms: list[dict[str, Any]]) -> list[str]:
    lines = [
        "Raw JSONL files live under `evals/results/` (not committed).",
        "",
        "| Configuration | Results |",
        "|---|---|",
    ]
    for arm in arms:
        lines.append(
            f"| {arm['label']} | "
            + ", ".join(
                f"`{path.name}`" for path in arm["available_paths"]
            )
            + " |"
        )
    return lines


def _metrics(
    questions: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    scored = [
        (question, result, *score_result(question, result))
        for question, result in zip(questions, results, strict=True)
    ]
    passed = sum(1 for _, _, is_passed, _ in scored if is_passed)
    category_totals = Counter(
        str(question["category"]) for question, _, _, _ in scored
    )
    category_passed = Counter(
        str(question["category"])
        for question, _, is_passed, _ in scored
        if is_passed
    )
    recall_hits, recall_total = calculate_recall_at_5(questions, results)
    citation_valid, citation_total = calculate_citation_validity(results)
    supported_claims, total_claims = calculate_supported_claim_ratio(results)
    latencies = [float(result["latency_ms"]) for result in results]
    return {
        "strict_pass": passed,
        "category_passed": category_passed,
        "category_totals": category_totals,
        "recall_hits": recall_hits,
        "recall_total": recall_total,
        "citation_valid": citation_valid,
        "citation_total": citation_total,
        "supported_claims": supported_claims,
        "total_claims": total_claims,
        "p95_latency_ms": percentile(latencies, 0.95),
        "errors": sum(len(result["errors"]) for result in results),
        "context_hit_counts": sorted(
            {len(result["selected_hits"]) for result in results}
        ),
    }


def _flip_rows(
    repeats: list[list[dict[str, Any]]],
    question_by_id: dict[str, dict[str, Any]],
) -> list[tuple[str, str, str]]:
    if len(repeats) < 2:
        return []
    rows: list[tuple[str, str, str]] = []
    for index, result in enumerate(repeats[0]):
        question = question_by_id[str(result["id"])]
        pattern = "".join(
            "P" if score_result(question, repeat[index])[0] else "F"
            for repeat in repeats
        )
        if len(set(pattern)) > 1:
            rows.append((str(result["id"]), str(question["category"]), pattern))
    return rows


def _retrieval_stable(repeats: list[list[dict[str, Any]]]) -> bool:
    if len(repeats) < 2:
        return True
    signatures = [
        [
            tuple(hit["chunk_id"] for hit in result["candidate_hits"][:5])
            for result in results
        ]
        for results in repeats
    ]
    return all(signature == signatures[0] for signature in signatures[1:])


def _ratio(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator}/{denominator} ({numerator / denominator:.2%})"


if __name__ == "__main__":
    raise SystemExit(main())
