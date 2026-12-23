"""Compare rerank strategies on the development split (task 01).

The script has three operating modes:

1. Read / report mode (default): load existing per-strategy retrieval-only
   JSONL files (for example the lead's ``task01-dev-*.jsonl``), compute
   Recall@5 / MRR@5 / nDCG@5 with :mod:`evals.retrieval_metrics`, stage
   rankings, latency, fallback and peak memory, then write::

       compare-rerank-summary.json
       compare-rerank.md
       compare-rerank-per-question.jsonl

2. ``--run``: rerun the four strategies (vector_only, hybrid_merge,
   hybrid_linear, hybrid_cross_encoder) in dedicated worker subprocesses,
   writing ``compare-rerank-run-<strategy>.jsonl`` and measuring per-strategy
   peak memory with ``measure_peak_memory`` (psapi PeakWorkingSetSize on
   Windows, tracemalloc fallback).

3. ``--measure-memory``: keep the existing JSONL files for the metrics but
   run one dedicated subprocess per strategy to measure peak memory; writes
   ``compare-rerank-memory.json`` and ``compare-rerank-memory-<strategy>.jsonl``.

The four strategies are identified from each result's ``experiment_config``
(``rerank_mode`` plus ``lexical_recall_enabled``), so filenames do not need to
follow a fixed pattern:

- ``vector_only``: ``rerank_mode=none`` and lexical recall disabled
- ``hybrid_merge``: ``rerank_mode=none`` and lexical recall enabled
- ``hybrid_linear``: ``rerank_mode=linear``
- ``hybrid_cross_encoder``: ``rerank_mode=cross_encoder``

Metric definitions come from :mod:`evals.retrieval_metrics` (source+heading
matching identical to ``build_v1_report.retrieval_evidence_is_covered``).
``candidate_hits`` is the primary ranking (returned top-k); ``selected_hits``
and the four recorded ranking stages are reported alongside.  The dev split
has 35 questions: 24 answerable questions with expected evidence are scored,
while conflict/unanswerable questions have no ``expected_sources`` and are
skipped by the IR metrics.

Peak memory is never inferred: it is either measured in a dedicated
subprocess (``measure_peak_memory``) or reported as ``null`` / "未测".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.retrieval_metrics import (  # noqa: E402
    RELEVANCE_LABEL_DEFINITION,
    QuestionRetrievalScore,
    evaluate_retrieval,
    load_jsonl,
    measure_peak_memory,
    read_peak_working_set_bytes,
    score_question,
)

WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
TASK_TMP = PROJECT_ROOT / ".runtime" / "experiments"
DEFAULT_RESULTS_DIR = TASK_TMP / "results"
DEFAULT_RUNTIME_DIR = PROJECT_ROOT / ".runtime" / "week5-v1"
DEFAULT_HF_HOME = Path(os.environ.get("HF_HOME") or WORKSPACE_ROOT / ".cache" / "huggingface")
QUESTIONS_PATH = PROJECT_ROOT / "evals" / "datasets" / "questions.jsonl"
SPLITS_PATH = PROJECT_ROOT / "evals" / "splits.json"

SCHEMA_VERSION = "compare-rerank-v1"
MEMORY_SCHEMA_VERSION = "compare-rerank-memory-v1"
K = 5

STRATEGY_ORDER: tuple[str, ...] = (
    "vector_only",
    "hybrid_merge",
    "hybrid_linear",
    "hybrid_cross_encoder",
)
STRATEGY_LABELS: dict[str, str] = {
    "vector_only": "纯向量（rerank_mode=none，无词法）",
    "hybrid_merge": "混合召回仅合并（rerank_mode=none，含词法）",
    "hybrid_linear": "混合召回 + 线性重排（rerank_mode=linear）",
    "hybrid_cross_encoder": "混合召回 + Cross-Encoder（rerank_mode=cross_encoder）",
}
STRATEGY_RUN_ARGS: dict[str, list[str]] = {
    "vector_only": ["--rerank-mode", "none", "--no-lexical-recall"],
    "hybrid_merge": ["--rerank-mode", "none"],
    "hybrid_linear": ["--rerank-mode", "linear"],
    "hybrid_cross_encoder": ["--rerank-mode", "cross_encoder"],
}
STAGE_NAMES: tuple[str, ...] = (
    "after_merge",
    "after_rerank",
    "after_source_penalty",
    "after_context_selection",
)
STAGE_PAIRS: tuple[tuple[str, str], ...] = (
    ("after_merge", "after_rerank"),
    ("after_rerank", "after_source_penalty"),
    ("after_source_penalty", "after_context_selection"),
)
HIT_FIELDS: tuple[str, ...] = (
    "selected_hits",
    "candidate_hits",
    "reranked_hits",
    "raw_candidates",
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


def _percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile, matching ``build_v1_report.percentile``."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(
        0,
        min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1),
    )
    return ordered[index]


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


def _input_priority(path: Path) -> int:
    """Prefer the lead's canonical ``task01-dev-*`` runs over memory probes.

    ``--measure-memory`` writes ``compare-rerank-memory-*.jsonl`` purely to
    measure peak memory; those files replay the same retrieval under a
    separate process, so their latency must not replace the canonical
    ``task01-dev-*`` measurements.  Explicit ``--inputs`` always wins (the
    caller sets priority 1000).
    """
    stem = path.stem
    if stem.startswith("task01-dev-"):
        return 100
    if stem.startswith("compare-rerank-run-"):
        return 90
    if stem.startswith("compare-rerank-memory-"):
        return 10
    return 60


def _strategy_from_config(config: dict[str, Any]) -> str | None:
    mode = config.get("rerank_mode")
    lexical = config.get("lexical_recall_enabled", True)
    if mode == "none":
        return "hybrid_merge" if lexical else "vector_only"
    if mode == "linear":
        return "hybrid_linear"
    if mode == "cross_encoder":
        return "hybrid_cross_encoder"
    return None


def _tail(text: str, limit: int = 2000) -> str:
    return text[-limit:] if len(text) > limit else text


# ---------------------------------------------------------------------------
# Input discovery
# ---------------------------------------------------------------------------


def _inspect_input(
    path: Path,
    *,
    split: str,
    expected_ids: set[str],
    strategy_hint: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Return (info, skip_reason) for one candidate JSONL file."""
    try:
        rows = load_jsonl(path)
    except (OSError, ValueError) as exc:
        return None, f"无法读取: {exc}"
    if not rows:
        return None, "空文件"
    config = rows[0].get("experiment_config")
    if not isinstance(config, dict):
        if strategy_hint is None:
            return None, "缺少 experiment_config"
        config = {}
    elif strategy_hint is None:
        if config.get("evaluation_mode") != "retrieval":
            return None, "非 retrieval-only"
        if config.get("dataset_split") != split:
            return None, f"split={config.get('dataset_split')}"
    ids = [str(row.get("id")) for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != expected_ids:
        return None, "题目 ID 与 split 不一致或重复"

    strategy = strategy_hint or _strategy_from_config(config)
    if strategy is None:
        return None, f"未知 rerank_mode={config.get('rerank_mode')!r}"
    if strategy not in STRATEGY_ORDER:
        return None, f"未知策略: {strategy}"
    return {
        "strategy": strategy,
        "path": path,
        "mtime": path.stat().st_mtime,
        "priority": _input_priority(path),
        "config": config,
        "row_count": len(rows),
    }, None


def discover_inputs(
    results_dir: Path,
    *,
    split: str,
    expected_ids: set[str],
    explicit: dict[str, Path] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Discover one retrieval-only JSONL per strategy.

    Returns (chosen, diagnostics). Explicit ``strategy=path`` entries win over
    auto-discovery. When several files match one strategy, the newest wins.
    """
    explicit = explicit or {}
    chosen: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, str] = {}

    for strategy, raw_path in explicit.items():
        if strategy not in STRATEGY_ORDER:
            raise ValueError(
                f"unknown strategy in --inputs: {strategy!r}; "
                f"expected one of {', '.join(STRATEGY_ORDER)}"
            )
        path = Path(raw_path)
        info, reason = _inspect_input(
            path,
            split=split,
            expected_ids=expected_ids,
            strategy_hint=strategy,
        )
        if info is None:
            raise ValueError(f"--inputs {strategy}={path}: {reason}")
        info["priority"] = 1000
        chosen[strategy] = info

    candidates: dict[str, list[dict[str, Any]]] = {}
    if results_dir.exists():
        for path in sorted(results_dir.glob("*.jsonl")):
            if not path.is_file():
                continue
            # Known non-retrieval artifacts in the shared results directory.
            if path.name.startswith(
                (
                    "compare-rerank-per-question",
                    "compare-rerank-summary",
                    "gate-",
                    "lead-",
                    "task02-full-",
                    "evidence-gate-",
                )
            ):
                continue
            info, reason = _inspect_input(
                path,
                split=split,
                expected_ids=expected_ids,
            )
            if info is None:
                diagnostics.setdefault("ignored", "")
                diagnostics["ignored"] += (
                    f"{path.name}: {reason}; "
                )
                continue
            if info["strategy"] in chosen:
                diagnostics["ignored"] = diagnostics.get("ignored", "") + (
                    f"{path.name}: 已由显式 --inputs 覆盖; "
                )
                continue
            candidates.setdefault(info["strategy"], []).append(info)

    for strategy, infos in candidates.items():
        infos.sort(
            key=lambda item: (item["priority"], item["mtime"]),
            reverse=True,
        )
        chosen[strategy] = infos[0]
        if len(infos) > 1:
            diagnostics.setdefault("duplicates", "")
            diagnostics["duplicates"] += (
                f"{strategy}: chose {infos[0]['path'].name} "
                f"(priority {infos[0]['priority']}), ignored "
                + ", ".join(
                    f"{item['path'].name} (priority {item['priority']})"
                    for item in infos[1:]
                )
                + "; "
            )

    return chosen, diagnostics


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _latency_stats(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    values = [float(row.get("latency_ms", 0.0)) for row in rows]
    ids = [str(row.get("id")) for row in rows]
    if not values:
        return {"count": 0}
    first_value = values[0]
    rest = values[1:]
    return {
        "count": len(values),
        "unit": "ms",
        "scope": "retrieval trace latency_ms (retrieval-only run)",
        "mean": sum(values) / len(values),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "p95_excluding_first_query": (
            _percentile(rest, 0.95) if rest else first_value
        ),
        "min": min(values),
        "max": max(values),
        "first_query_id": ids[0],
        "first_query_latency_ms": first_value,
        "p95_method": "nearest-rank (same as build_v1_report.percentile)",
        "cold_start_note": (
            "retrieval-only latency; for cross-encoder the first query "
            "includes model loading, so p95 may include cold start; "
            "p95_excluding_first_query is reported as well"
        ),
    }


def _chunk_map(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for field in HIT_FIELDS:
        for hit in result.get(field) or []:
            chunk_id = str(hit.get("chunk_id", ""))
            if not chunk_id or chunk_id in mapping:
                continue
            mapping[chunk_id] = {
                "source": hit.get("source"),
                "heading_path": hit.get("heading_path", []),
            }
    return mapping


def _stage_hits(
    result: dict[str, Any],
    stage_ids: list[Any],
    mapping: dict[str, dict[str, Any]],
    *,
    k: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    hits: list[dict[str, Any]] = []
    missing: list[str] = []
    for chunk_id in stage_ids[:k]:
        key = str(chunk_id)
        hit = mapping.get(key)
        if hit is None:
            missing.append(key)
            continue
        hits.append(hit)
    return hits, missing


def _question_metrics(
    question_id: str,
    expected_sources: Any,
    hits: list[dict[str, Any]],
    *,
    k: int,
) -> dict[str, Any]:
    score: QuestionRetrievalScore = score_question(
        question_id,
        expected_sources,
        hits,
        k=k,
    )
    return score.to_dict()


def analyse_strategy(
    strategy: str,
    info: dict[str, Any],
    questions: list[dict[str, Any]],
    *,
    k: int = K,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Analyse one strategy JSONL; return (summary block, per-question rows)."""
    results = load_jsonl(info["path"])
    result_by_id = {str(row["id"]): row for row in results}
    result_order = [str(row["id"]) for row in results]
    question_ids = [str(question["id"]) for question in questions]

    # evaluate_retrieval validates missing/extra/duplicate IDs strictly.
    candidate_metrics = evaluate_retrieval(
        questions,
        results,
        k=k,
        hits_field="candidate_hits",
    )
    selected_metrics = evaluate_retrieval(
        questions,
        results,
        k=k,
        hits_field="selected_hits",
    )
    candidate_by_id = {
        item.id: item for item in candidate_metrics.per_question
    }
    selected_by_id = {
        item.id: item for item in selected_metrics.per_question
    }

    # Per-question stage metrics and top-5 rank changes.
    stage_question_metrics: dict[str, dict[str, dict[str, Any]]] = {
        stage: {} for stage in STAGE_NAMES
    }
    stage_missing_hits: dict[str, int] = {stage: 0 for stage in STAGE_NAMES}
    per_question: list[dict[str, Any]] = []
    for question in questions:
        question_id = str(question["id"])
        result = result_by_id[question_id]
        expected = question.get("expected_sources") or []
        mapping = _chunk_map(result)
        stages = result.get("ranking_stages") or {}
        stage_hits_by_name: dict[str, list[dict[str, Any]]] = {}
        stage_metric_row: dict[str, Any] = {}
        for stage in STAGE_NAMES:
            stage_ids = stages.get(stage) or []
            hits, missing = _stage_hits(result, stage_ids, mapping, k=k)
            stage_missing_hits[stage] += len(missing)
            stage_hits_by_name[stage] = hits
            if expected:
                metric = _question_metrics(
                    question_id,
                    expected,
                    hits,
                    k=k,
                )
                stage_question_metrics[stage][question_id] = metric
                stage_metric_row[stage] = {
                    key: metric[key]
                    for key in (
                        "recall",
                        "reciprocal_rank",
                        "ndcg",
                        "covered_count",
                        "expected_count",
                        "first_relevant_rank",
                    )
                }
            else:
                stage_metric_row[stage] = None

        stage_top5 = {
            stage: [str(item) for item in (stages.get(stage) or [])[:k]]
            for stage in STAGE_NAMES
        }
        per_question.append(
            {
                "strategy": strategy,
                "id": question_id,
                "category": question.get("category"),
                "evaluated": bool(expected),
                "candidate": (
                    candidate_by_id[question_id].to_dict()
                    if question_id in candidate_by_id
                    else None
                ),
                "selected": (
                    selected_by_id[question_id].to_dict()
                    if question_id in selected_by_id
                    else None
                ),
                "stages": stage_metric_row,
                "latency_ms": float(result.get("latency_ms", 0.0)),
                "fallback": bool(result.get("rerank_fallback")),
                "effective_rerank_mode": result.get("effective_rerank_mode"),
                "requested_rerank_mode": result.get("experiment_config", {}).get(
                    "rerank_mode"
                ),
                "errors": list(result.get("errors") or []),
                "stage_top5_chunk_ids": stage_top5,
            }
        )

    stage_summary: dict[str, Any] = {}
    for stage in STAGE_NAMES:
        metrics = list(stage_question_metrics[stage].values())
        expected_total = sum(item["expected_count"] for item in metrics)
        covered_total = sum(item["covered_count"] for item in metrics)
        evaluated = len(metrics)
        stage_summary[stage] = {
            "evaluated_question_count": evaluated,
            "expected_evidence_count": expected_total,
            "covered_evidence_count": covered_total,
            "recall_at_k": (
                covered_total / expected_total if expected_total else 0.0
            ),
            "mrr_at_k": (
                sum(item["reciprocal_rank"] for item in metrics) / evaluated
                if evaluated
                else 0.0
            ),
            "ndcg_at_k": (
                sum(item["ndcg"] for item in metrics) / evaluated
                if evaluated
                else 0.0
            ),
            "missing_stage_hits": stage_missing_hits[stage],
        }

    stage_changes: dict[str, Any] = {}
    for left, right in STAGE_PAIRS:
        changed_ids: list[str] = []
        set_changed_ids: list[str] = []
        for row in per_question:
            left_ids = row["stage_top5_chunk_ids"][left]
            right_ids = row["stage_top5_chunk_ids"][right]
            if left_ids != right_ids:
                changed_ids.append(row["id"])
                if set(left_ids) != set(right_ids):
                    set_changed_ids.append(row["id"])
        stage_changes[f"{left}_to_{right}"] = {
            "changed": len(changed_ids),
            "changed_question_ids": changed_ids,
            "top5_set_changed": len(set_changed_ids),
            "top5_set_changed_question_ids": set_changed_ids,
            "denominator": len(per_question),
        }

    effective_modes = Counter(
        str(row.get("effective_rerank_mode")) for row in results
    )
    requested_modes = Counter(
        str(row.get("experiment_config", {}).get("rerank_mode"))
        for row in results
    )
    fallback_ids = [
        str(row["id"]) for row in results if row.get("rerank_fallback")
    ]
    error_rows = [
        (str(row["id"]), list(row.get("errors") or []))
        for row in results
        if row.get("errors")
    ]

    # Fallback rows must not count as a successful new-model run: report
    # metrics over non-fallback rows separately when any fallback occurred.
    successful_masks: dict[str, Any] | None = None
    if fallback_ids:
        fallback_set = set(fallback_ids)
        good_questions = [
            question
            for question in questions
            if str(question["id"]) not in fallback_set
        ]
        good_results = [
            row for row in results if str(row["id"]) not in fallback_set
        ]
        if good_results:
            good_candidate = evaluate_retrieval(
                good_questions,
                good_results,
                k=k,
                hits_field="candidate_hits",
            )
            good_selected = evaluate_retrieval(
                good_questions,
                good_results,
                k=k,
                hits_field="selected_hits",
            )
            successful_masks = {
                "evaluated_question_count": len(good_questions),
                "candidate_hits": {
                    "recall_at_k": good_candidate.recall_at_k,
                    "mrr_at_k": good_candidate.mrr_at_k,
                    "ndcg_at_k": good_candidate.ndcg_at_k,
                    "expected_evidence_count": (
                        good_candidate.expected_evidence_count
                    ),
                    "covered_evidence_count": (
                        good_candidate.covered_evidence_count
                    ),
                },
                "selected_hits": {
                    "recall_at_k": good_selected.recall_at_k,
                    "mrr_at_k": good_selected.mrr_at_k,
                    "ndcg_at_k": good_selected.ndcg_at_k,
                    "expected_evidence_count": (
                        good_selected.expected_evidence_count
                    ),
                    "covered_evidence_count": (
                        good_selected.covered_evidence_count
                    ),
                },
                "note": (
                    "fallback rows are excluded here and are not counted as "
                    "successful runs of the requested strategy"
                ),
            }

    config = info.get("config") or {}
    summary: dict[str, Any] = {
        "strategy": strategy,
        "label": STRATEGY_LABELS.get(strategy, strategy),
        "source_jsonl": str(info["path"]),
        "row_count": len(results),
        "id_order_matches_questions": result_order == question_ids,
        "run_config": {
            key: config.get(key)
            for key in (
                "evaluation_mode",
                "dataset_split",
                "experiment_name",
                "collection",
                "candidate_pool_size",
                "top_k",
                "context_k",
                "rerank_mode",
                "lexical_recall_enabled",
                "rerank_vector_weight",
                "rerank_lexical_weight",
                "lexical_heading_weight",
                "source_diversity_penalty",
                "context_dedup_enabled",
                "rrf_k",
                "rerank_model",
                "rerank_model_revision",
                "rerank_max_length",
                "rerank_batch_size",
                "rerank_device",
                "rerank_fallback",
                "answer_model",
                "embedding_model",
            )
        },
        "metrics": {
            "k": k,
            "evaluated_question_count": (
                candidate_metrics.evaluated_question_count
            ),
            "skipped_question_ids": list(
                candidate_metrics.skipped_question_ids
            ),
            "expected_evidence_count": (
                candidate_metrics.expected_evidence_count
            ),
            "covered_evidence_count": (
                candidate_metrics.covered_evidence_count
            ),
            "candidate_hits": {
                "recall_at_k": candidate_metrics.recall_at_k,
                "mrr_at_k": candidate_metrics.mrr_at_k,
                "ndcg_at_k": candidate_metrics.ndcg_at_k,
            },
            "selected_hits": {
                "recall_at_k": selected_metrics.recall_at_k,
                "mrr_at_k": selected_metrics.mrr_at_k,
                "ndcg_at_k": selected_metrics.ndcg_at_k,
                "expected_evidence_count": (
                    selected_metrics.expected_evidence_count
                ),
                "covered_evidence_count": (
                    selected_metrics.covered_evidence_count
                ),
            },
            "relevance_label_definition": RELEVANCE_LABEL_DEFINITION,
        },
        "stages": stage_summary,
        "stage_top5_changes": stage_changes,
        "latency_ms": _latency_stats(results),
        "fallback": {
            "requested_modes": dict(requested_modes),
            "effective_modes": dict(effective_modes),
            "fallback_count": len(fallback_ids),
            "fallback_question_ids": fallback_ids,
            "note": (
                "fallback rows use the linear reranker; they are not counted "
                "as successful runs of the requested strategy"
            ),
        },
        "errors": {
            "question_count": len(error_rows),
            "question_ids": [item[0] for item in error_rows],
            "details": [
                {"id": item[0], "errors": item[1]} for item in error_rows
            ],
        },
    }
    if successful_masks is not None:
        summary["metrics_excluding_fallback"] = successful_masks
    return summary, per_question


# ---------------------------------------------------------------------------
# Worker subprocesses (run_eval + measure_peak_memory)
# ---------------------------------------------------------------------------


def _run_eval_argv(
    args: argparse.Namespace,
    strategy: str,
    *,
    output: Path,
) -> list[str]:
    argv = [
        "--data-dir",
        str(args.data_dir),
        "--collection",
        args.collection,
        "--split",
        args.split,
        "--retrieval-only",
        "--candidate-pool-size",
        str(args.pool),
        "--context-k",
        str(args.context_k),
        "--workers",
        str(args.workers),
        "--experiment-name",
        f"compare-rerank-{strategy}",
        "--output",
        str(output),
    ]
    argv.extend(STRATEGY_RUN_ARGS[strategy])
    if strategy == "hybrid_cross_encoder":
        argv.extend(["--rerank-model", args.rerank_model])
        if args.rerank_model_revision:
            argv.extend(
                ["--rerank-model-revision", args.rerank_model_revision]
            )
        argv.extend(["--rerank-device", args.rerank_device])
        if args.rerank_max_length is not None:
            argv.extend(["--rerank-max-length", str(args.rerank_max_length)])
        if args.rerank_batch_size is not None:
            argv.extend(["--rerank-batch-size", str(args.rerank_batch_size)])
        if args.rerank_fallback:
            argv.extend(["--rerank-fallback", args.rerank_fallback])
        if args.rerank_local_files_only:
            argv.append("--rerank-local-files-only")
    return argv


def _worker_main(args: argparse.Namespace) -> int:
    """Entry point of the dedicated per-strategy measurement subprocess."""
    from evals import run_eval  # noqa: PLC0415

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    run_argv = _run_eval_argv(args, args.strategy, output=output)

    def run() -> int:
        return int(run_eval.main(run_argv))

    started = perf_counter()
    returncode, memory = measure_peak_memory(run)
    wall_seconds = perf_counter() - started
    meta = {
        "strategy": args.strategy,
        "worker": "dedicated subprocess per strategy (evals/scripts/compare_rerank.py --worker)",
        "command": [sys.executable, str(Path(__file__).resolve()), *run_argv],
        "output_jsonl": str(output.resolve()),
        "returncode": returncode,
        "peak_bytes": memory.peak_bytes,
        "peak_megabytes": memory.peak_megabytes,
        "method": memory.method,
        "scope": memory.scope,
        "scope_note": (
            "process lifetime peak working set of the dedicated worker "
            "subprocess; includes interpreter, model loading and retrieval"
            if memory.method == "psapi"
            else "tracemalloc peak during the run_eval call"
        ),
        "worker_wall_seconds": wall_seconds,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    meta_path = Path(args.meta)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0


def _worker_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "HF_HOME": str(args.hf_home),
            "HF_HUB_OFFLINE": "1",
            "EVIDENCELAB_EMBEDDING_LOCAL_FILES_ONLY": "true",
            "EVIDENCELAB_TOP_K": str(args.top_k),
            "EVIDENCELAB_CONTEXT_K": str(args.context_k),
            "EVIDENCELAB_CANDIDATE_POOL_SIZE": str(args.pool),
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TRANSFORMERS_VERBOSITY": "error",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    return env


def _shared_worker_args(args: argparse.Namespace) -> list[str]:
    shared = [
        "--data-dir",
        str(args.data_dir),
        "--collection",
        args.collection,
        "--split",
        args.split,
        "--pool",
        str(args.pool),
        "--top-k",
        str(args.top_k),
        "--context-k",
        str(args.context_k),
        "--workers",
        str(args.workers),
        "--rerank-model",
        args.rerank_model,
        "--rerank-device",
        args.rerank_device,
        "--rerank-fallback",
        args.rerank_fallback,
        "--hf-home",
        str(args.hf_home),
    ]
    if args.rerank_model_revision:
        shared.extend(["--rerank-model-revision", args.rerank_model_revision])
    if args.rerank_max_length is not None:
        shared.extend(["--rerank-max-length", str(args.rerank_max_length)])
    if args.rerank_batch_size is not None:
        shared.extend(["--rerank-batch-size", str(args.rerank_batch_size)])
    shared.append(
        "--rerank-local-files-only"
        if args.rerank_local_files_only
        else "--no-rerank-local-files-only"
    )
    return shared


def run_measurement_workers(
    args: argparse.Namespace,
    *,
    output_prefix: str,
    strategies: tuple[str, ...] = STRATEGY_ORDER,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Run one worker subprocess per strategy and collect memory metadata."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    env = _worker_env(args)
    measurements: dict[str, dict[str, Any]] = {}
    outputs: dict[str, str] = {}
    for strategy in strategies:
        output = output_dir / f"{output_prefix}-{strategy}.jsonl"
        meta_path = output_dir / f"{output_prefix}-{strategy}.meta.json"
        if output.exists():
            output.unlink()
        if meta_path.exists():
            meta_path.unlink()
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--strategy",
            strategy,
            "--output",
            str(output),
            "--meta",
            str(meta_path),
            *_shared_worker_args(args),
        ]
        print(
            f"[compare-rerank] measuring {strategy}: {output.name} "
            f"(dedicated subprocess, measure_peak_memory)",
            flush=True,
        )
        started = perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=args.worker_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"strategy {strategy} worker timed out after "
                f"{args.worker_timeout}s"
            ) from exc
        wall_seconds = perf_counter() - started
        if completed.returncode != 0 or not meta_path.exists():
            raise RuntimeError(
                f"strategy {strategy} worker failed "
                f"(exit {completed.returncode}).\n"
                f"stdout tail:\n{_tail(completed.stdout)}\n"
                f"stderr tail:\n{_tail(completed.stderr)}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["wall_seconds"] = wall_seconds
        meta["stdout_tail"] = _tail(completed.stdout, 500)
        measurements[strategy] = meta
        outputs[strategy] = str(output)
        print(
            f"[compare-rerank] {strategy}: peak={meta['peak_megabytes']:.1f} MB "
            f"({meta['method']}), wall={wall_seconds:.1f}s",
            flush=True,
        )
    return measurements, outputs


# ---------------------------------------------------------------------------
# Summary / report
# ---------------------------------------------------------------------------


def _memory_from_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    measurements = payload.get("measurements")
    return measurements if isinstance(measurements, dict) else {}


def _memory_from_metas(directory: Path) -> dict[str, Any]:
    """Fallback: collect per-strategy worker metadata files."""
    measurements: dict[str, Any] = {}
    for pattern in (
        "compare-rerank-memory-*.meta.json",
        "compare-rerank-run-*.meta.json",
    ):
        for path in sorted(directory.glob(pattern)):
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            strategy = meta.get("strategy")
            if strategy and strategy not in measurements:
                measurements[strategy] = meta
    return measurements


def _config_warnings(
    strategies: dict[str, dict[str, Any]],
    *,
    pool: int,
    top_k: int,
    context_k: int,
    split: str,
) -> list[str]:
    warnings: list[str] = []
    for strategy, block in strategies.items():
        config = block.get("run_config", {})
        if config.get("candidate_pool_size") != pool:
            warnings.append(
                f"{strategy}: candidate_pool_size="
                f"{config.get('candidate_pool_size')} (expected {pool})"
            )
        if config.get("top_k") != top_k:
            warnings.append(
                f"{strategy}: top_k={config.get('top_k')} "
                f"(expected {top_k})"
            )
        if config.get("context_k") != context_k:
            warnings.append(
                f"{strategy}: context_k={config.get('context_k')} "
                f"(expected {context_k})"
            )
        if config.get("dataset_split") != split:
            warnings.append(
                f"{strategy}: dataset_split={config.get('dataset_split')} "
                f"(expected {split})"
            )
        if config.get("evaluation_mode") != "retrieval":
            warnings.append(
                f"{strategy}: evaluation_mode="
                f"{config.get('evaluation_mode')} (expected retrieval)"
            )
    return warnings


def build_summary(
    *,
    strategies: dict[str, dict[str, Any]],
    memory: dict[str, dict[str, Any]],
    diagnostics: dict[str, str],
    args: argparse.Namespace,
    questions: list[dict[str, Any]],
) -> dict[str, Any]:
    for strategy, block in strategies.items():
        measured = memory.get(strategy)
        if measured:
            block["peak_memory"] = {
                "peak_bytes": measured.get("peak_bytes"),
                "peak_megabytes": measured.get("peak_megabytes"),
                "method": measured.get("method"),
                "scope": measured.get("scope"),
                "scope_note": measured.get("scope_note"),
                "worker": measured.get("worker"),
                "worker_wall_seconds": measured.get("wall_seconds"),
                "measured_at": measured.get("generated_at"),
                "method_note": (
                    "measured in a dedicated subprocess with "
                    "measure_peak_memory; never inferred from JSONL"
                ),
            }
        else:
            block["peak_memory"] = None
            block["peak_memory_note"] = (
                "未测：运行 --measure-memory（或 --run）在独立子进程中测量"
                "峰值内存"
            )

    ordered = [name for name in STRATEGY_ORDER if name in strategies]
    comparison: dict[str, Any] = {
        "strategies_in_order": ordered,
        "by_candidate_ndcg_at_k": [
            {
                "strategy": name,
                "ndcg_at_k": strategies[name]["metrics"]["candidate_hits"][
                    "ndcg_at_k"
                ],
                "recall_at_k": strategies[name]["metrics"]["candidate_hits"][
                    "recall_at_k"
                ],
                "mrr_at_k": strategies[name]["metrics"]["candidate_hits"][
                    "mrr_at_k"
                ],
            }
            for name in sorted(
                ordered,
                key=lambda item: (
                    -strategies[item]["metrics"]["candidate_hits"][
                        "ndcg_at_k"
                    ],
                    -strategies[item]["metrics"]["candidate_hits"][
                        "recall_at_k"
                    ],
                    item,
                ),
            )
        ],
        "by_candidate_recall_at_k": [
            {
                "strategy": name,
                "recall_at_k": strategies[name]["metrics"][
                    "candidate_hits"
                ]["recall_at_k"],
            }
            for name in sorted(
                ordered,
                key=lambda item: (
                    -strategies[item]["metrics"]["candidate_hits"][
                        "recall_at_k"
                    ],
                    -strategies[item]["metrics"]["candidate_hits"][
                        "ndcg_at_k"
                    ],
                    item,
                ),
            )
        ],
    }
    baseline_name = (
        "hybrid_linear" if "hybrid_linear" in strategies else (ordered[0] if ordered else None)
    )
    if baseline_name is not None:
        baseline = strategies[baseline_name]["metrics"]["candidate_hits"]
        comparison["deltas_vs_hybrid_linear"] = {
            name: {
                "recall_at_k": strategies[name]["metrics"]["candidate_hits"][
                    "recall_at_k"
                ]
                - baseline["recall_at_k"],
                "mrr_at_k": strategies[name]["metrics"]["candidate_hits"][
                    "mrr_at_k"
                ]
                - baseline["mrr_at_k"],
                "ndcg_at_k": strategies[name]["metrics"]["candidate_hits"][
                    "ndcg_at_k"
                ]
                - baseline["ndcg_at_k"],
            }
            for name in ordered
        }
        comparison["delta_baseline"] = baseline_name

    effective_questions = sum(
        1 for question in questions if question.get("expected_sources")
    )
    expected_total = sum(
        len(question.get("expected_sources") or [])
        for question in questions
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "questions_path": str(QUESTIONS_PATH),
            "splits_path": str(SPLITS_PATH),
            "split": args.split,
            "question_count": len(questions),
            "evaluated_question_count": effective_questions,
            "expected_evidence_count": expected_total,
            "note": (
                "questions without expected_sources (conflict/unanswerable) "
                "are skipped by the IR metrics"
            ),
        },
        "fixed_config": {
            "candidate_pool_size": args.pool,
            "top_k": args.top_k,
            "context_k": args.context_k,
            "k": K,
            "collection": args.collection,
            "evaluation_mode": "retrieval-only (no answer-model calls)",
            "corpus": "v1 six-document corpus",
        },
        "relevance_label_definition": RELEVANCE_LABEL_DEFINITION,
        "methodology": {
            "candidate_hits": (
                "top-k returned ranking (run_eval candidate_hits), the primary "
                "Recall@5 / MRR@5 / nDCG@5 source"
            ),
            "selected_hits": (
                "answer context after _select_context (dedup); reported as a "
                "supplement"
            ),
            "stages": (
                "ranking_stages after_merge -> after_rerank -> "
                "after_source_penalty -> after_context_selection, each scored "
                "on its top-k chunk ids"
            ),
            "stage_changes": (
                "top-5 chunk-id sequence changes between consecutive stages; "
                "denominator is all dev questions"
            ),
            "latency": (
                "result.latency_ms (retrieval trace); nearest-rank p95; the "
                "first query may include model loading for the cross-encoder"
            ),
            "peak_memory": (
                "dedicated subprocess per strategy; measure_peak_memory -> "
                "psapi PeakWorkingSetSize (process lifetime) on Windows, "
                "tracemalloc fallback; measured, never inferred from JSONL"
            ),
            "fallback": (
                "rows with rerank_fallback=true are reported and excluded "
                "from metrics_excluding_fallback; they are not counted as "
                "successful cross-encoder runs"
            ),
        },
        "strategies": {name: strategies[name] for name in ordered},
        "comparison": comparison,
        "config_warnings": _config_warnings(
            strategies,
            pool=args.pool,
            top_k=args.top_k,
            context_k=args.context_k,
            split=args.split,
        ),
        "input_diagnostics": diagnostics,
        "memory_measurement": memory or None,
        "notes": [
            "retrieval-only runs make no answer-model calls, so there are no "
            "LLM tokens/cost in this comparison; strict pass is not measured here",
            "single run per strategy; p95 latency is affected by CPU/load and "
            "for the cross-encoder by model cold start (see "
            "p95_excluding_first_query)",
            "cross-encoder memory includes torch/model loading in the dedicated "
            "worker subprocess; peak memory scope is process lifetime",
            "relevance labels use the existing expected_sources source+heading "
            "definition; nDCG uses binary first-coverage relevance",
        ],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    strategies = summary["strategies"]
    names = summary["comparison"]["strategies_in_order"]
    dataset = summary["dataset"]
    config = summary["fixed_config"]
    lines: list[str] = [
        "# 任务 01：重排策略对比（dev 检索实验）",
        "",
        f"- 生成时间（UTC）：`{summary['generated_at']}`",
        (
            f"- 数据集：`{dataset['questions_path']}`，split=`{dataset['split']}`，"
            f"{dataset['question_count']} 题（其中 {dataset['evaluated_question_count']} 道有 "
            f"expected_sources，共 {dataset['expected_evidence_count']} 条期望证据；"
            "conflict/unanswerable 无期望证据，不计入 IR 指标）"
        ),
        (
            f"- 固定配置：`candidate_pool_size={config['candidate_pool_size']}`，"
            f"`top_k={config['top_k']}`，`context_k={config['context_k']}`，"
            f"`k={config['k']}`，collection=`{config['collection']}`，"
            "evaluation_mode=`retrieval-only`（不调用回答模型）"
        ),
        f"- 相关性标签定义：{summary['relevance_label_definition']}",
        (
            "- 延迟口径：`result.latency_ms`（检索 trace 耗时，retrieval-only）；"
            "p95 采用 nearest-rank（与 `build_v1_report.percentile` 一致）；"
            "Cross-Encoder 首题含模型加载，另列“p95（不含首题）”"
        ),
        (
            "- 峰值内存口径：每个策略在独立子进程运行 `run_eval`，用 "
            "`measure_peak_memory` 取 Windows psapi `PeakWorkingSetSize`"
            "（进程生命周期峰值；psapi 失败回退 tracemalloc）；不从 JSONL 推断，未测写“未测”"
        ),
        "",
        "## 主表：candidate_hits（返回的 top-5 排序）",
        "",
        "| 策略 | 说明 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) | p95 不含首题 (ms) | 峰值内存 (MB) | fallback | CE 生效题数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        block = strategies[name]
        metrics = block["metrics"]["candidate_hits"]
        latency = block["latency_ms"]
        memory = block.get("peak_memory")
        memory_text = (
            f"{memory['peak_megabytes']:.1f}（{memory['method']}）"
            if memory and memory.get("peak_megabytes") is not None
            else "未测"
        )
        effective = block["fallback"]["effective_modes"].get(
            "cross_encoder",
            0,
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{name}`",
                    STRATEGY_LABELS.get(name, name),
                    f"{metrics['recall_at_k']:.2%}",
                    f"{metrics['mrr_at_k']:.4f}",
                    f"{metrics['ndcg_at_k']:.4f}",
                    f"{latency.get('p50', 0.0):.1f}",
                    f"{latency.get('p95', 0.0):.1f}",
                    f"{latency.get('p95_excluding_first_query', 0.0):.1f}",
                    memory_text,
                    str(block["fallback"]["fallback_count"]),
                    str(effective),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "注：Recall@5 的分子/分母为覆盖期望证据条目数 / 期望证据条目总数"
            f"（{dataset['expected_evidence_count']} 条）；MRR@5 与 nDCG@5 为对 "
            f"{dataset['evaluated_question_count']} 道有期望证据题目的宏平均。",
            "",
            "## selected_hits（进入回答上下文的排序）",
            "",
            "| 策略 | Recall@5 | MRR@5 | nDCG@5 |",
            "|---|---:|---:|---:|",
        ]
    )
    for name in names:
        block = strategies[name]
        metrics = block["metrics"]["selected_hits"]
        lines.append(
            f"| `{name}` | {metrics['recall_at_k']:.2%} | "
            f"{metrics['mrr_at_k']:.4f} | {metrics['ndcg_at_k']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 阶段排名指标（各阶段 top-5）",
            "",
            "| 策略 | 阶段 | Recall@5 | MRR@5 | nDCG@5 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for name in names:
        block = strategies[name]
        for stage in STAGE_NAMES:
            metrics = block["stages"][stage]
            lines.append(
                f"| `{name}` | `{stage}` | "
                f"{metrics['recall_at_k']:.2%} | "
                f"{metrics['mrr_at_k']:.4f} | "
                f"{metrics['ndcg_at_k']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 阶段 top-5 排名变化（35 题）",
            "",
            "| 策略 | 变化 | after_merge→after_rerank | after_rerank→after_source_penalty | after_source_penalty→after_context_selection |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for name in names:
        block = strategies[name]
        changes = block["stage_top5_changes"]
        lines.append(
            f"| `{name}` | 序列变化题数 | "
            f"{changes['after_merge_to_after_rerank']['changed']} | "
            f"{changes['after_rerank_to_after_source_penalty']['changed']} | "
            f"{changes['after_source_penalty_to_after_context_selection']['changed']} |"
        )
    for name in names:
        block = strategies[name]
        changes = block["stage_top5_changes"]
        lines.append(
            f"| `{name}` | top-5 集合变化题数 | "
            f"{changes['after_merge_to_after_rerank']['top5_set_changed']} | "
            f"{changes['after_rerank_to_after_source_penalty']['top5_set_changed']} | "
            f"{changes['after_source_penalty_to_after_context_selection']['top5_set_changed']} |"
        )

    lines.extend(["", "## 相对 `hybrid_linear` 的差值（candidate_hits）", ""])
    deltas = summary["comparison"].get("deltas_vs_hybrid_linear")
    if deltas:
        lines.extend(
            [
                "| 策略 | ΔRecall@5 | ΔMRR@5 | ΔnDCG@5 |",
                "|---|---:|---:|---:|",
            ]
        )
        for name in names:
            delta = deltas[name]
            lines.append(
                f"| `{name}` | {delta['recall_at_k']:+.2%} | "
                f"{delta['mrr_at_k']:+.4f} | {delta['ndcg_at_k']:+.4f} |"
            )
    else:
        lines.append("- 未测（缺少 hybrid_linear）")

    lines.extend(["", "## fallback 与运行错误", ""])
    for name in names:
        block = strategies[name]
        fallback = block["fallback"]
        errors = block["errors"]
        lines.append(
            f"- `{name}`：requested={fallback['requested_modes']}，"
            f"effective={fallback['effective_modes']}，"
            f"fallback={fallback['fallback_count']} 题"
            + (
                f"（{', '.join(fallback['fallback_question_ids'])}）"
                if fallback["fallback_question_ids"]
                else ""
            )
            + f"；运行错误 {errors['question_count']} 题"
            + (
                f"（{', '.join(errors['question_ids'])}）"
                if errors["question_ids"]
                else ""
            )
        )
    lines.append(
        "- 回退样本不算作新模型成功运行；若某策略出现 fallback，"
        "`metrics_excluding_fallback` 给出排除后的指标（见 JSON）。"
    )

    lines.extend(["", "## 输入文件与诊断", ""])
    for name in names:
        block = strategies[name]
        lines.append(
            f"- `{name}`：`{block['source_jsonl']}`（{block['row_count']} 行）"
        )
    if summary.get("config_warnings"):
        lines.append("")
        lines.append("配置告警：")
        lines.extend(f"- {item}" for item in summary["config_warnings"])
    diagnostics = summary.get("input_diagnostics") or {}
    if diagnostics.get("ignored"):
        lines.append("")
        lines.append(f"忽略的文件：{diagnostics['ignored']}")
    if diagnostics.get("duplicates"):
        lines.append("")
        lines.append(f"重复策略文件：{diagnostics['duplicates']}")

    lines.extend(
        [
            "",
            "## 逐题明细与原始结果",
            "",
            "- 逐题 IR 指标、阶段指标、延迟与 fallback："
            "`compare-rerank-per-question.jsonl`",
            "- 完整机器可读汇总：`compare-rerank-summary.json`",
            "- 各策略原始 retrieval-only JSONL：见上节 `source_jsonl`；"
            "`--run` 时输出 `compare-rerank-run-<strategy>.jsonl`",
            "- 峰值内存原始测量：`compare-rerank-memory.json`",
            "",
            "## 说明与限制",
            "",
            "- 本对比是 retrieval-only：不调用回答模型，不产生 LLM tokens/成本，"
            "因此不报告 strict pass；端到端回答质量由任务 02/11 的 full 实验补充。",
            "- 每个策略目前为单轮运行；延迟受 CPU 负载影响，Cross-Encoder 首题包含"
            "模型加载，p95 可能含冷启动，已同时给出 p95（不含首题）。",
            "- 峰值内存由独立子进程测得，包含解释器、模型加载与检索；"
            "不同策略的进程峰值不可直接与 Python 对象大小比较。"
            "Cross-Encoder 的峰值内存在 lead full 跑批可能同时进行的时间窗内测得"
            "（worker wall time 受 CPU 争用影响；psapi 为子进程自身峰值，受并发影响较小）；"
            "延迟与指标始终取自 `task01-dev-*` 主跑批，不由 memory 子进程替代。",
            "- 相关性标签沿用既有 `expected_sources` 的 source+heading 定义"
            "（与 `build_v1_report.retrieval_evidence_is_covered` 等价）；"
            "nDCG 采用二元首次覆盖相关（同一期望条目的重复命中不重复计 gain），"
            "保证 nDCG∈[0,1] 且 IDCG 为 min(期望条目数,k) 个相关位置。",
            "- `selected_hits` 与 `after_context_selection` 受 context 去重影响；"
            "`candidate_hits` 与 `after_source_penalty` top-5 一致。",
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
            "Compare four rerank strategies on the dev split. Default mode "
            "reads existing retrieval-only JSONL and writes the summary; "
            "use --run or --measure-memory to measure peak memory in "
            "dedicated subprocesses."
        )
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--inputs",
        action="append",
        default=[],
        metavar="STRATEGY=PATH",
        help="Explicit strategy JSONL override; may be repeated.",
    )
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--measure-memory", action="store_true")
    parser.add_argument("--memory-json", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--collection", default="week5-v1")
    parser.add_argument("--pool", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-k", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-base")
    parser.add_argument("--rerank-model-revision", default=None)
    parser.add_argument("--rerank-max-length", type=int, default=None)
    parser.add_argument("--rerank-batch-size", type=int, default=None)
    parser.add_argument("--rerank-device", default="auto")
    parser.add_argument("--rerank-fallback", choices=("linear", "error"), default="linear")
    parser.add_argument(
        "--rerank-local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--hf-home", type=Path, default=DEFAULT_HF_HOME)
    parser.add_argument("--worker-timeout", type=float, default=1800.0)
    # Internal worker mode.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--strategy", choices=STRATEGY_ORDER, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--meta", type=Path, help=argparse.SUPPRESS)
    return parser


def _parse_inputs(values: list[str]) -> dict[str, Path]:
    explicit: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--inputs must be STRATEGY=PATH, got {value!r}")
        strategy, raw_path = value.split("=", 1)
        strategy = strategy.strip()
        explicit[strategy] = Path(raw_path.strip())
    return explicit


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker:
        if not (args.strategy and args.output and args.meta):
            parser.error("--worker requires --strategy, --output and --meta")
        return _worker_main(args)

    output_dir = args.output_dir or args.results_dir
    args.output_dir = output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    questions = _load_questions(args.split)
    expected_ids = {str(question["id"]) for question in questions}
    explicit = _parse_inputs(args.inputs)

    memory: dict[str, dict[str, Any]] = {}
    if args.run:
        measurements, outputs = run_measurement_workers(
            args,
            output_prefix="compare-rerank-run",
        )
        memory = measurements
        inputs: dict[str, dict[str, Any]] = {}
        for strategy in STRATEGY_ORDER:
            if strategy not in outputs:
                continue
            info, reason = _inspect_input(
                Path(outputs[strategy]),
                split=args.split,
                expected_ids=expected_ids,
                strategy_hint=strategy,
            )
            if info is None:
                raise SystemExit(
                    f"worker output for {strategy} is invalid: {reason}"
                )
            inputs[strategy] = info
        diagnostics = {}
    else:
        if args.measure_memory:
            measurements, outputs = run_measurement_workers(
                args,
                output_prefix="compare-rerank-memory",
            )
            memory = measurements
        else:
            measurements = {}
            outputs = {}
        inputs, diagnostics = discover_inputs(
            args.results_dir,
            split=args.split,
            expected_ids=expected_ids,
            explicit=explicit,
        )
        # When measuring memory, a worker run can also supply a missing
        # strategy's JSONL (metrics then come from that measured run).
        for strategy, output in outputs.items():
            if strategy in inputs:
                continue
            info, reason = _inspect_input(
                Path(output),
                split=args.split,
                expected_ids=expected_ids,
                strategy_hint=strategy,
            )
            if info is not None:
                inputs[strategy] = info
                diagnostics["memory_run_fallback"] = (
                    diagnostics.get("memory_run_fallback", "")
                    + f"{strategy}: metrics from {Path(output).name}; "
                )

    missing = [
        strategy
        for strategy in STRATEGY_ORDER
        if strategy not in inputs
    ]
    if missing and not args.allow_missing:
        raise SystemExit(
            "missing retrieval-only inputs for: "
            + ", ".join(missing)
            + f" (looked in {args.results_dir}); pass --inputs STRATEGY=PATH, "
            "run with --run, or use --allow-missing"
        )

    if memory:
        memory_payload = {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "generated_at": datetime.now(UTC).isoformat(),
            "method": (
                "dedicated subprocess per strategy; measure_peak_memory -> "
                "psapi PeakWorkingSetSize (Windows) / tracemalloc fallback"
            ),
            "measurements": memory,
            "notes": [
                "measured, not inferred from JSONL",
                "peak scope is process lifetime for psapi",
                "retrieval-only dev run; no answer-model calls",
            ],
        }
        memory_path = args.memory_json or (output_dir / "compare-rerank-memory.json")
        _write_json(memory_path, memory_payload)
    else:
        memory_path = args.memory_json or (output_dir / "compare-rerank-memory.json")
        if not args.measure_memory:
            memory = _memory_from_file(memory_path)
            if not memory:
                memory = _memory_from_metas(output_dir)

    strategies: dict[str, dict[str, Any]] = {}
    per_question_rows: list[dict[str, Any]] = []
    for strategy in STRATEGY_ORDER:
        info = inputs.get(strategy)
        if info is None:
            continue
        print(f"[compare-rerank] analysing {strategy}: {info['path']}", flush=True)
        block, rows = analyse_strategy(strategy, info, questions, k=K)
        strategies[strategy] = block
        per_question_rows.extend(rows)

    summary = build_summary(
        strategies=strategies,
        memory=memory,
        diagnostics=diagnostics,
        args=args,
        questions=questions,
    )

    summary_path = output_dir / "compare-rerank-summary.json"
    report_path = output_dir / "compare-rerank.md"
    per_question_path = output_dir / "compare-rerank-per-question.jsonl"
    _write_json(summary_path, summary)
    per_question_path.write_text(
        "\n".join(
            json.dumps(_jsonable(row), ensure_ascii=False)
            for row in per_question_rows
        )
        + ("\n" if per_question_rows else ""),
        encoding="utf-8",
    )
    report_path.write_text(render_markdown(summary), encoding="utf-8")

    print(f"summary: {summary_path}", flush=True)
    print(f"report:  {report_path}", flush=True)
    print(f"per-question: {per_question_path}", flush=True)
    for name in summary["comparison"]["strategies_in_order"]:
        block = strategies[name]
        metrics = block["metrics"]["candidate_hits"]
        memory = block.get("peak_memory")
        memory_text = (
            f"{memory['peak_megabytes']:.1f} MB"
            if memory
            else "未测"
        )
        print(
            f"{name}: Recall@5={metrics['recall_at_k']:.2%}, "
            f"MRR@5={metrics['mrr_at_k']:.4f}, "
            f"nDCG@5={metrics['ndcg_at_k']:.4f}, "
            f"p95={block['latency_ms']['p95']:.1f} ms, "
            f"mem={memory_text}, fallback={block['fallback']['fallback_count']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
