"""Offline Claim semantic support evaluation (task 03).

This runner is intentionally separate from the V1 online answer path. It:

1. validates the hand-reviewed review set (``evals/datasets/claim-support-review.jsonl``)
   against the current corpus/chunker output;
2. runs a local Chinese NLI evaluator and a restricted DeepSeek judge on every
   Claim and *all* of its bound evidence;
3. audits ``evals/results/baseline-v1.jsonl`` for body omissions and for
   structural-vs-semantic gaps;
4. writes per-sample raw results and a machine-readable summary under
   ``evals/results/`` (gitignored) and prints the reviewable tables.

Usage (from ``projects/evidence-lab``)::

    ..\\..\\venv\\Scripts\\python.exe evals\\claim_semantic_eval.py

The restricted judge is hard-capped by default at 60 calls and CNY 0.5.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.chunker import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_CHUNK_SIZE_CHARS,
    chunk_document,
)
from app.claim_semantics import (  # noqa: E402
    DEFAULT_COVERAGE_THRESHOLD,
    DEFAULT_CONTRADICTION_THRESHOLD,
    DEFAULT_ENTAILMENT_THRESHOLD,
    NLI_MAX_LENGTH,
    NLI_MODEL_ID,
    SEMANTIC_LABELS,
    BodyCoverageAudit,
    ErlangshenNLIEvaluator,
    EvidenceQuote,
    RestrictedLLMJudge,
    SemanticVerdict,
    audit_answer_body_coverage,
    resolve_hf_model_version,
)
from app.config import Settings, get_settings  # noqa: E402
from app.evidence import ClaimEvidenceChecker, ParsedClaim  # noqa: E402
from app.loader import load_document  # noqa: E402
from app.models import Chunk, RetrievalHit  # noqa: E402

from evals.corpus import CORPUS_PATHS  # noqa: E402


REVIEW_SET_PATH = PROJECT_ROOT / "evals" / "datasets" / "claim-support-review.jsonl"
BASELINE_RESULTS_PATH = (
    PROJECT_ROOT / "evals" / "results" / "baseline-v1.jsonl"
)
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
DIST_CORPUS_ROOT = PROJECT_ROOT / "data" / "corpus"
DIST_CORPUS_KEY = "distributed-systems"
WEEK5_CORPUS_KEY = "week5-v1"

REVIEW_MIN_ITEMS = 36
REVIEW_MAX_ITEMS = 45
REQUIRED_PHENOMENA = (
    "numeric_substitution",
    "negation",
    "missing_condition",
    "multi_evidence_joint",
    "mutual_conflict",
)
ALLOWED_PHENOMENA = frozenset(
    {
        *REQUIRED_PHENOMENA,
        "direct_support",
        "paraphrase",
        "irrelevant_evidence",
    }
)
REQUIRED_FIVE_NODE_QUOTE = "5 节点容忍 2 个故障"
REQUIRED_FIVE_NODE_CLAIM_MARKERS = ("5 节点", "3 个故障")
BASELINE_CONFLICT_ROW_IDS = ("E39", "E42", "E44", "E45")


# ---------------------------------------------------------------------------
# Corpus index and review-set validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusIndex:
    """Current loader+chunker view of the two review-set corpora."""

    chunks: dict[tuple[str, str], Chunk]
    chunk_sources: dict[tuple[str, str], str]
    texts: dict[tuple[str, str], str]
    lookup: dict[str, Chunk]
    ordered: tuple[tuple[str, Chunk], ...]

    def chunk(self, corpus: str, chunk_id: str) -> Chunk:
        return self.chunks[(corpus, chunk_id)]

    def source_text(self, corpus: str, source: str) -> str:
        return self.texts[(corpus, source)]

    def find_chunk(self, corpus: str, source: str, marker: str) -> Chunk:
        matches = [
            chunk
            for key, chunk in self.chunks.items()
            if key[0] == corpus
            and self.chunk_sources[key] == source
            and marker in chunk.text
        ]
        if len(matches) != 1:
            raise LookupError(
                f"expected exactly one chunk in {corpus}:{source} containing "
                f"{marker!r}, found {len(matches)}"
            )
        return matches[0]


class ReviewSetValidationError(ValueError):
    """Raised when the review set violates the task-03 requirements."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        super().__init__(
            "review set validation failed:\n- "
            + "\n- ".join(self.problems)
        )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _index_corpus_documents(
    *,
    corpus: str,
    root: Path,
    paths: Iterable[Path],
    chunks: dict[tuple[str, str], Chunk],
    chunk_sources: dict[tuple[str, str], str],
    texts: dict[tuple[str, str], str],
    ordered: list[tuple[str, Chunk]],
) -> None:
    for path in paths:
        loaded = load_document(path, source_root=root)
        source = loaded.document.source
        chunked = chunk_document(
            loaded.document,
            loaded.text,
            chunk_size_chars=DEFAULT_CHUNK_SIZE_CHARS,
            chunk_overlap_chars=DEFAULT_CHUNK_OVERLAP_CHARS,
        )
        texts[(corpus, source)] = loaded.text
        for chunk in chunked.chunks:
            key = (corpus, chunk.chunk_id)
            if key in chunks:
                raise ValueError(f"duplicate chunk key: {key}")
            chunks[key] = chunk
            chunk_sources[key] = source
            ordered.append((corpus, chunk))


def build_corpus_index() -> CorpusIndex:
    chunks: dict[tuple[str, str], Chunk] = {}
    chunk_sources: dict[tuple[str, str], str] = {}
    texts: dict[tuple[str, str], str] = {}
    ordered: list[tuple[str, Chunk]] = []
    _index_corpus_documents(
        corpus=DIST_CORPUS_KEY,
        root=DIST_CORPUS_ROOT,
        paths=sorted((DIST_CORPUS_ROOT / "distributed-systems").glob("*.md")),
        chunks=chunks,
        chunk_sources=chunk_sources,
        texts=texts,
        ordered=ordered,
    )
    _index_corpus_documents(
        corpus=WEEK5_CORPUS_KEY,
        root=PROJECT_ROOT,
        paths=CORPUS_PATHS,
        chunks=chunks,
        chunk_sources=chunk_sources,
        texts=texts,
        ordered=ordered,
    )
    lookup: dict[str, Chunk] = {}
    for (_, chunk_id), chunk in chunks.items():
        if chunk_id in lookup:
            raise ValueError(f"chunk IDs collide across corpora: {chunk_id}")
        lookup[chunk_id] = chunk
    return CorpusIndex(
        chunks=chunks,
        chunk_sources=chunk_sources,
        texts=texts,
        lookup=lookup,
        ordered=tuple(ordered),
    )


def build_v1_structural_check(
    record: dict[str, Any],
    corpus_index: CorpusIndex,
) -> dict[str, Any]:
    """Run the unchanged V1 ClaimEvidenceChecker on one review record.

    The demo answer is the Claim text plus its citation marker(s), so a
    structurally valid record passes V1 even when the Claim is semantically
    contradicted by the bound evidence.
    """
    evidence = record["evidence"]
    selected: list[RetrievalHit] = []
    for index, item in enumerate(evidence, start=1):
        chunk = corpus_index.chunk(item["corpus"], item["chunk_id"])
        selected.append(
            RetrievalHit(
                chunk=chunk,
                score=1.0,
                rank=index,
                retriever="offline-review",
            )
        )
    citation_ids = tuple(item["citation_id"] for item in evidence)
    if record.get("v1_demo_answer"):
        answer = str(record["v1_demo_answer"])
    else:
        answer = record["claim"] + " " + "".join(
            f"[{citation_id}]" for citation_id in citation_ids
        )
    checker = ClaimEvidenceChecker(chunk_lookup=corpus_index.lookup.get)
    checked = checker.check(
        answer=answer,
        parsed_claims=[
            ParsedClaim(
                text=record["claim"],
                citation_ids=citation_ids,
            )
        ],
        selected_hits=selected,
        is_refusal=False,
    )
    return {
        "valid": checked.is_valid,
        "errors": list(checked.errors),
        "answer": answer,
        "claim_text": record["claim"],
        "claim_citation_ids": list(citation_ids),
        "selected_chunk_ids": [hit.chunk.chunk_id for hit in selected],
        "v1_support_statuses": [
            claim.support_status for claim in checked.claims
        ],
        "evidence_quote_contains_expected": (
            REQUIRED_FIVE_NODE_QUOTE in evidence[0]["quote"]
        ),
    }


def validate_review_set(
    records: Sequence[dict[str, Any]],
    corpus_index: CorpusIndex,
) -> dict[str, Any]:
    """Validate structure, balance, quotes, coverage, and the 5-node sample."""
    problems: list[str] = []
    if not REVIEW_MIN_ITEMS <= len(records) <= REVIEW_MAX_ITEMS:
        problems.append(
            f"review set must contain {REVIEW_MIN_ITEMS}-{REVIEW_MAX_ITEMS} "
            f"items, found {len(records)}"
        )

    ids: list[str] = []
    labels: Counter[str] = Counter()
    phenomena: Counter[str] = Counter()
    evidence_counts: Counter[int] = Counter()
    five_node_records: list[dict[str, Any]] = []

    for index, record in enumerate(records, start=1):
        record_id = str(record.get("id") or f"record_{index}")
        ids.append(record_id)
        label = record.get("label")
        if label not in SEMANTIC_LABELS:
            problems.append(f"{record_id}: invalid label {label!r}")
        else:
            labels[label] += 1
        phenomenon = record.get("phenomenon")
        if phenomenon not in ALLOWED_PHENOMENA:
            problems.append(
                f"{record_id}: invalid phenomenon {phenomenon!r}"
            )
        else:
            phenomena[phenomenon] += 1
        if record.get("label_source") != "manual_review":
            problems.append(
                f"{record_id}: label_source must be 'manual_review'"
            )
        if not str(record.get("rationale", "")).strip():
            problems.append(f"{record_id}: rationale is empty")
        claim = record.get("claim")
        if not isinstance(claim, str) or not claim.strip():
            problems.append(f"{record_id}: claim is empty")
            claim = ""
        evidence = record.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            problems.append(f"{record_id}: evidence must be a non-empty list")
            continue
        evidence_counts[len(evidence)] += 1
        for evidence_index, item in enumerate(evidence, start=1):
            expected_citation_id = f"C{evidence_index}"
            if not isinstance(item, dict):
                problems.append(
                    f"{record_id}: evidence {evidence_index} is not an object"
                )
                continue
            citation_id = item.get("citation_id")
            if citation_id != expected_citation_id:
                problems.append(
                    f"{record_id}: evidence {evidence_index} citation_id "
                    f"must be {expected_citation_id!r}, got {citation_id!r}"
                )
            corpus = item.get("corpus")
            source = item.get("source")
            chunk_id = item.get("chunk_id")
            quote = item.get("quote")
            if corpus not in (DIST_CORPUS_KEY, WEEK5_CORPUS_KEY):
                problems.append(
                    f"{record_id}: unknown corpus {corpus!r} in evidence "
                    f"{evidence_index}"
                )
                continue
            if not all(
                isinstance(value, str) and value
                for value in (source, chunk_id, quote)
            ):
                problems.append(
                    f"{record_id}: evidence {evidence_index} needs "
                    "source, chunk_id, and quote"
                )
                continue
            key = (corpus, chunk_id)
            chunk = corpus_index.chunks.get(key)
            if chunk is None:
                problems.append(
                    f"{record_id}: evidence {evidence_index} chunk "
                    f"{corpus}:{chunk_id} is not produced by the current "
                    "loader+chunker"
                )
                continue
            if chunk.text != quote:
                problems.append(
                    f"{record_id}: evidence {evidence_index} quote does not "
                    f"equal the current chunk text for {chunk_id}"
                )
            actual_source = corpus_index.chunk_sources.get(key)
            if actual_source != source:
                problems.append(
                    f"{record_id}: evidence {evidence_index} source "
                    f"{source!r} != chunk source {actual_source!r}"
                )
            try:
                source_text = corpus_index.source_text(corpus, source)
            except KeyError:
                problems.append(
                    f"{record_id}: evidence {evidence_index} source file "
                    f"{corpus}:{source} not indexed"
                )
            else:
                if quote not in source_text:
                    problems.append(
                        f"{record_id}: evidence {evidence_index} quote is not "
                        f"a verbatim substring of {corpus}:{source}"
                    )
        if (
            all(marker in claim for marker in REQUIRED_FIVE_NODE_CLAIM_MARKERS)
            and any(
                isinstance(item, dict)
                and REQUIRED_FIVE_NODE_QUOTE in str(item.get("quote", ""))
                for item in evidence
            )
        ):
            five_node_records.append(record)

    if len(set(ids)) != len(ids):
        problems.append("review set IDs must be unique")
    if len(labels) == 3 and len(set(labels.values())) != 1:
        problems.append(
            "review set must be balanced across the three labels, got "
            + ", ".join(f"{key}={labels[key]}" for key in SEMANTIC_LABELS)
        )
    missing_phenomena = [
        phenomenon
        for phenomenon in REQUIRED_PHENOMENA
        if phenomena[phenomenon] == 0
    ]
    if missing_phenomena:
        problems.append(
            "missing required phenomena: " + ", ".join(missing_phenomena)
        )
    if not any(count >= 2 for count in evidence_counts):
        problems.append("review set must contain multi-evidence Claims")

    if not five_node_records:
        problems.append(
            "missing the required '5 节点容忍 2 个故障 / 3 个故障' sample"
        )
        five_node_id = None
        five_node_check = None
    else:
        five_node = five_node_records[0]
        five_node_id = str(five_node["id"])
        if five_node.get("label") != "contradicted":
            problems.append(
                f"{five_node_id}: five-node sample must be labeled "
                "contradicted"
            )
        five_node_check = build_v1_structural_check(
            five_node,
            corpus_index,
        )
        if not five_node_check["valid"]:
            problems.append(
                f"{five_node_id}: five-node sample must pass the V1 "
                "structural check, errors="
                + "; ".join(five_node_check["errors"])
            )

    if problems:
        raise ReviewSetValidationError(problems)

    return {
        "count": len(records),
        "label_counts": {
            label: labels[label] for label in SEMANTIC_LABELS
        },
        "phenomenon_counts": dict(sorted(phenomena.items())),
        "evidence_counts": {
            str(key): value for key, value in sorted(evidence_counts.items())
        },
        "multi_evidence_claims": sum(
            count for size, count in evidence_counts.items() if size > 1
        ),
        "required_five_node_id": five_node_id,
        "five_node_v1_structural_check": five_node_check,
    }


# ---------------------------------------------------------------------------
# Budgeted judge calls
# ---------------------------------------------------------------------------


@dataclass
class JudgeBudget:
    """Hard cap on restricted judge calls and estimated CNY cost."""

    max_calls: int = 60
    max_cost_cny: float = 0.5
    calls: int = 0
    estimated_cost_cny: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    skipped: int = 0

    def can_call(self) -> bool:
        return (
            self.calls < self.max_calls
            and self.estimated_cost_cny < self.max_cost_cny
        )

    def record(self, verdict: SemanticVerdict) -> None:
        self.calls += 1
        if verdict.estimated_cost is not None:
            self.estimated_cost_cny += float(verdict.estimated_cost)
        if verdict.token_usage is not None:
            self.prompt_tokens += int(verdict.token_usage.prompt_tokens)
            self.completion_tokens += int(
                verdict.token_usage.completion_tokens
            )
            self.total_tokens += int(verdict.token_usage.total_tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_calls": self.max_calls,
            "max_cost_cny": self.max_cost_cny,
            "calls_made": self.calls,
            "skipped_due_to_budget": self.skipped,
            "estimated_cost_cny": round(self.estimated_cost_cny, 8),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def evaluate_with_budget(
    judge: RestrictedLLMJudge,
    *,
    claim: str,
    evidence: Sequence[EvidenceQuote],
    budget: JudgeBudget,
) -> SemanticVerdict:
    if not budget.can_call():
        budget.skipped += 1
        return SemanticVerdict(
            label=None,
            failed=True,
            failure_reason="judge_budget_exhausted",
            confidence=None,
            evidence_count=len(evidence),
            details={"budget": budget.to_dict()},
            evaluator=judge.name,
            model_version=judge.model_version,
        )
    verdict = judge.evaluate(claim=claim, evidence=evidence)
    budget.record(verdict)
    return verdict


def _prediction(verdict: SemanticVerdict | None) -> str | None:
    if verdict is None or verdict.failed or verdict.label is None:
        return None
    return verdict.label


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _prf(
    *,
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def compute_metrics(
    gold_labels: Sequence[str],
    predictions: Sequence[str | None],
) -> dict[str, Any]:
    """3x3 confusion matrix, per-class one-vs-rest, macro F1, undecided.

    ``predictions`` uses ``None`` for a failed/undecided judgement. Failures are
    counted separately and excluded from the primary confusion matrix and
    macro F1; a sensitivity macro F1 that treats every failure as wrong is
    also reported.
    """
    if len(gold_labels) != len(predictions):
        raise ValueError("gold and prediction lengths differ")
    labels = list(SEMANTIC_LABELS)
    matrix = {gold: {pred: 0 for pred in labels} for gold in labels}
    undecided = {gold: 0 for gold in labels}
    for gold, prediction in zip(gold_labels, predictions, strict=True):
        if gold not in labels:
            raise ValueError(f"unknown gold label: {gold!r}")
        if prediction is None:
            undecided[gold] += 1
        elif prediction not in labels:
            raise ValueError(f"unknown prediction: {prediction!r}")
        else:
            matrix[gold][prediction] += 1
    total = len(gold_labels)
    failed = sum(undecided.values())
    decided = total - failed

    per_class_decided: dict[str, dict[str, Any]] = {}
    per_class_failures_wrong: dict[str, dict[str, Any]] = {}
    for label in labels:
        tp = matrix[label][label]
        fn_decided = sum(
            matrix[label][other] for other in labels if other != label
        )
        fp = sum(
            matrix[other][label] for other in labels if other != label
        )
        tn_decided = decided - tp - fn_decided - fp
        decided_metrics = _prf(
            tp=tp,
            fp=fp,
            fn=fn_decided,
            tn=tn_decided,
        )
        decided_metrics["support"] = sum(matrix[label].values()) + undecided[
            label
        ]
        per_class_decided[label] = decided_metrics

        fn_all = fn_decided + undecided[label]
        tn_all = total - tp - fn_all - fp
        all_metrics = _prf(
            tp=tp,
            fp=fp,
            fn=fn_all,
            tn=tn_all,
        )
        all_metrics["support"] = total
        per_class_failures_wrong[label] = all_metrics

    macro_f1_decided = round(
        statistics.fmean(
            per_class_decided[label]["f1"] for label in labels
        ),
        6,
    )
    macro_f1_failures_wrong = round(
        statistics.fmean(
            per_class_failures_wrong[label]["f1"] for label in labels
        ),
        6,
    )
    macro_precision_decided = round(
        statistics.fmean(
            per_class_decided[label]["precision"] for label in labels
        ),
        6,
    )
    macro_recall_decided = round(
        statistics.fmean(
            per_class_decided[label]["recall"] for label in labels
        ),
        6,
    )
    correct = sum(matrix[label][label] for label in labels)
    return {
        "total": total,
        "decided": decided,
        "undecided": failed,
        "undecided_ratio": round(failed / total, 6) if total else 0.0,
        "undecided_per_gold": dict(undecided),
        "confusion_matrix": {
            "labels": labels,
            "rows_gold": labels,
            "cols_predicted": labels,
            "matrix": {
                gold: {pred: matrix[gold][pred] for pred in labels}
                for gold in labels
            },
            "note": "decided samples only; failures are counted separately",
        },
        "per_class_one_vs_rest_decided": per_class_decided,
        "per_class_one_vs_rest_failures_as_wrong": (
            per_class_failures_wrong
        ),
        "macro_f1": macro_f1_decided,
        "macro_precision": macro_precision_decided,
        "macro_recall": macro_recall_decided,
        "macro_f1_decided_only": macro_f1_decided,
        "macro_f1_failures_as_wrong": macro_f1_failures_wrong,
        "accuracy_decided": (
            round(correct / decided, 6) if decided else 0.0
        ),
        "accuracy_failures_as_wrong": (
            round(correct / total, 6) if total else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Review-set evaluation
# ---------------------------------------------------------------------------


def _evidence_quotes(record: dict[str, Any]) -> list[EvidenceQuote]:
    return [
        EvidenceQuote(
            citation_id=item["citation_id"],
            quote=item["quote"],
            chunk_id=item.get("chunk_id", ""),
            source=item.get("source", ""),
            corpus=item.get("corpus", ""),
        )
        for item in record["evidence"]
    ]


def evaluate_review_set(
    records: Sequence[dict[str, Any]],
    *,
    nli: ErlangshenNLIEvaluator | None,
    judge: RestrictedLLMJudge | None,
    budget: JudgeBudget,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    gold_labels: list[str] = []
    nli_predictions: list[str | None] = []
    judge_predictions: list[str | None] = []
    for record in records:
        evidence = _evidence_quotes(record)
        nli_verdict = (
            nli.evaluate(claim=record["claim"], evidence=evidence)
            if nli is not None
            else None
        )
        judge_verdict = (
            evaluate_with_budget(
                judge,
                claim=record["claim"],
                evidence=evidence,
                budget=budget,
            )
            if judge is not None
            else None
        )
        nli_prediction = _prediction(nli_verdict)
        judge_prediction = _prediction(judge_verdict)
        gold = str(record["label"])
        gold_labels.append(gold)
        nli_predictions.append(nli_prediction)
        judge_predictions.append(judge_prediction)
        rows.append(
            {
                "id": record["id"],
                "phenomenon": record["phenomenon"],
                "claim": record["claim"],
                "gold_label": gold,
                "evidence": [
                    {
                        "citation_id": item["citation_id"],
                        "corpus": item["corpus"],
                        "source": item["source"],
                        "chunk_id": item["chunk_id"],
                    }
                    for item in record["evidence"]
                ],
                "nli": (
                    nli_verdict.to_dict()
                    if nli_verdict is not None
                    else None
                ),
                "judge": (
                    judge_verdict.to_dict()
                    if judge_verdict is not None
                    else None
                ),
                "nli_prediction": nli_prediction,
                "judge_prediction": judge_prediction,
                "nli_correct": (
                    None if nli_prediction is None else nli_prediction == gold
                ),
                "judge_correct": (
                    None
                    if judge_prediction is None
                    else judge_prediction == gold
                ),
                "nli_judge_agreement": (
                    None
                    if nli_prediction is None or judge_prediction is None
                    else nli_prediction == judge_prediction
                ),
            }
        )

    metrics: dict[str, Any] = {
        "nli": (
            compute_metrics(gold_labels, nli_predictions)
            if nli is not None
            else None
        ),
        "judge": (
            compute_metrics(gold_labels, judge_predictions)
            if judge is not None
            else None
        ),
        "gold_label_counts": {
            label: gold_labels.count(label) for label in SEMANTIC_LABELS
        },
        "failed_ids": {
            "nli": [
                row["id"]
                for row in rows
                if row["nli"] is not None and row["nli"]["failed"]
            ],
            "judge": [
                row["id"]
                for row in rows
                if row["judge"] is not None and row["judge"]["failed"]
            ],
        },
        "disagreements": [
            {
                "id": row["id"],
                "phenomenon": row["phenomenon"],
                "claim": row["claim"],
                "gold_label": row["gold_label"],
                "nli_prediction": row["nli_prediction"],
                "judge_prediction": row["judge_prediction"],
            }
            for row in rows
            if (
                (
                    nli is not None
                    and row["nli_prediction"] != row["gold_label"]
                )
                or (
                    judge is not None
                    and row["judge_prediction"] != row["gold_label"]
                )
                or (
                    nli is not None
                    and judge is not None
                    and row["nli_prediction"] is not None
                    and row["judge_prediction"] is not None
                    and row["nli_prediction"] != row["judge_prediction"]
                )
            )
        ],
    }
    return rows, metrics


# ---------------------------------------------------------------------------
# Body omission audit and constructed examples
# ---------------------------------------------------------------------------


def build_constructed_omission_example(
    corpus_index: CorpusIndex,
) -> dict[str, Any]:
    """Construct an answer whose V1 check passes but omits one Claim body.

    The two Claims share citation ``C1`` so the answer marker set
    ``{C1}`` still equals the Claim citation set even though ``claim_2``'s
    content never appears in the answer body.
    """
    source = "distributed-systems/03-consensus-coordination.md"
    chunk = corpus_index.find_chunk(
        DIST_CORPUS_KEY,
        source,
        REQUIRED_FIVE_NODE_QUOTE,
    )
    answer = (
        "共识让一组节点对某个值或操作顺序达成一致，并在少数节点故障、"
        "网络延迟和消息丢失时仍然安全。[C1]"
    )
    claims = [
        {
            "claim_id": "claim_1",
            "text": (
                "共识让一组节点对某个值或操作顺序达成一致，并在少数节点"
                "故障、网络延迟和消息丢失时仍然安全。"
            ),
            "evidence": [{"citation_id": "C1", "chunk_id": chunk.chunk_id}],
        },
        {
            "claim_id": "claim_2",
            "text": "5 节点容忍 2 个故障。",
            "evidence": [{"citation_id": "C1", "chunk_id": chunk.chunk_id}],
        },
    ]
    selected = [
        RetrievalHit(
            chunk=chunk,
            score=1.0,
            rank=1,
            retriever="offline-constructed-omission",
        )
    ]
    checker = ClaimEvidenceChecker(chunk_lookup=corpus_index.lookup.get)
    checked = checker.check(
        answer=answer,
        parsed_claims=[
            ParsedClaim(text=item["text"], citation_ids=("C1",))
            for item in claims
        ],
        selected_hits=selected,
        is_refusal=False,
    )
    body_audit = audit_answer_body_coverage(
        answer,
        claims,
        threshold=DEFAULT_COVERAGE_THRESHOLD,
    )
    return {
        "description": (
            "结构通过但正文遗漏 Claim 的构造样例：claim_1 的正文与回答一致，"
            "claim_2 的内容只存在于绑定证据和 claims 列表中，没有出现在回答"
            "正文；两个 Claim 共用 [C1]，所以 V1 的标记集合仍相等。"
        ),
        "corpus": DIST_CORPUS_KEY,
        "source": source,
        "chunk_id": chunk.chunk_id,
        "evidence_quote": chunk.text,
        "answer": answer,
        "claims": claims,
        "v1_structural_check": {
            "valid": checked.is_valid,
            "errors": list(checked.errors),
            "support_statuses": [
                claim.support_status for claim in checked.claims
            ],
            "claim_citation_ids": list(checked.citation_ids),
        },
        "body_coverage_audit": body_audit.to_dict(),
        "explanation": (
            "V1 只校验每个 Claim 有真实 Chunk 证据，以及 answer 中的 [Cx] "
            "集合等于 Claim 的合法 citation_ids 集合；它不检查每个 Claim 的"
            "文本内容是否出现在 answer 正文。两个 Claim 共用 C1 时，"
            "claim_2 可以完全不出现在正文而 V1 仍然通过。"
        ),
    }


def audit_baseline_body(
    baseline_rows: Sequence[dict[str, Any]],
    *,
    threshold: float = DEFAULT_COVERAGE_THRESHOLD,
) -> dict[str, Any]:
    rows_with_claims = 0
    refusal_rows = 0
    claim_rows: list[dict[str, Any]] = []
    omitted_all: list[dict[str, Any]] = []
    marker_mismatch_rows: list[str] = []
    for row in baseline_rows:
        claims = row.get("claims") or []
        if not claims:
            refusal_rows += 1
            continue
        rows_with_claims += 1
        audit: BodyCoverageAudit = audit_answer_body_coverage(
            str(row.get("answer", "")),
            claims,
            threshold=threshold,
        )
        if not audit.marker_set_matches:
            marker_mismatch_rows.append(str(row["id"]))
        for coverage, claim in zip(audit.claims, claims, strict=True):
            entry = {
                "id": row["id"],
                "category": row.get("category"),
                "claim_id": coverage.claim_id,
                "claim": coverage.text,
                "in_body_exact": coverage.in_body_exact,
                "bigram_coverage": round(coverage.bigram_coverage, 6),
                "covered_at_threshold": coverage.covered,
                "covered_at_0_75": (
                    coverage.in_body_exact
                    or coverage.bigram_coverage >= 0.75
                ),
            }
            claim_rows.append(entry)
            if not coverage.covered:
                omitted_all.append(entry)

    coverages = [entry["bigram_coverage"] for entry in claim_rows]
    non_exact = [
        entry for entry in claim_rows if not entry["in_body_exact"]
    ]
    omitted_at_075 = [
        entry
        for entry in claim_rows
        if not entry["covered_at_0_75"]
    ]
    return {
        "threshold": threshold,
        "rows": len(baseline_rows),
        "rows_with_claims": rows_with_claims,
        "refusal_rows": refusal_rows,
        "claims": len(claim_rows),
        "in_body_exact": len(claim_rows) - len(non_exact),
        "non_exact_count": len(non_exact),
        "non_exact_claims": non_exact,
        "omitted_claims": omitted_all,
        "omitted_count": len(omitted_all),
        "omitted_at_0_75": omitted_at_075,
        "marker_mismatch_rows": marker_mismatch_rows,
        "min_bigram_coverage": (
            round(min(coverages), 6) if coverages else None
        ),
        "median_bigram_coverage": (
            round(statistics.median(coverages), 6) if coverages else None
        ),
        "claim_rows": claim_rows,
    }


# ---------------------------------------------------------------------------
# Baseline structural-vs-semantic audit
# ---------------------------------------------------------------------------


def evaluate_baseline_audit(
    baseline_rows: Sequence[dict[str, Any]],
    *,
    nli: ErlangshenNLIEvaluator | None,
    judge: RestrictedLLMJudge | None,
    budget: JudgeBudget,
    body_audit: dict[str, Any],
    conflict_row_ids: Sequence[str] = BASELINE_CONFLICT_ROW_IDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit every accepted baseline Claim: body coverage + NLI (all Claims).

    The restricted judge is only called for the four accepted conflict-question
    Claims (E39/E42/E44/E45) to stay well inside the 60-call budget. All other
    Claims are marked as not judged.
    """
    coverage_index = {
        (entry["id"], entry["claim_id"]): entry
        for entry in body_audit["claim_rows"]
    }
    rows_out: list[dict[str, Any]] = []
    nli_labels: Counter[str] = Counter()
    nli_failed = 0
    judge_results: list[dict[str, Any]] = []
    conflict_set = set(conflict_row_ids)
    for row in baseline_rows:
        claims = row.get("claims") or []
        for claim in claims:
            claim_id = str(claim.get("claim_id", ""))
            evidence = [
                EvidenceQuote(
                    citation_id=str(link.get("citation_id", "")),
                    quote=str(link.get("quote", "")),
                    chunk_id=str(link.get("chunk_id", "")),
                )
                for link in claim.get("evidence", [])
            ]
            nli_verdict = (
                nli.evaluate(claim=claim["text"], evidence=evidence)
                if nli is not None and evidence
                else None
            )
            if nli_verdict is not None:
                if nli_verdict.failed or nli_verdict.label is None:
                    nli_failed += 1
                else:
                    nli_labels[nli_verdict.label] += 1

            judge_verdict: SemanticVerdict | None = None
            judge_skipped_reason = "not_selected_for_judge"
            if row["id"] in conflict_set and judge is not None and evidence:
                judge_verdict = evaluate_with_budget(
                    judge,
                    claim=claim["text"],
                    evidence=evidence,
                    budget=budget,
                )
                judge_skipped_reason = None
            coverage = coverage_index.get((str(row["id"]), claim_id))
            entry = {
                "id": row["id"],
                "category": row.get("category"),
                "claim_id": claim_id,
                "claim": claim["text"],
                "v1_support_status": claim.get("support_status"),
                "evidence": [
                    {
                        "citation_id": item["citation_id"],
                        "chunk_id": item["chunk_id"],
                    }
                    for item in claim.get("evidence", [])
                ],
                "body_coverage": (
                    {
                        "in_body_exact": coverage["in_body_exact"],
                        "bigram_coverage": coverage["bigram_coverage"],
                        "covered": coverage["covered_at_threshold"],
                    }
                    if coverage is not None
                    else None
                ),
                "nli": (
                    nli_verdict.to_dict()
                    if nli_verdict is not None
                    else None
                ),
                "judge": (
                    judge_verdict.to_dict()
                    if judge_verdict is not None
                    else None
                ),
                "judge_skipped_reason": judge_skipped_reason,
            }
            rows_out.append(entry)
            if judge_verdict is not None:
                judge_results.append(
                    {
                        "id": row["id"],
                        "claim_id": claim_id,
                        "claim": claim["text"],
                        "label": judge_verdict.label,
                        "failed": judge_verdict.failed,
                        "failure_reason": judge_verdict.failure_reason,
                        "reason": judge_verdict.details.get("reason"),
                        "evidence_ids": judge_verdict.details.get(
                            "evidence_ids"
                        ),
                    }
                )

    accepted_rows = sorted({str(row["id"]) for row in baseline_rows if row.get("claims")})
    summary = {
        "note": (
            "baseline-v1.jsonl has no human semantic gold labels; NLI labels "
            "below are diagnostics for structural-vs-semantic comparison, not "
            "accuracy. Only the four accepted conflict-question Claims were "
            "sent to the restricted judge."
        ),
        "accepted_rows": accepted_rows,
        "accepted_rows_count": len(accepted_rows),
        "claims": len(rows_out),
        "v1_supported_claims": sum(
            1
            for row in rows_out
            if row["v1_support_status"] == "supported"
        ),
        "nli_label_counts": {
            label: nli_labels[label] for label in SEMANTIC_LABELS
        },
        "nli_decided": sum(nli_labels.values()),
        "nli_failed": nli_failed,
        "judge_selected_row_ids": list(conflict_row_ids),
        "judge_claims_judged": len(judge_results),
        "judge_results": judge_results,
    }
    return rows_out, summary


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------


def _format_confusion(metrics: dict[str, Any]) -> str:
    labels = metrics["confusion_matrix"]["labels"]
    matrix = metrics["confusion_matrix"]["matrix"]
    undecided = metrics["undecided_per_gold"]
    lines = [
        "| gold \\ pred | " + " | ".join(labels) + " | undecided |",
        "|---|" + "---|" * len(labels) + "---|",
    ]
    for gold in labels:
        row = [str(matrix[gold][pred]) for pred in labels]
        lines.append(
            f"| {gold} | " + " | ".join(row) + f" | {undecided[gold]} |"
        )
    return "\n".join(lines)


def _format_one_vs_rest(
    per_class: dict[str, dict[str, Any]],
) -> str:
    lines = [
        "| class | TP | FP | FN | TN | precision | recall | F1 | support |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label in SEMANTIC_LABELS:
        item = per_class[label]
        lines.append(
            f"| {label} | {item['tp']} | {item['fp']} | {item['fn']} | "
            f"{item['tn']} | {item['precision']:.4f} | "
            f"{item['recall']:.4f} | {item['f1']:.4f} | "
            f"{item['support']} |"
        )
    return "\n".join(lines)


def _print_metrics(title: str, metrics: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"total={metrics['total']} decided={metrics['decided']} "
        f"undecided={metrics['undecided']} "
        f"undecided_ratio={metrics['undecided_ratio']:.2%}"
    )
    print("Confusion matrix (rows=gold, cols=predicted, decided only):")
    print(_format_confusion(metrics))
    print("\nOne-vs-rest (decided):")
    print(
        _format_one_vs_rest(
            metrics["per_class_one_vs_rest_decided"]
        )
    )
    print(
        f"macro F1 (decided)={metrics['macro_f1_decided_only']:.4f} "
        f"macro precision={metrics['macro_precision']:.4f} "
        f"macro recall={metrics['macro_recall']:.4f} "
        f"accuracy(decided)={metrics['accuracy_decided']:.4f}"
    )
    print(
        "macro F1 (failures counted as wrong)="
        f"{metrics['macro_f1_failures_as_wrong']:.4f} "
        f"accuracy(failures as wrong)="
        f"{metrics['accuracy_failures_as_wrong']:.4f}"
    )
    print("One-vs-rest (failures counted as wrong):")
    print(
        _format_one_vs_rest(
            metrics["per_class_one_vs_rest_failures_as_wrong"]
        )
    )


def print_summary(
    *,
    validation: dict[str, Any],
    metrics: dict[str, Any],
    budget: JudgeBudget,
    baseline_summary: dict[str, Any] | None,
    body: dict[str, Any],
    constructed: dict[str, Any],
    nli: ErlangshenNLIEvaluator | None,
    judge: RestrictedLLMJudge | None,
    config: dict[str, Any],
) -> None:
    print("=== Review set validation ===")
    print(json.dumps(validation, ensure_ascii=False, indent=2))
    print("\n=== Model versions and parameters ===")
    print(json.dumps(config, ensure_ascii=False, indent=2))
    if metrics["nli"] is not None:
        _print_metrics("Chinese NLI (Erlangshen)", metrics["nli"])
    else:
        print("\n=== Chinese NLI: skipped ===")
    if metrics["judge"] is not None:
        _print_metrics("Restricted LLM judge (DeepSeek)", metrics["judge"])
    else:
        print("\n=== Restricted LLM judge: skipped ===")
    print("\n=== Judge budget ===")
    print(json.dumps(budget.to_dict(), ensure_ascii=False, indent=2))
    print("\n=== Disagreements / errors ===")
    if not metrics["disagreements"]:
        print("none")
    for item in metrics["disagreements"]:
        print(
            f"- {item['id']} [{item['phenomenon']}] gold={item['gold_label']} "
            f"nli={item['nli_prediction']} judge={item['judge_prediction']}: "
            f"{item['claim']}"
        )
    print("\n=== Body omission audit: baseline-v1 ===")
    print(
        f"rows={body['rows']} rows_with_claims={body['rows_with_claims']} "
        f"refusal_rows={body['refusal_rows']} claims={body['claims']} "
        f"in_body_exact={body['in_body_exact']} "
        f"non_exact={body['non_exact_count']} "
        f"omitted_at_{body['threshold']}={body['omitted_count']} "
        f"omitted_at_0.75={len(body['omitted_at_0_75'])} "
        f"min_coverage={body['min_bigram_coverage']} "
        f"median_coverage={body['median_bigram_coverage']}"
    )
    if body["omitted_claims"]:
        for item in body["omitted_claims"]:
            print(
                f"  omitted: {item['id']} {item['claim_id']} "
                f"coverage={item['bigram_coverage']}"
            )
    print("\n=== Constructed body-omission example ===")
    print(f"claim: {constructed['claims'][1]['text']}")
    print(
        "V1 structural check valid="
        f"{constructed['v1_structural_check']['valid']} errors="
        f"{constructed['v1_structural_check']['errors']}"
    )
    audit = constructed["body_coverage_audit"]
    for claim in audit["claims"]:
        print(
            f"  {claim['claim_id']}: exact={claim['in_body_exact']} "
            f"coverage={claim['bigram_coverage']} covered={claim['covered']}"
        )
    print(
        f"marker_set_matches={audit['marker_set_matches']} "
        f"omitted={audit['omitted_claim_ids']}"
    )
    if baseline_summary is not None:
        print("\n=== Baseline accepted Claims: structural vs semantic ===")
        print(json.dumps(baseline_summary, ensure_ascii=False, indent=2))
    else:
        print("\n=== Baseline semantic audit: skipped ===")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Offline Claim semantic support evaluation: Chinese NLI + "
            "restricted DeepSeek judge + body-omission audit."
        )
    )
    parser.add_argument(
        "--review-set",
        type=Path,
        default=REVIEW_SET_PATH,
    )
    parser.add_argument(
        "--baseline-results",
        type=Path,
        default=BASELINE_RESULTS_PATH,
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
    )
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=None,
        help="HF cache root (default: env HF_HOME or <repo>/.cache/huggingface).",
    )
    parser.add_argument("--max-judge-calls", type=int, default=60)
    parser.add_argument("--max-cost-cny", type=float, default=0.5)
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=DEFAULT_COVERAGE_THRESHOLD,
    )
    parser.add_argument("--skip-nli", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--skip-baseline-audit", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    corpus_index = build_corpus_index()
    records = load_jsonl(args.review_set)
    validation = validate_review_set(records, corpus_index)
    review_sha256 = hashlib.sha256(
        args.review_set.read_bytes()
    ).hexdigest()

    settings: Settings | None = None
    nli: ErlangshenNLIEvaluator | None = None
    judge: RestrictedLLMJudge | None = None
    if not args.skip_nli:
        nli = ErlangshenNLIEvaluator(
            hf_home=args.hf_home,
            model_id=NLI_MODEL_ID,
            max_length=NLI_MAX_LENGTH,
            entailment_threshold=DEFAULT_ENTAILMENT_THRESHOLD,
            contradiction_threshold=DEFAULT_CONTRADICTION_THRESHOLD,
        )
    if not args.skip_judge:
        settings = get_settings()
        judge = RestrictedLLMJudge(
            settings=settings,
            model_version=settings.llm_model,
        )

    budget = JudgeBudget(
        max_calls=args.max_judge_calls,
        max_cost_cny=args.max_cost_cny,
    )
    review_rows, metrics = evaluate_review_set(
        records,
        nli=nli,
        judge=judge,
        budget=budget,
    )

    # Body-omission audit (deterministic, no model calls).
    body: dict[str, Any] | None = None
    constructed = build_constructed_omission_example(corpus_index)
    baseline_rows: list[dict[str, Any]] = []
    if args.baseline_results.is_file():
        baseline_rows = load_jsonl(args.baseline_results)
        body = audit_baseline_body(
            baseline_rows,
            threshold=args.coverage_threshold,
        )

    baseline_rows_out: list[dict[str, Any]] = []
    baseline_summary: dict[str, Any] | None = None
    if (
        baseline_rows
        and not args.skip_baseline_audit
        and nli is not None
    ):
        baseline_rows_out, baseline_summary = evaluate_baseline_audit(
            baseline_rows,
            nli=nli,
            judge=judge,
            budget=budget,
            body_audit=body,
            conflict_row_ids=BASELINE_CONFLICT_ROW_IDS,
        )

    five_node = next(
        record
        for record in records
        if record["id"] == validation["required_five_node_id"]
    )
    structural_semantic_demo = {
        "id": five_node["id"],
        "claim": five_node["claim"],
        "gold_label": five_node["label"],
        "evidence_quote_contains": REQUIRED_FIVE_NODE_QUOTE,
        "v1_structural_check": build_v1_structural_check(
            five_node,
            corpus_index,
        ),
        "nli_prediction": next(
            row["nli_prediction"]
            for row in review_rows
            if row["id"] == five_node["id"]
        ),
        "judge_prediction": next(
            row["judge_prediction"]
            for row in review_rows
            if row["id"] == five_node["id"]
        ),
        "note": (
            "V1 结构检查通过（引用 ID/Chunk/字符范围/标记集合均合法），"
            "但绑定证据明确写“5 节点容忍 2 个故障”，回答写成 3 个故障，"
            "属于结构通过但语义矛盾。"
        ),
    }

    config = {
        "review_set": {
            "path": str(args.review_set),
            "sha256": review_sha256,
            "count": len(records),
        },
        "corpora": {
            "distributed-systems": str(DIST_CORPUS_ROOT / "distributed-systems"),
            "week5-v1": [str(path.relative_to(PROJECT_ROOT)) for path in CORPUS_PATHS],
        },
        "nli": (
            {
                "enabled": True,
                "model_id": NLI_MODEL_ID,
                "model_version": nli.model_version,
                "hf_home": str(nli.hf_home),
                "local_files_only": nli.local_files_only,
                "max_length": nli.max_length,
                "device": "cpu",
                "label_order": ["CONTRADICTION", "NEUTRAL", "ENTAILMENT"],
                "input_order": "premise=evidence quote, hypothesis=Claim",
                "entailment_threshold": nli.entailment_threshold,
                "contradiction_threshold": nli.contradiction_threshold,
                "long_evidence": (
                    "sentence/line windows; per-quote probability = max "
                    "over windows; joint pass only when all evidence fits "
                    "one window, otherwise skipped (never truncated)"
                ),
                "decision_rule": (
                    "supported if best entailment >= threshold and no "
                    "contradiction >= threshold; contradicted if best "
                    "contradiction >= threshold and no entailment >= "
                    "threshold; insufficient otherwise or when both are "
                    "strong (conflict)"
                ),
            }
            if nli is not None
            else {"enabled": False}
        ),
        "judge": (
            {
                "enabled": True,
                "model": judge.model_version,
                "base_url": (
                    settings.llm_base_url if settings is not None else None
                ),
                "temperature": (
                    settings.llm_temperature
                    if settings is not None
                    else None
                ),
                "max_output_tokens": (
                    settings.llm_max_output_tokens
                    if settings is not None
                    else None
                ),
                "timeout_seconds": (
                    settings.request_timeout_seconds
                    if settings is not None
                    else None
                ),
                "max_retries": (
                    settings.llm_max_retries
                    if settings is not None
                    else None
                ),
                "response_format": "json_object",
                "schema": {
                    "required_keys": [
                        "label",
                        "reason",
                        "evidence_ids",
                    ],
                    "label_enum": list(SEMANTIC_LABELS),
                    "extra_keys": "rejected",
                    "evidence_ids": (
                        "must be a subset of the bound evidence IDs; at "
                        "least one for supported/contradicted"
                    ),
                },
                "input_policy": (
                    "Claim + all bound evidence quotes; no external "
                    "knowledge; conflict -> insufficient"
                ),
                "model_version_note": (
                    "DeepSeek API does not return a model snapshot id; "
                    "the requested model name is recorded"
                ),
                "input_cost_per_million_tokens": (
                    settings.llm_input_cost_per_million_tokens
                    if settings is not None
                    else None
                ),
                "output_cost_per_million_tokens": (
                    settings.llm_output_cost_per_million_tokens
                    if settings is not None
                    else None
                ),
            }
            if judge is not None
            else {"enabled": False}
        ),
        "body_omission": {
            "coverage_threshold": args.coverage_threshold,
            "method": (
                "deterministic normalization + character-bigram coverage; "
                "no semantic judge used for body omission"
            ),
        },
        "budget": {
            "max_judge_calls": args.max_judge_calls,
            "max_cost_cny": args.max_cost_cny,
        },
        "skip_nli": args.skip_nli,
        "skip_judge": args.skip_judge,
        "skip_baseline_audit": args.skip_baseline_audit,
    }

    artifacts = {
        "review_results": str(args.results_dir / "claim-semantic-eval.jsonl"),
        "baseline_claim_audit": str(
            args.results_dir / "baseline-claim-audit.jsonl"
        ),
        "summary": str(
            args.results_dir / "claim-semantic-eval-summary.json"
        ),
    }
    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": config,
        "review_set_validation": validation,
        "metrics": metrics,
        "budget": budget.to_dict(),
        "body_omission_audit": {
            "baseline": (
                {
                    key: body[key]
                    for key in (
                        "threshold",
                        "rows",
                        "rows_with_claims",
                        "refusal_rows",
                        "claims",
                        "in_body_exact",
                        "non_exact_count",
                        "non_exact_claims",
                        "omitted_claims",
                        "omitted_count",
                        "omitted_at_0_75",
                        "marker_mismatch_rows",
                        "min_bigram_coverage",
                        "median_bigram_coverage",
                    )
                }
                if body is not None
                else None
            ),
            "constructed": constructed,
        },
        "structural_semantic_demo": structural_semantic_demo,
        "baseline_audit": baseline_summary,
        "artifacts": artifacts,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "claim-semantic-eval.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in review_rows)
        + "\n",
        encoding="utf-8",
    )
    (args.results_dir / "baseline-claim-audit.jsonl").write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False) for row in baseline_rows_out
        )
        + ("\n" if baseline_rows_out else ""),
        encoding="utf-8",
    )
    (args.results_dir / "claim-semantic-eval-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print_summary(
        validation=validation,
        metrics=metrics,
        budget=budget,
        baseline_summary=baseline_summary,
        body=(
            {
                "threshold": body["threshold"],
                "rows": body["rows"],
                "rows_with_claims": body["rows_with_claims"],
                "refusal_rows": body["refusal_rows"],
                "claims": body["claims"],
                "in_body_exact": body["in_body_exact"],
                "non_exact_count": body["non_exact_count"],
                "omitted_count": body["omitted_count"],
                "omitted_at_0_75": body["omitted_at_0_75"],
                "omitted_claims": body["omitted_claims"],
                "min_bigram_coverage": body["min_bigram_coverage"],
                "median_bigram_coverage": body["median_bigram_coverage"],
            }
            if body is not None
            else {
                "threshold": args.coverage_threshold,
                "rows": 0,
                "rows_with_claims": 0,
                "refusal_rows": 0,
                "claims": 0,
                "in_body_exact": 0,
                "non_exact_count": 0,
                "omitted_count": 0,
                "omitted_at_0_75": [],
                "omitted_claims": [],
                "min_bigram_coverage": None,
                "median_bigram_coverage": None,
            }
        ),
        constructed=constructed,
        nli=nli,
        judge=judge,
        config=config,
    )
    print("\n=== Artifacts ===")
    print(json.dumps(artifacts, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
