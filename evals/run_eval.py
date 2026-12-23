"""Run the Week 5 regression questions against the real EvidenceLab pipeline."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock, RLock
from typing import Any, Callable
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.answer import AnswerService  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.embedder import Embedder  # noqa: E402
from app.llm import DeepSeekClient  # noqa: E402
from app.metadata_store import MetadataStore  # noqa: E402
from app.models import (  # noqa: E402
    ExperimentConfig,
    ExperimentMetrics,
    ExperimentRun,
)
from app.retrieval import RetrievalService  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402
from evals.corpus import CORPUS_PATHS  # noqa: E402


DATASET_PATH = PROJECT_ROOT / "evals" / "datasets" / "questions.jsonl"
SPLITS_PATH = PROJECT_ROOT / "evals" / "splits.json"
RESULT_PATH = PROJECT_ROOT / "evals" / "results" / "baseline-v1.jsonl"
DEFAULT_COLLECTION = "week5-v1"
DEFAULT_DATA_DIR = PROJECT_ROOT / ".runtime" / "week5-v1"


class _LockedMetadataStore(MetadataStore):
    """Serialize SQLite writes when questions run concurrently."""

    def __init__(self, database_path: str | Path) -> None:
        super().__init__(database_path)
        # The base class wraps mutations with this lock; it must be re-entrant
        # because the subclass wrappers also hold it while calling super().
        self._write_lock = RLock()

    def save_trace(self, trace: Any) -> None:
        with self._write_lock:
            super().save_trace(trace)

    def save_experiment_run(self, run: ExperimentRun) -> None:
        with self._write_lock:
            super().save_experiment_run(run)


class _LockedRetrievalService(RetrievalService):
    """Keep embedding and Chroma access single-threaded."""

    def __init__(
        self,
        *,
        retrieval_lock: Lock,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._retrieval_lock = retrieval_lock

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        persist: bool = True,
    ) -> Any:
        with self._retrieval_lock:
            return super().retrieve(
                query,
                top_k=top_k,
                persist=persist,
            )


BLIND_PATH = DATASET_PATH.with_name("holdout-v2.jsonl")


def load_questions(split: str = "all") -> list[dict[str, Any]]:
    if split == "blind":
        data = BLIND_PATH.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != "67828d1040608ac9a88a153aa105b89ade6b6cdc18ef218ea0a76526b018b255":
            raise ValueError("holdout-v2 changed; freeze a new dataset version")
        return [json.loads(line) for line in data.splitlines()]
    questions = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if split == "all":
        return questions
    split_ids = set(_load_splits()[split])
    return [
        question
        for question in questions
        if str(question["id"]) in split_ids
    ]


def _load_splits() -> dict[str, list[str]]:
    payload = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    dev = [str(item) for item in payload["dev"]]
    test = [str(item) for item in payload["test"]]
    return {"dev": dev, "test": test}


def serialize_hit(hit: Any) -> dict[str, Any]:
    return {
        "rank": hit.rank,
        "score": hit.score,
        "chunk_id": hit.chunk.chunk_id,
        "source": hit.metadata.get("source"),
        "heading_path": hit.chunk.heading_path,
        "text": hit.chunk.text,
        "retriever": hit.retriever,
        "metadata": dict(hit.metadata),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Week 5 regression dataset.",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help=f"Chroma collection (default: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Allow overwriting the default historical baseline-v1.jsonl "
            "output path when it already exists."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
    )
    parser.add_argument(
        "--experiment-name",
        default="week5-baseline",
    )
    parser.add_argument(
        "--repeat-index",
        type=int,
        default=0,
    )
    parser.add_argument("--candidate-pool-size", type=int)
    parser.add_argument("--context-k", type=int)
    parser.add_argument(
        "--rerank-mode",
        choices=("none", "linear", "rrf", "cross_encoder"),
        default=None,
    )
    parser.add_argument("--rerank-model")
    parser.add_argument("--rerank-model-revision")
    parser.add_argument("--rerank-max-length", type=int)
    parser.add_argument("--rerank-batch-size", type=int)
    parser.add_argument("--rerank-device")
    parser.add_argument(
        "--rerank-local-files-only",
        dest="rerank_local_files_only",
        action="store_true",
        default=None,
    )
    parser.add_argument(
        "--rerank-fallback",
        choices=("linear", "error"),
        default=None,
    )
    parser.add_argument("--vector-weight", type=float)
    parser.add_argument("--lexical-weight", type=float)
    parser.add_argument("--lexical-heading-weight", type=float)
    parser.add_argument("--source-diversity-penalty", type=float)
    parser.add_argument(
        "--no-lexical-recall",
        dest="lexical_recall_enabled",
        action="store_false",
        default=None,
    )
    parser.add_argument(
        "--retrieval-index-mode",
        choices=("auto", "legacy", "fts"),
        default=None,
        help=(
            "Lexical/candidate backend: auto (FTS5 when migrated), legacy "
            "(full scan control), or fts (requires migrated collection)."
        ),
    )
    parser.add_argument(
        "--fts-shortlist-size",
        type=int,
        default=None,
        help="BM25 shortlist size before coverage rerank/truncation.",
    )
    parser.add_argument(
        "--fts-ranking-mode",
        choices=("coverage", "bm25", "bilingual"),
        default=None,
        help="FTS lexical ranking: BM25 shortlist + coverage, bilingual concepts, or pure BM25.",
    )
    parser.add_argument(
        "--deduplicate-context",
        dest="context_dedup_enabled",
        action="store_true",
        default=None,
    )
    parser.add_argument("--rrf-k", type=int)
    parser.add_argument(
        "--evidence-gate",
        dest="evidence_gate_enabled",
        action="store_true",
        default=None,
        help="Enable the pre-answer evidence sufficiency gate.",
    )
    parser.add_argument(
        "--no-evidence-gate",
        dest="evidence_gate_enabled",
        action="store_false",
        default=None,
    )
    parser.add_argument(
        "--evidence-gate-score-source",
        choices=("auto", "cross_encoder", "vector"),
        default=None,
    )
    parser.add_argument("--evidence-gate-low-threshold", type=float)
    parser.add_argument("--evidence-gate-high-threshold", type=float)
    parser.add_argument(
        "--evidence-gate-vector-low-threshold",
        type=float,
    )
    parser.add_argument(
        "--evidence-gate-vector-high-threshold",
        type=float,
    )
    parser.add_argument(
        "--evidence-gate-cross-encoder-low-threshold",
        type=float,
    )
    parser.add_argument(
        "--evidence-gate-cross-encoder-high-threshold",
        type=float,
    )
    parser.add_argument("--evidence-gate-threshold-version")
    parser.add_argument(
        "--split",
        choices=("all", "dev", "test", "blind"),
        default="all",
        help="Question split to run (default: all)",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate deterministic retrieval without calling the answer model.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of questions answered concurrently (default: 1)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    settings = _with_data_dir(get_settings(), args.data_dir)
    settings = _with_experiment_overrides(settings, args)
    settings.ensure_directories()
    output_path = args.output or _default_output_path(args, settings)
    if args.split == "blind" and (not args.output or output_path.exists()):
        parser.error("blind requires a fresh explicit --output")
    if (
        args.output is None
        and output_path == RESULT_PATH
        and output_path.exists()
        and not args.force
    ):
        parser.error(
            f"refusing to overwrite historical baseline: {output_path}; "
            "pass --output for a new file or --force to overwrite it"
        )

    metadata_store = _LockedMetadataStore(settings.sqlite_path)
    vector_store = VectorStore(
        settings.chroma_path,
        collection_name=args.collection,
    )
    if vector_store.count() == 0:
        raise RuntimeError(f"collection is empty: {args.collection}")

    retrieval_service = _LockedRetrievalService(
        retrieval_lock=Lock(),
        settings=settings,
        embedder=Embedder(
            settings.embedding_model,
            local_files_only=settings.embedding_local_files_only,
        ),
        metadata_store=metadata_store,
        vector_store=vector_store,
    )
    answer_service = (
        None
        if args.retrieval_only
        else AnswerService(
            settings=settings,
            retrieval_service=retrieval_service,
            metadata_store=metadata_store,
            llm_client=(
                DeepSeekClient(settings) if args.workers > 1 else None
            ),
        )
    )

    questions = load_questions(args.split)
    config = _build_experiment_config(
        settings=settings,
        args=args,
        collection_count=vector_store.count(),
        questions=questions,
    )
    started_at = datetime.now(UTC)

    def process_question(
        question: dict[str, Any],
    ) -> dict[str, Any]:
        if args.retrieval_only:
            trace = retrieval_service.retrieve(str(question["query"]))
            answer = ""
            citations: list[dict[str, Any]] = []
            claims: list[dict[str, Any]] = []
            model = settings.embedding_model
            latency_ms = trace.latency_ms
            token_usage = {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "estimated_cost": 0.0,
            }
        else:
            if answer_service is None:
                raise RuntimeError("answer service is not initialized")
            response = answer_service.answer(str(question["query"]))
            trace = metadata_store.get_trace(response.trace_id)
            if trace is None:
                raise RuntimeError(f"missing trace: {response.trace_id}")
            answer = response.answer
            citations = [
                citation.model_dump(mode="json")
                for citation in response.citations
            ]
            claims = [
                claim.model_dump(mode="json")
                for claim in response.claims
            ]
            model = response.model
            latency_ms = response.latency_ms
            token_usage = response.token_usage.model_dump(mode="json")

        result = {
            "id": question["id"],
            "category": question["category"],
            "collection": trace.collection,
            "query": question["query"],
            "expected_behavior": question["expected_behavior"],
            "expected_answer": question["expected_answer"],
            "answer": answer,
            "citations": citations,
            "claims": claims,
            "trace_id": trace.trace_id,
            "model": model,
            "latency_ms": latency_ms,
            "token_usage": token_usage,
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
            "rerank": (
                trace.rerank
                or trace.config.get("rerank", {})
            ),
            "ranking_stages": trace.config.get("ranking_stages", {}),
            "evidence_gate": trace.evidence_gate,
            "experiment_config": config.model_dump(mode="json"),
            "errors": trace.errors,
        }
        print(f"{question['id']} completed: {trace.trace_id}", flush=True)
        return result

    results = _process_questions(
        questions,
        process_question,
        args.workers,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(
            json.dumps(result, ensure_ascii=False)
            for result in results
        )
        + "\n",
        encoding="utf-8",
    )

    metrics = _build_metrics(
        questions,
        results,
        retrieval_only=args.retrieval_only,
    )
    run = ExperimentRun(
        run_id=f"run_{uuid4().hex}",
        experiment_name=config.experiment_name,
        config=config,
        status="completed",
        started_at=started_at,
        completed_at=datetime.now(UTC),
        artifact_path=str(output_path),
        metrics=metrics,
    )
    metadata_store.save_experiment_run(run)
    print(f"results written to {output_path}", flush=True)
    print(f"experiment run written to sqlite: {run.run_id}", flush=True)
    print(
        "Recall@5: "
        f"{metrics.recall_at_5_hits}/{metrics.recall_at_5_total}",
        flush=True,
    )
    print(
        f"average retrieval latency: {metrics.average_latency_ms:.1f} ms",
        flush=True,
    )
    if not args.retrieval_only:
        print(
            f"strict pass: {metrics.strict_pass}/{metrics.question_count}",
            flush=True,
        )
    return 0


def _process_questions(
    questions: list[dict[str, Any]],
    process_one: Callable[[dict[str, Any]], dict[str, Any]],
    workers: int,
) -> list[dict[str, Any]]:
    if workers <= 1:
        return [process_one(question) for question in questions]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(process_one, questions))


def _build_experiment_config(
    *,
    settings: Settings,
    args: argparse.Namespace,
    collection_count: int,
    questions: list[dict[str, Any]] | None = None,
) -> ExperimentConfig:
    if settings.candidate_pool_size is not None:
        candidate_pool_size = min(
            settings.candidate_pool_size,
            collection_count,
        )
    else:
        candidate_pool_size = min(
            max(settings.top_k * 4, 20),
            collection_count,
        )

    return ExperimentConfig(
        experiment_name=args.experiment_name,
        collection=args.collection,
        dataset_path=str(BLIND_PATH if getattr(args, "split", "all")=="blind" else DATASET_PATH),
        dataset_sha256=_questions_sha256(
            questions
            if questions is not None
            else load_questions(getattr(args, "split", "all"))
        ),
        dataset_split=getattr(args, "split", "all"),
        evaluation_mode=(
            "retrieval"
            if getattr(args, "retrieval_only", False)
            else "full"
        ),
        corpus_sha256=_corpus_sha256(),
        code_revision=_git_revision(),
        embedding_model=settings.embedding_model,
        answer_model=settings.llm_model,
        candidate_pool_size=max(candidate_pool_size, 1),
        top_k=settings.top_k,
        context_k=settings.context_k,
        rerank_mode=settings.rerank_mode,
        rerank_vector_weight=settings.rerank_vector_weight,
        rerank_lexical_weight=settings.rerank_lexical_weight,
        lexical_recall_enabled=settings.lexical_recall_enabled,
        retrieval_index_mode=settings.retrieval_index_mode,
        fts_shortlist_size=settings.fts_shortlist_size,
        fts_ranking_mode=settings.fts_ranking_mode,
        lexical_heading_weight=settings.lexical_heading_weight,
        source_diversity_penalty=settings.source_diversity_penalty,
        context_dedup_enabled=settings.context_dedup_enabled,
        rrf_k=settings.rrf_k,
        rerank_model=settings.rerank_model,
        rerank_model_revision=settings.rerank_model_revision,
        rerank_max_length=settings.rerank_max_length,
        rerank_batch_size=settings.rerank_batch_size,
        rerank_device=settings.rerank_device,
        rerank_fallback=settings.rerank_fallback,
        evidence_gate_enabled=settings.evidence_gate_enabled,
        evidence_gate_score_source=settings.evidence_gate_score_source,
        evidence_gate_low_threshold=settings.evidence_gate_low_threshold,
        evidence_gate_high_threshold=settings.evidence_gate_high_threshold,
        evidence_gate_vector_low_threshold=(
            settings.evidence_gate_vector_low_threshold
        ),
        evidence_gate_vector_high_threshold=(
            settings.evidence_gate_vector_high_threshold
        ),
        evidence_gate_cross_encoder_low_threshold=(
            settings.evidence_gate_cross_encoder_low_threshold
        ),
        evidence_gate_cross_encoder_high_threshold=(
            settings.evidence_gate_cross_encoder_high_threshold
        ),
        evidence_gate_threshold_version=(
            settings.evidence_gate_threshold_version
        ),
        temperature=settings.llm_temperature,
        repeat_index=args.repeat_index,
    )


def _build_metrics(
    questions: list[dict[str, Any]],
    results: list[dict[str, Any]],
    *,
    retrieval_only: bool = False,
) -> ExperimentMetrics:
    from evals.scripts.build_v1_report import (  # noqa: PLC0415
        calculate_citation_validity,
        calculate_recall_at_5,
        calculate_supported_claim_ratio,
        percentile,
        score_result,
    )

    scored = [
        (question, result, *score_result(question, result))
        for question, result in zip(questions, results, strict=True)
    ]
    passed = (
        0
        if retrieval_only
        else sum(1 for _, _, is_passed, _ in scored if is_passed)
    )
    answerable_total = sum(
        1 for question, _, _, _ in scored if bool(question["answerable"])
    )
    answerable_pass = sum(
        1
        for question, _, is_passed, _ in scored
        if bool(question["answerable"]) and is_passed
    )
    recall_hits, recall_total = calculate_recall_at_5(
        questions,
        results,
    )
    citation_valid, citation_total = calculate_citation_validity(results)
    supported_claims, total_claims = calculate_supported_claim_ratio(results)
    latencies = [float(result["latency_ms"]) for _, result, _, _ in scored]
    total_tokens = sum(
        int(result["token_usage"]["total_tokens"])
        for _, result, _, _ in scored
    )
    estimated_cost = sum(
        float(result["token_usage"]["estimated_cost"])
        for _, result, _, _ in scored
    )
    error_count = sum(len(result["errors"]) for _, result, _, _ in scored)

    return ExperimentMetrics(
        question_count=len(scored),
        strict_pass=passed,
        answerable_pass=answerable_pass,
        answerable_total=answerable_total,
        refusal_pass=passed - answerable_pass,
        refusal_total=len(scored) - answerable_total,
        recall_at_5_hits=recall_hits,
        recall_at_5_total=recall_total,
        citation_valid=citation_valid,
        citation_total=citation_total,
        supported_claims=supported_claims,
        total_claims=total_claims,
        total_tokens=total_tokens,
        estimated_cost=estimated_cost,
        average_latency_ms=(
            sum(latencies) / len(latencies) if latencies else 0.0
        ),
        p95_latency_ms=percentile(latencies, 0.95),
        error_count=error_count,
    )


def _questions_sha256(questions: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for question in questions:
        digest.update(
            json.dumps(
                question,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _corpus_sha256() -> str:
    digest = hashlib.sha256()
    for path in CORPUS_PATHS:
        digest.update(
            path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8")
        )
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    revision = result.stdout.strip()
    return revision or None


def _with_data_dir(settings: Settings, data_dir: Path) -> Settings:
    return settings.model_copy(
        update={
            "data_dir": data_dir,
            "sqlite_path": data_dir / "evidence_lab.db",
            "chroma_path": data_dir / "chroma",
            "corpus_path": data_dir / "corpus",
        }
    )


def _default_output_path(
    args: argparse.Namespace,
    settings: Settings | None = None,
) -> Path:
    custom = _has_custom_configuration(args, settings)
    if args.split == "all" and not args.retrieval_only:
        if not custom:
            return RESULT_PATH
        return (
            PROJECT_ROOT
            / "evals"
            / "results"
            / f"all-full-{_configuration_slug(args, settings, custom=True)}.jsonl"
        )
    mode = "retrieval" if args.retrieval_only else "full"
    suffix = (
        f"-{_configuration_slug(args, settings, custom=custom)}"
        if custom
        else ""
    )
    return (
        PROJECT_ROOT
        / "evals"
        / "results"
        / f"{args.split}-{mode}{suffix}.jsonl"
    )


def _has_custom_configuration(
    args: argparse.Namespace,
    settings: Settings | None,
) -> bool:
    """Return whether a run differs from the plain V1/full baseline.

    Any non-default CLI override, gate, cross-encoder, custom weight, or
    custom threshold must not silently reuse the historical baseline path.
    """
    argument_names = (
        "candidate_pool_size",
        "context_k",
        "rerank_mode",
        "rerank_model",
        "rerank_model_revision",
        "rerank_max_length",
        "rerank_batch_size",
        "rerank_device",
        "rerank_local_files_only",
        "rerank_fallback",
        "vector_weight",
        "lexical_weight",
        "lexical_heading_weight",
        "source_diversity_penalty",
        "lexical_recall_enabled",
        "retrieval_index_mode",
        "fts_shortlist_size",
        "fts_ranking_mode",
        "context_dedup_enabled",
        "rrf_k",
        "evidence_gate_enabled",
        "evidence_gate_score_source",
        "evidence_gate_low_threshold",
        "evidence_gate_high_threshold",
        "evidence_gate_vector_low_threshold",
        "evidence_gate_vector_high_threshold",
        "evidence_gate_cross_encoder_low_threshold",
        "evidence_gate_cross_encoder_high_threshold",
        "evidence_gate_threshold_version",
    )
    if any(
        getattr(args, name, None) is not None for name in argument_names
    ):
        return True
    if settings is None:
        return False
    return bool(
        settings.rerank_mode != "linear"
        or settings.evidence_gate_enabled
        or settings.rerank_vector_weight != 0.5
        or settings.rerank_lexical_weight != 0.5
        or settings.lexical_recall_enabled is not True
        or settings.retrieval_index_mode != "auto"
        or settings.fts_ranking_mode != "coverage"
        or settings.context_dedup_enabled is not True
        or settings.source_diversity_penalty != 0.05
        or settings.rrf_k != 60
        or settings.evidence_gate_score_source != "auto"
    )


def _configuration_slug(
    args: argparse.Namespace,
    settings: Settings | None,
    *,
    custom: bool,
) -> str:
    parts: list[str] = []
    mode = getattr(args, "rerank_mode", None) or (
        settings.rerank_mode if settings is not None else "linear"
    )
    if mode != "linear":
        parts.append(mode)
    if getattr(args, "lexical_recall_enabled", None) is False or (
        getattr(args, "rerank_mode", None) is None
        and settings is not None
        and settings.lexical_recall_enabled is False
    ):
        parts.append("nolexical")
    index_mode = getattr(args, "retrieval_index_mode", None) or (
        settings.retrieval_index_mode if settings is not None else "auto"
    )
    if index_mode != "auto":
        parts.append(f"idx-{index_mode}")
    ranking_mode = getattr(args, "fts_ranking_mode", None) or (
        settings.fts_ranking_mode if settings is not None else "coverage"
    )
    if ranking_mode != "coverage":
        parts.append(f"rank-{ranking_mode}")
    gate_enabled = getattr(args, "evidence_gate_enabled", None)
    if gate_enabled is None and settings is not None:
        gate_enabled = settings.evidence_gate_enabled
    if gate_enabled:
        parts.append("gate")
    if not parts and custom:
        parts.append("custom")
    return "-".join(parts) or "default"


def _strategy_slug(args: argparse.Namespace) -> str:
    mode = getattr(args, "rerank_mode", None) or "linear"
    if getattr(args, "lexical_recall_enabled", None) is False:
        mode = f"{mode}-nolexical"
    return mode


def _with_experiment_overrides(
    settings: Settings,
    args: argparse.Namespace,
) -> Settings:
    updates: dict[str, object] = {}
    if args.candidate_pool_size is not None:
        updates["candidate_pool_size"] = args.candidate_pool_size
    if getattr(args, "context_k", None) is not None:
        updates["context_k"] = args.context_k
    if args.rerank_mode is not None:
        updates["rerank_mode"] = args.rerank_mode
    for argument, field in (
        ("rerank_model", "rerank_model"),
        ("rerank_model_revision", "rerank_model_revision"),
        ("rerank_max_length", "rerank_max_length"),
        ("rerank_batch_size", "rerank_batch_size"),
        ("rerank_device", "rerank_device"),
        ("rerank_local_files_only", "rerank_local_files_only"),
        ("rerank_fallback", "rerank_fallback"),
        ("evidence_gate_enabled", "evidence_gate_enabled"),
        ("evidence_gate_score_source", "evidence_gate_score_source"),
        ("evidence_gate_low_threshold", "evidence_gate_low_threshold"),
        ("evidence_gate_high_threshold", "evidence_gate_high_threshold"),
        (
            "evidence_gate_vector_low_threshold",
            "evidence_gate_vector_low_threshold",
        ),
        (
            "evidence_gate_vector_high_threshold",
            "evidence_gate_vector_high_threshold",
        ),
        (
            "evidence_gate_cross_encoder_low_threshold",
            "evidence_gate_cross_encoder_low_threshold",
        ),
        (
            "evidence_gate_cross_encoder_high_threshold",
            "evidence_gate_cross_encoder_high_threshold",
        ),
        (
            "evidence_gate_threshold_version",
            "evidence_gate_threshold_version",
        ),
    ):
        value = getattr(args, argument, None)
        if value is not None:
            updates[field] = value
    if args.vector_weight is not None:
        updates["rerank_vector_weight"] = args.vector_weight
    if args.lexical_weight is not None:
        updates["rerank_lexical_weight"] = args.lexical_weight
    if getattr(args, "lexical_heading_weight", None) is not None:
        updates["lexical_heading_weight"] = args.lexical_heading_weight
    if getattr(args, "source_diversity_penalty", None) is not None:
        updates["source_diversity_penalty"] = (
            args.source_diversity_penalty
        )
    if getattr(args, "lexical_recall_enabled", None) is not None:
        updates["lexical_recall_enabled"] = args.lexical_recall_enabled
    if getattr(args, "retrieval_index_mode", None) is not None:
        updates["retrieval_index_mode"] = args.retrieval_index_mode
    if getattr(args, "fts_shortlist_size", None) is not None:
        updates["fts_shortlist_size"] = args.fts_shortlist_size
    if getattr(args, "fts_ranking_mode", None) is not None:
        updates["fts_ranking_mode"] = args.fts_ranking_mode
    if getattr(args, "context_dedup_enabled", None) is not None:
        updates["context_dedup_enabled"] = args.context_dedup_enabled
    if args.rrf_k is not None:
        updates["rrf_k"] = args.rrf_k
    return settings.model_copy(update=updates)


if __name__ == "__main__":
    raise SystemExit(main())
