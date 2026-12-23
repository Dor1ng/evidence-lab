from argparse import Namespace
from pathlib import Path

import pytest

from app.config import Settings
from app.metadata_store import MetadataStore
from app.models import ExperimentRun
from evals.scripts.build_v1_report import build_report
from evals.run_eval import (
    _build_experiment_config,
    _default_output_path,
    _process_questions,
    _with_experiment_overrides,
    build_parser,
    load_questions,
)


def test_build_experiment_config_records_resolved_retrieval_settings() -> None:
    settings = Settings(
        _env_file=None,
        top_k=5,
        context_k=3,
        candidate_pool_size=None,
        rerank_mode="rrf",
    )
    args = Namespace(
        experiment_name="pool-default-rrf",
        collection="week6-v1",
        repeat_index=2,
    )

    config = _build_experiment_config(
        settings=settings,
        args=args,
        collection_count=30,
    )

    assert config.candidate_pool_size == 20
    assert config.top_k == 5
    assert config.context_k == 3
    assert config.rerank_mode == "rrf"
    assert config.dataset_split == "all"
    assert config.repeat_index == 2
    assert len(config.dataset_sha256) == 64
    assert len(config.corpus_sha256) == 64


def test_experiment_overrides_are_applied() -> None:
    settings = Settings(_env_file=None)
    args = Namespace(
        candidate_pool_size=40,
        context_k=5,
        rerank_mode="rrf",
        vector_weight=0.2,
        lexical_weight=0.8,
        rrf_k=30,
    )

    updated = _with_experiment_overrides(settings, args)

    assert updated.candidate_pool_size == 40
    assert updated.context_k == 5
    assert updated.rerank_mode == "rrf"
    assert updated.rerank_vector_weight == 0.2
    assert updated.rerank_lexical_weight == 0.8
    assert updated.rrf_k == 30


def test_runner_accepts_split_and_strategy_overrides() -> None:
    args = build_parser().parse_args(
        [
            "--context-k",
            "5",
            "--workers",
            "8",
            "--split",
            "dev",
            "--lexical-heading-weight",
            "0.3",
            "--source-diversity-penalty",
            "0.1",
            "--no-lexical-recall",
            "--deduplicate-context",
            "--retrieval-only",
        ],
    )

    assert args.context_k == 5
    assert args.workers == 8
    assert args.split == "dev"
    assert args.lexical_heading_weight == 0.3
    assert args.source_diversity_penalty == 0.1
    assert args.lexical_recall_enabled is False
    assert args.context_dedup_enabled is True
    assert args.retrieval_only is True


def test_runner_loads_locked_splits() -> None:
    all_questions = load_questions("all")
    dev_questions = load_questions("dev")
    test_questions = load_questions("test")

    assert len(all_questions) == 50
    assert len(dev_questions) == 35
    assert len(test_questions) == 15
    assert {question["id"] for question in dev_questions}.isdisjoint(
        question["id"] for question in test_questions
    )


def test_runner_does_not_overwrite_full_baseline_with_split_results() -> None:
    args = build_parser().parse_args(["--split", "dev", "--retrieval-only"])

    output_path = _default_output_path(args)

    assert output_path.name == "dev-retrieval.jsonl"
    assert "results" in output_path.parts


def test_process_questions_preserves_order_with_workers() -> None:
    questions = [{"id": "E01"}, {"id": "E02"}, {"id": "E03"}]

    def process_one(question: dict[str, str]) -> dict[str, str]:
        return question

    assert _process_questions(questions, process_one, 3) == questions


@pytest.mark.integration
def test_repeat_runs_share_config_and_persist_separately(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        top_k=5,
        context_k=3,
        candidate_pool_size=20,
        rerank_mode="linear",
    )
    configs = [
        _build_experiment_config(
            settings=settings,
            args=Namespace(
                experiment_name="repeatable-pool-20-linear",
                collection="week6-v1",
                repeat_index=repeat_index,
            ),
            collection_count=40,
        )
        for repeat_index in (0, 1)
    ]

    assert configs[0].model_dump(exclude={"repeat_index"}) == (
        configs[1].model_dump(exclude={"repeat_index"})
    )
    assert {config.repeat_index for config in configs} == {0, 1}

    store = MetadataStore(tmp_path / "metadata.db")
    for index, config in enumerate(configs):
        store.save_experiment_run(
            ExperimentRun(
                run_id=f"run-{index}",
                experiment_name=config.experiment_name,
                config=config,
                status="completed",
                artifact_path=f"results/repeat-{index}.jsonl",
            )
        )

    assert store.count_experiment_runs() == 2
    assert store.get_experiment_run("run-0").config == configs[0]
    assert store.get_experiment_run("run-1").config == configs[1]


@pytest.mark.integration
def test_report_requires_experiment_config_snapshot(tmp_path: Path) -> None:
    results_path = tmp_path / "results.jsonl"
    results_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="experiment_config"):
        build_report(
            run_date="2026-10-12",
            unit_tests=None,
            results_path=results_path,
        )
