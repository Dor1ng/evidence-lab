from argparse import Namespace
from pathlib import Path

from app.config import Settings
from evals.run_eval import (
    _build_experiment_config,
    _default_output_path,
    _with_experiment_overrides,
    build_parser,
)


def make_settings(tmp_path: Path, **overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "sqlite_path": tmp_path / "data" / "metadata.db",
        "chroma_path": tmp_path / "data" / "chroma",
        "corpus_path": tmp_path / "data" / "corpus",
        "top_k": 5,
        "context_k": 5,
        "candidate_pool_size": None,
    }
    values.update(overrides)
    return Settings(**values)


def test_new_strategy_defaults_keep_v1_behavior(tmp_path: Path) -> None:
    settings = Settings(_env_file=None)

    assert settings.rerank_mode == "linear"
    assert settings.rerank_fallback == "linear"
    assert settings.evidence_gate_enabled is False
    assert settings.evidence_gate_score_source == "auto"
    assert settings.evidence_gate_low_threshold is None
    assert settings.evidence_gate_high_threshold is None
    assert settings.evidence_gate_threshold_version == "uncalibrated"
    assert settings.rerank_model == "BAAI/bge-reranker-base"
    assert settings.rerank_device == "auto"


def test_runner_accepts_cross_encoder_and_gate_overrides() -> None:
    args = build_parser().parse_args(
        [
            "--rerank-mode",
            "cross_encoder",
            "--rerank-model",
            "fake/reranker",
            "--rerank-model-revision",
            "rev-1",
            "--rerank-max-length",
            "256",
            "--rerank-batch-size",
            "8",
            "--rerank-device",
            "cpu",
            "--rerank-fallback",
            "linear",
            "--evidence-gate",
            "--evidence-gate-score-source",
            "cross_encoder",
            "--evidence-gate-low-threshold",
            "0.4",
            "--evidence-gate-high-threshold",
            "0.6",
            "--evidence-gate-threshold-version",
            "dev-v1",
            "--retrieval-only",
        ],
    )

    assert args.rerank_mode == "cross_encoder"
    assert args.rerank_model == "fake/reranker"
    assert args.rerank_model_revision == "rev-1"
    assert args.rerank_max_length == 256
    assert args.rerank_batch_size == 8
    assert args.rerank_device == "cpu"
    assert args.rerank_fallback == "linear"
    assert args.evidence_gate_enabled is True
    assert args.evidence_gate_score_source == "cross_encoder"
    assert args.evidence_gate_low_threshold == 0.4
    assert args.evidence_gate_high_threshold == 0.6
    assert args.evidence_gate_threshold_version == "dev-v1"


def test_experiment_overrides_apply_cross_encoder_and_gate(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    args = build_parser().parse_args(
        [
            "--rerank-mode",
            "cross_encoder",
            "--rerank-model",
            "fake/reranker",
            "--rerank-model-revision",
            "rev-1",
            "--rerank-max-length",
            "256",
            "--rerank-batch-size",
            "8",
            "--rerank-device",
            "cpu",
            "--rerank-local-files-only",
            "--rerank-fallback",
            "error",
            "--evidence-gate",
            "--evidence-gate-score-source",
            "vector",
            "--evidence-gate-low-threshold",
            "0.2",
            "--evidence-gate-high-threshold",
            "0.5",
            "--evidence-gate-vector-low-threshold",
            "0.21",
            "--evidence-gate-vector-high-threshold",
            "0.51",
            "--evidence-gate-cross-encoder-low-threshold",
            "0.41",
            "--evidence-gate-cross-encoder-high-threshold",
            "0.61",
            "--evidence-gate-threshold-version",
            "dev-v1",
        ],
    )

    updated = _with_experiment_overrides(settings, args)

    assert updated.rerank_mode == "cross_encoder"
    assert updated.rerank_model == "fake/reranker"
    assert updated.rerank_model_revision == "rev-1"
    assert updated.rerank_max_length == 256
    assert updated.rerank_batch_size == 8
    assert updated.rerank_device == "cpu"
    assert updated.rerank_local_files_only is True
    assert updated.rerank_fallback == "error"
    assert updated.evidence_gate_enabled is True
    assert updated.evidence_gate_score_source == "vector"
    assert updated.evidence_gate_low_threshold == 0.2
    assert updated.evidence_gate_high_threshold == 0.5
    assert updated.evidence_gate_vector_low_threshold == 0.21
    assert updated.evidence_gate_vector_high_threshold == 0.51
    assert updated.evidence_gate_cross_encoder_low_threshold == 0.41
    assert updated.evidence_gate_cross_encoder_high_threshold == 0.61
    assert updated.evidence_gate_threshold_version == "dev-v1"


def test_experiment_config_records_new_strategy_fields(
    tmp_path: Path,
) -> None:
    settings = make_settings(
        tmp_path,
        rerank_mode="cross_encoder",
        rerank_model="fake/reranker",
        rerank_model_revision="rev-1",
        rerank_max_length=256,
        rerank_batch_size=8,
        rerank_device="cpu",
        rerank_fallback="error",
        evidence_gate_enabled=True,
        evidence_gate_score_source="cross_encoder",
        evidence_gate_low_threshold=0.4,
        evidence_gate_high_threshold=0.6,
        evidence_gate_threshold_version="dev-v1",
    )
    args = Namespace(
        experiment_name="dev-cross-encoder-gate",
        collection="week6-v1",
        repeat_index=0,
        split="retrieval-only",
    )

    config = _build_experiment_config(
        settings=settings,
        args=args,
        collection_count=30,
        questions=[],
    )

    assert config.rerank_mode == "cross_encoder"
    assert config.rerank_model == "fake/reranker"
    assert config.rerank_model_revision == "rev-1"
    assert config.rerank_max_length == 256
    assert config.rerank_batch_size == 8
    assert config.rerank_device == "cpu"
    assert config.rerank_fallback == "error"
    assert config.evidence_gate_enabled is True
    assert config.evidence_gate_score_source == "cross_encoder"
    assert config.evidence_gate_low_threshold == 0.4
    assert config.evidence_gate_high_threshold == 0.6
    assert config.evidence_gate_threshold_version == "dev-v1"


def test_default_output_path_separates_cross_encoder_retrieval() -> None:
    args = build_parser().parse_args(
        ["--split", "dev", "--retrieval-only", "--rerank-mode", "cross_encoder"]
    )

    path = _default_output_path(args)

    assert path.name == "dev-retrieval-cross_encoder.jsonl"


def test_default_output_path_keeps_linear_dev_name() -> None:
    args = build_parser().parse_args(["--split", "dev", "--retrieval-only"])

    path = _default_output_path(args)

    assert path.name == "dev-retrieval.jsonl"


def test_default_output_path_never_reuses_baseline_for_custom_runs() -> None:
    gate_args = build_parser().parse_args(
        [
            "--evidence-gate",
            "--evidence-gate-low-threshold",
            "0.4",
            "--evidence-gate-high-threshold",
            "0.6",
        ]
    )
    context_args = build_parser().parse_args(
        ["--split", "dev", "--retrieval-only", "--context-k", "5"]
    )

    gate_path = _default_output_path(gate_args)
    context_path = _default_output_path(context_args)

    assert gate_path.name != "baseline-v1.jsonl"
    assert "gate" in gate_path.name
    assert context_path.name != "dev-retrieval.jsonl"
    assert "custom" in context_path.name


def test_plain_full_run_still_targets_baseline_name() -> None:
    args = build_parser().parse_args([])

    path = _default_output_path(args)

    assert path.name == "baseline-v1.jsonl"


def test_force_flag_parses() -> None:
    args = build_parser().parse_args(["--force"])

    assert args.force is True
