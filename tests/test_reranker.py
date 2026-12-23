from pathlib import Path

import pytest

from app.reranker import (
    RerankerSpec,
    clear_reranker_cache,
    configured_scorer_metadata,
    get_cached_reranker,
    resolve_device,
)
from tests.support import base_settings as make_settings


class FakeScorer:
    def __init__(self, spec: RerankerSpec) -> None:
        self.spec = spec
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "model": self.spec.model,
            "model_version": self.spec.revision,
            "max_length": self.spec.max_length,
            "batch_size": self.spec.batch_size,
            "device": self.spec.device,
            "loaded": True,
        }

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        return [0.0 for _ in passages]


def make_spec(**overrides: object) -> RerankerSpec:
    values: dict[str, object] = {
        "model": "fake/reranker",
        "revision": "v1",
        "max_length": 512,
        "batch_size": 16,
        "device": "cpu",
        "local_files_only": True,
    }
    values.update(overrides)
    return RerankerSpec(**values)  # type: ignore[arg-type]


def test_spec_reads_cross_encoder_settings(tmp_path: Path) -> None:
    settings = make_settings(tmp_path).model_copy(
        update={
            "rerank_model": "fake/reranker",
            "rerank_model_revision": "rev-a",
            "rerank_max_length": 256,
            "rerank_batch_size": 8,
            "rerank_device": "cpu",
            "rerank_local_files_only": True,
        }
    )

    spec = RerankerSpec.from_settings(settings)

    assert spec == RerankerSpec(
        model="fake/reranker",
        revision="rev-a",
        max_length=256,
        batch_size=8,
        device="cpu",
        local_files_only=True,
    )


def test_cached_reranker_reuses_instance_for_same_version() -> None:
    clear_reranker_cache()
    created: list[RerankerSpec] = []

    def factory(spec: RerankerSpec) -> FakeScorer:
        created.append(spec)
        return FakeScorer(spec)

    first = get_cached_reranker(make_spec(), factory=factory)
    second = get_cached_reranker(make_spec(), factory=factory)

    assert first is second
    assert len(created) == 1
    clear_reranker_cache()


def test_cache_key_changes_with_model_version_and_inference_settings() -> None:
    clear_reranker_cache()
    created: list[RerankerSpec] = []

    def factory(spec: RerankerSpec) -> FakeScorer:
        created.append(spec)
        return FakeScorer(spec)

    baseline = get_cached_reranker(make_spec(), factory=factory)
    newer = get_cached_reranker(
        make_spec(revision="v2"),
        factory=factory,
    )
    different_batch = get_cached_reranker(
        make_spec(batch_size=8),
        factory=factory,
    )
    different_length = get_cached_reranker(
        make_spec(max_length=256),
        factory=factory,
    )

    assert baseline is not newer
    assert baseline is not different_batch
    assert baseline is not different_length
    assert len(created) == 4
    clear_reranker_cache()


def test_configured_metadata_describes_unloaded_scorer(tmp_path: Path) -> None:
    settings = make_settings(tmp_path).model_copy(
        update={
            "rerank_model": "fake/reranker",
            "rerank_model_revision": "rev-a",
            "rerank_max_length": 256,
            "rerank_batch_size": 8,
            "rerank_device": "auto",
        }
    )

    metadata = configured_scorer_metadata(settings)

    assert metadata["model"] == "fake/reranker"
    assert metadata["revision"] == "rev-a"
    assert metadata["model_version"] is None
    assert metadata["loaded"] is False
    assert metadata["max_length"] == 256
    assert metadata["batch_size"] == 8
    assert metadata["device"] == "auto"


def test_resolve_device_keeps_explicit_value() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda:0") == "cuda:0"


@pytest.mark.integration
def test_resolve_device_auto_returns_runtime_device() -> None:
    assert resolve_device("auto") in {"cpu", "cuda"}
