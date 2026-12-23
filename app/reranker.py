"""Cross-encoder reranking with model-version caching and safe fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Protocol, Sequence

from app.config import Settings


class RerankerError(RuntimeError):
    """Raised when a cross-encoder cannot be loaded or cannot score inputs."""


class CrossEncoderScorer(Protocol):
    """Minimal interface used by the retrieval service and test doubles."""

    @property
    def metadata(self) -> dict[str, Any]: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True, slots=True)
class RerankerSpec:
    """Model identity and inference settings that define one cached scorer."""

    model: str
    revision: str
    max_length: int
    batch_size: int
    device: str
    local_files_only: bool

    @classmethod
    def from_settings(cls, settings: Settings) -> RerankerSpec:
        return cls(
            model=settings.rerank_model,
            revision=settings.rerank_model_revision,
            max_length=settings.rerank_max_length,
            batch_size=settings.rerank_batch_size,
            device=settings.rerank_device,
            local_files_only=settings.rerank_local_files_only,
        )


RerankerFactory = Callable[[RerankerSpec], CrossEncoderScorer]


def resolve_device(device: str) -> str:
    """Resolve ``auto`` without importing torch at module import time."""
    if device != "auto":
        return device
    try:
        import torch  # noqa: PLC0415

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - depends on local runtime
        return "cpu"


def _resolve_model_version(
    model: object,
    spec: RerankerSpec,
    resolved_path: str | None,
) -> str:
    """Return a concrete model revision when the loader exposes one."""
    inner = getattr(model, "model", None)
    config = getattr(inner, "config", None)
    for attribute in ("_commit_hash", "commit_hash"):
        value = getattr(config, attribute, None)
        if value:
            return str(value)

    # Hugging Face snapshots are stored under a commit-named directory.
    for candidate in (resolved_path, getattr(inner, "name_or_path", None)):
        if not candidate:
            continue
        name = Path(str(candidate)).name
        if len(name) == 40 and all(
            character in "0123456789abcdef" for character in name.lower()
        ):
            return name

    return spec.revision or "unknown"


def _resolved_path(model: object) -> str | None:
    inner = getattr(model, "model", None)
    for candidate in (
        getattr(inner, "name_or_path", None),
        getattr(inner, "config", None),
    ):
        if candidate is None:
            continue
        value = getattr(candidate, "_name_or_path", candidate)
        if isinstance(value, str) and value:
            return value
    return None


class SentenceTransformersCrossEncoder:
    """Adapter around ``sentence_transformers.CrossEncoder``.

    ``predict`` is called without an explicit activation override, so the
    stored score is the model's direct (un-normalized) output rather than a
    candidate-set min-max score.  The score is therefore safe to threshold
    outside the candidate pool.
    """

    def __init__(self, spec: RerankerSpec) -> None:
        self.spec = spec
        self.device = resolve_device(spec.device)
        self._predict_lock = Lock()
        try:
            from sentence_transformers import CrossEncoder  # noqa: PLC0415
        except Exception as exc:  # pragma: no cover - dependency guard
            raise RerankerError(
                f"cross-encoder dependency unavailable: {exc}"
            ) from exc

        kwargs: dict[str, Any] = {
            "device": self.device,
            "local_files_only": spec.local_files_only,
            "max_length": spec.max_length,
        }
        if spec.revision and not Path(spec.model).exists():
            kwargs["revision"] = spec.revision
        try:
            model = CrossEncoder(spec.model, **kwargs)
        except Exception as exc:
            raise RerankerError(
                f"failed to load cross-encoder {spec.model!r}: {exc}"
            ) from exc

        self._model = model
        model_path = _resolved_path(model)
        self._metadata = {
            "model": spec.model,
            "model_version": _resolve_model_version(
                model,
                spec,
                model_path,
            ),
            "revision": spec.revision,
            "max_length": spec.max_length,
            "batch_size": spec.batch_size,
            "device": self.device,
            "requested_device": spec.device,
            "local_files_only": spec.local_files_only,
            "library": "sentence-transformers",
            "score": "cross_encoder_raw",
            "model_path": model_path,
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self._metadata)

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        inputs = [(query, passage) for passage in passages]
        try:
            with self._predict_lock:
                values = self._model.predict(
                    inputs,
                    batch_size=self.spec.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
        except Exception as exc:
            raise RerankerError(
                f"cross-encoder scoring failed: {exc}"
            ) from exc

        scores = [float(value) for value in values]
        if len(scores) != len(passages):
            raise RerankerError(
                "cross-encoder returned "
                f"{len(scores)} scores for {len(passages)} passages"
            )
        return scores


_CACHE: dict[RerankerSpec, CrossEncoderScorer] = {}
_CACHE_LOCK = Lock()


def get_cached_reranker(
    spec: RerankerSpec,
    *,
    factory: RerankerFactory | None = None,
) -> CrossEncoderScorer:
    """Return a cached scorer; the cache key includes the model version."""
    loader = factory or SentenceTransformersCrossEncoder
    with _CACHE_LOCK:
        cached = _CACHE.get(spec)
        if cached is not None:
            return cached
        scorer = loader(spec)
        _CACHE[spec] = scorer
        return scorer


def clear_reranker_cache() -> None:
    """Test helper that drops cached model instances."""
    with _CACHE_LOCK:
        _CACHE.clear()


def configured_scorer_metadata(settings: Settings) -> dict[str, Any]:
    """Describe the requested scorer before or instead of loading it."""
    return {
        "model": settings.rerank_model,
        "model_version": None,
        "revision": settings.rerank_model_revision,
        "max_length": settings.rerank_max_length,
        "batch_size": settings.rerank_batch_size,
        "device": settings.rerank_device,
        "requested_device": settings.rerank_device,
        "local_files_only": settings.rerank_local_files_only,
        "library": "sentence-transformers",
        "score": "cross_encoder_raw",
        "loaded": False,
    }
