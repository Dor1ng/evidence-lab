from threading import Lock
from typing import Any


# The real class is imported on first construction. Keeping this sentinel at
# module scope preserves the existing test seam without importing torch early.
SentenceTransformer: Any = None


class LazyEmbedder:
    """Thread-safe, single-instance loader shared by API/jobs/retrieval.

    Constructing this object does not load the model.  The first concurrent
    caller loads it once while other callers wait, then all callers share the
    same instance.  The real :class:`Embedder` is created only when needed.
    """

    def __init__(
        self,
        model_name: str,
        *,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._lock = Lock()
        self._embedder: Embedder | None = None
        self.load_count = 0

    def _resolve(self) -> "Embedder":
        if self._embedder is None:
            with self._lock:
                if self._embedder is None:
                    self._embedder = Embedder(
                        self.model_name,
                        local_files_only=self.local_files_only,
                    )
                    self.load_count += 1
        return self._embedder

    @property
    def model_version(self) -> str:
        embedder = self._resolve()
        return getattr(embedder, "model_version", self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._resolve().embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        return self._resolve().embed_query(query)


class Embedder:
    def __init__(
        self,
        model_name: str,
        *,
        local_files_only: bool = False,
    ):
        transformer_class = SentenceTransformer
        if transformer_class is None:
            from sentence_transformers import (
                SentenceTransformer as transformer_class,
            )

        self.model = transformer_class(
            model_name,
            local_files_only=local_files_only,
        )
        self.model_version = _resolve_model_version(self.model, model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query])[0]


def _resolve_model_version(model: Any, fallback: str) -> str:
    """Best-effort local snapshot revision for cache keys and trace metadata."""
    candidates: list[Any] = []
    try:
        candidates.append(model[0].auto_model.config)
    except Exception:
        pass
    for candidate in candidates:
        for attribute in ("_commit_hash", "commit_hash"):
            value = getattr(candidate, attribute, None)
            if value:
                return str(value)
    try:
        base = model[0].auto_model
        name = getattr(base, "name_or_path", None)
        if name:
            return str(name)
    except Exception:
        pass
    return fallback
