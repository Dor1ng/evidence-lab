"""Stateless test doubles and per-test settings factories."""

from pathlib import Path

from app.config import Settings


def base_settings(tmp_path: Path, **overrides: object) -> Settings:
    data = tmp_path / "data"
    values = dict(
        data_dir=data,
        sqlite_path=data / "metadata.db",
        chroma_path=data / "chroma",
        corpus_path=data / "corpus",
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


def chunk_settings(tmp_path: Path) -> Settings:
    return base_settings(tmp_path, chunk_size_chars=100, chunk_overlap_chars=20)


def collection_settings(tmp_path: Path, **overrides: object) -> Settings:
    values = dict(
        import_staging_dir=tmp_path / "data" / "staging",
        chunk_size_chars=100,
        chunk_overlap_chars=20,
        retrieval_index_mode="auto",
        rerank_mode="linear",
        top_k=5,
        context_k=3,
    )
    values.update(overrides)
    return base_settings(tmp_path, **values)


class QueryEmbedder:
    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class FixedEmbedder(QueryEmbedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


class FakeVectorResult:
    def __init__(self, rows: list[list[float]]) -> None:
        self.rows = rows

    def tolist(self) -> list[list[float]]:
        return self.rows
