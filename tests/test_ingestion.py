from pathlib import Path

import pytest

from app.config import Settings
from app.ingestion import IngestService
from app.metadata_store import MetadataStore
from app.vector_store import VectorStore
from tests.support import chunk_settings as make_settings

pytestmark = pytest.mark.integration


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [
            [1.0, float(index), 0.5]
            for index, _ in enumerate(texts)
        ]


def make_service(
    settings: Settings,
    embedder: FakeEmbedder,
) -> IngestService:
    return IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=MetadataStore(settings.sqlite_path),
        vector_store=VectorStore(settings.chroma_path),
    )


def test_ingest_persists_and_skips_duplicate(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    source = tmp_path / "notes.md"
    source.write_text(
        "# EvidenceLab\n" + "证据优先的检索系统。" * 30,
        encoding="utf-8",
    )
    embedder = FakeEmbedder()
    service = make_service(settings, embedder)

    first = service.ingest_path(source)
    second = service.ingest_path(source)

    assert first.status == "ok"
    assert first.documents == 1
    assert first.chunks == service.metadata_store.count_chunks()
    assert first.chunks == service.vector_store.count()
    assert second.status == "skipped"
    assert second.skipped == 1
    assert len(embedder.calls) == 1


def test_ingest_persists_across_service_instances(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    source = tmp_path / "notes.txt"
    source.write_text("持久化证据。" * 40, encoding="utf-8")
    first_embedder = FakeEmbedder()
    make_service(settings, first_embedder).ingest_path(source)

    second_embedder = FakeEmbedder()
    response = make_service(settings, second_embedder).ingest_path(source)

    assert response.status == "skipped"
    assert second_embedder.calls == []
