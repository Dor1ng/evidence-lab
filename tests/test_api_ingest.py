from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.support import FixedEmbedder
from tests.support import chunk_settings as make_settings

pytestmark = pytest.mark.integration


def test_ingest_endpoint_is_idempotent(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings, embedder=FixedEmbedder())
    content = (
        "# EvidenceLab\n"
        "每条回答都带真实 Chunk 引用，并保存完整 RetrievalTrace。"
    )

    with TestClient(app) as client:
        first = client.post(
            "/api/v1/ingest",
            files={"file": ("guide.md", content.encode("utf-8"), "text/markdown")},
        )
        second = client.post(
            "/api/v1/ingest",
            files={"file": ("guide.md", content.encode("utf-8"), "text/markdown")},
        )

    assert first.status_code == 200
    assert first.json()["status"] == "ok"
    assert first.json()["documents"] == 1
    assert first.json()["chunks"] == 1

    assert second.status_code == 200
    assert second.json()["status"] == "skipped"
    assert second.json()["skipped"] == 1


def test_ingest_endpoint_rejects_unsupported_file(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path), embedder=FixedEmbedder())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("guide.xyz", b"unknown format", "application/octet-stream")},
        )

    assert response.status_code == 400
    assert "unsupported document extension" in response.json()["detail"]


def test_ingest_endpoint_rejects_corrupt_pdf(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path), embedder=FixedEmbedder())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest",
            files={"file": ("guide.pdf", b"not a PDF", "application/pdf")},
        )

    assert response.status_code == 400
    detail = response.json()["detail"].lower()
    assert "pdf" in detail
    assert "unsupported document extension" not in detail


def test_ingest_preserves_relative_path_and_lists_knowledge_base(
    tmp_path: Path,
) -> None:
    app = create_app(make_settings(tmp_path), embedder=FixedEmbedder())
    content = "# RAG\n检索结果必须附带真实引用。"

    with TestClient(app) as client:
        ingested = client.post(
            "/api/v1/ingest",
            data={"collection": "team-docs"},
            files={
                "file": (
                    "guides/rag.md",
                    content.encode("utf-8"),
                    "text/markdown",
                )
            },
        )
        listed = client.get("/api/v1/knowledge-bases")
        preview = client.get(
            "/api/v1/knowledge-bases/team-docs/preview"
        )

    assert ingested.status_code == 200
    assert ingested.json()["collection"] == "team-docs"
    assert listed.status_code == 200
    summaries = {
        item["collection"]: item
        for item in listed.json()["knowledge_bases"]
    }
    assert summaries["team-docs"]["document_count"] == 1
    assert summaries["team-docs"]["chunk_count"] == 1
    assert preview.status_code == 200
    assert preview.json()["documents"][0]["source"] == "guides/rag.md"
    assert preview.json()["documents"][0]["chunks"][0]["text"].startswith(
        "# RAG"
    )


@pytest.mark.parametrize(
    ("filename", "collection", "message"),
    [
        ("guide.md", "../default", "collection name"),
        ("../guide.md", "default", "uploaded path"),
    ],
)
def test_ingest_endpoint_rejects_unsafe_paths_and_collections(
    tmp_path: Path,
    filename: str,
    collection: str,
    message: str,
) -> None:
    app = create_app(make_settings(tmp_path), embedder=FixedEmbedder())

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest",
            data={"collection": collection},
            files={
                "file": (
                    filename,
                    b"# Guide\ncontent",
                    "text/markdown",
                )
            },
        )

    assert response.status_code == 400
    assert message in response.json()["detail"]
