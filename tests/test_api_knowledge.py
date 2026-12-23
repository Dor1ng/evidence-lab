from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from fastapi.testclient import TestClient

from app.llm import LLMCompletion
from app.main import create_app
from tests.document_samples import build_docx, build_pdf
from tests.support import FixedEmbedder
from tests.support import collection_settings as make_settings

pytestmark = pytest.mark.integration


class FixedLLM:
    model_name = "fake-llm"

    def __init__(self, answer: str = "证据结论 [C1]") -> None:
        self.answer = answer
        self.calls = 0

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        self.calls += 1
        payload = {
            "answer": self.answer,
            "claims": [{"text": "证据结论", "citation_ids": ["C1"]}],
        }
        return LLMCompletion(
            content=json.dumps(payload, ensure_ascii=False),
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )


def wait_job(client: TestClient, job_id: str, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        payload = client.get(f"/api/v1/import-jobs/{job_id}").json()
        if payload["status"] in {"completed", "partial", "failed", "interrupted"}:
            return payload
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish")


def test_knowledge_base_and_document_lifecycle_api(tmp_path: Path) -> None:
    llm = FixedLLM("证据结论 [C1]")
    app = create_app(
        make_settings(tmp_path),
        embedder=FixedEmbedder(),
        llm_client=llm,
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/knowledge-bases",
            json={"collection": "kb-api", "description": "api test"},
        )
        assert created.status_code == 201
        duplicate = client.post(
            "/api/v1/knowledge-bases",
            json={"collection": "kb-api"},
        )
        assert duplicate.status_code == 409

        first = client.post(
            "/api/v1/ingest",
            data={"collection": "kb-api"},
            files={
                "file": (
                    "guides/a.md",
                    "# A\n第一版证据内容。".encode("utf-8"),
                    "text/markdown",
                )
            },
        )
        assert first.status_code == 200
        old_document_id = first.json()["document_id"]
        second = client.post(
            "/api/v1/ingest",
            data={"collection": "kb-api"},
            files={
                "file": (
                    "guides/a.md",
                    "# A\n第二版证据内容。".encode("utf-8"),
                    "text/markdown",
                )
            },
        )
        assert second.status_code == 200
        assert second.json()["status"] == "updated"
        assert second.json()["version"] == 2

        listing = client.get(
            "/api/v1/knowledge-bases/kb-api/documents?include_inactive=true"
        ).json()
        assert listing["total"] == 2
        assert listing["pages"] == 1
        active = [item for item in listing["documents"] if item["is_active"]]
        inactive = [item for item in listing["documents"] if not item["is_active"]]
        assert len(active) == 1 and active[0]["version"] == 2
        assert len(inactive) == 1 and inactive[0]["document_id"] == old_document_id

        detail = client.get(
            f"/api/v1/knowledge-bases/kb-api/documents/{active[0]['document_id']}"
        )
        assert detail.status_code == 200
        detail_payload = detail.json()
        assert "第二版证据内容" in detail_payload["content"]
        chunk = detail_payload["chunks"][0]
        located = client.get(
            f"/api/v1/knowledge-bases/kb-api/chunks/{chunk['chunk_id']}/locate"
        )
        assert located.status_code == 200
        assert located.json()["content"] == detail_payload["content"]
        assert located.json()["chunk"]["chunk_id"] == chunk["chunk_id"]

        answer = client.post(
            "/api/v1/answer",
            json={"query": "第二版证据内容", "collection": "kb-api", "top_k": 5},
        )
        assert answer.status_code == 200
        answer_payload = answer.json()
        assert answer_payload["citations"]
        trace_id = answer_payload["trace_id"]
        assert client.get(f"/api/v1/traces/{trace_id}").status_code == 200

        reindex = client.post(
            f"/api/v1/knowledge-bases/kb-api/documents/{active[0]['document_id']}/reindex"
        )
        assert reindex.status_code == 200
        assert reindex.json()["status"] == "ok"

        restore = client.post(
            f"/api/v1/knowledge-bases/kb-api/documents/{old_document_id}/restore"
        )
        assert restore.status_code == 200
        restored = restore.json()
        assert restored["document"]["document_id"] == old_document_id
        assert restored["document"]["is_active"] is True
        assert restored["document"]["version"] == 1
        assert len(restored["versions"]) == 2
        active_after_restore = [
            item for item in restored["versions"] if item["is_active"]
        ]
        assert [item["document_id"] for item in active_after_restore] == [
            old_document_id
        ]

        no_confirm = client.delete(
            f"/api/v1/knowledge-bases/kb-api/documents/{active[0]['document_id']}"
        )
        assert no_confirm.status_code == 400
        deleted = client.delete(
            f"/api/v1/knowledge-bases/kb-api/documents/{active[0]['document_id']}?confirm=true"
        )
        assert deleted.status_code == 200
        assert deleted.json()["versions_removed"] == 2
        assert deleted.json()["traces_preserved"] is True
        assert client.get(f"/api/v1/traces/{trace_id}").status_code == 200
        assert client.get(
            "/api/v1/knowledge-bases/kb-api/documents"
        ).json()["total"] == 0
        assert client.get(
            f"/api/v1/knowledge-bases/kb-api/chunks/{chunk['chunk_id']}/locate"
        ).status_code == 404

        default_delete = client.delete(
            "/api/v1/knowledge-bases/default?confirm=true"
        )
        assert default_delete.status_code == 400
        deleted_kb = client.delete(
            "/api/v1/knowledge-bases/kb-api?confirm=true"
        )
        assert deleted_kb.status_code == 200
        assert deleted_kb.json()["traces_preserved"] is True
        assert client.get(f"/api/v1/traces/{trace_id}").status_code == 200


def test_import_jobs_api_progress_retry_and_list(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path), embedder=FixedEmbedder())
    with TestClient(app) as client:
        client.post("/api/v1/knowledge-bases", json={"collection": "kb-jobs"})
        submitted = client.post(
            "/api/v1/knowledge-bases/kb-jobs/import-jobs",
            files=[
                ("files", ("dir/a.md", "# A\nalpha".encode("utf-8"), "text/markdown")),
                ("files", ("dir/bad.xyz", b"bad", "application/octet-stream")),
            ],
        )
        assert submitted.status_code == 202
        job_id = submitted.json()["job_id"]
        final = wait_job(client, job_id)
        assert final["status"] == "partial"
        assert final["succeeded"] == 1
        assert final["failed"] == 1
        statuses = {item["relative_path"]: item["status"] for item in final["files"]}
        assert statuses == {"dir/a.md": "ok", "dir/bad.xyz": "failed"}

        retry = client.post(f"/api/v1/import-jobs/{job_id}/retry")
        assert retry.status_code == 202
        retried = wait_job(client, retry.json()["job_id"])
        assert retried["retry_of"] == job_id
        assert retried["status"] == "failed"

        jobs = client.get("/api/v1/knowledge-bases/kb-jobs/import-jobs").json()
        assert {item["job_id"] for item in jobs["jobs"]} >= {
            job_id,
            retry.json()["job_id"],
        }
        documents = client.get(
            "/api/v1/knowledge-bases/kb-jobs/documents"
        ).json()
        assert documents["total"] == 1

        missing = client.get("/api/v1/import-jobs/job_missing")
        assert missing.status_code == 404
        missing_retry = client.post("/api/v1/import-jobs/job_missing/retry")
        assert missing_retry.status_code == 404


def test_pdf_docx_upload_ocr_and_limits(tmp_path: Path) -> None:
    app = create_app(
        make_settings(tmp_path, max_upload_bytes=50_000),
        embedder=FixedEmbedder(),
    )
    pdf = build_pdf(
        [
            "EvidenceLab PDF page one. " + "alpha " * 20,
            "EvidenceLab PDF page two. " + "beta " * 20,
        ],
        title="PDF Evidence",
    )
    docx = build_docx(
        [
            ("DOCX 文档标题", "Heading 1"),
            ("第一段说明检索与证据。", None),
            ("第二段说明引用与追溯，独特词蓝鲸。", None),
        ]
    )
    with TestClient(app) as client:
        pdf_response = client.post(
            "/api/v1/ingest",
            data={"collection": "kb-formats"},
            files={"file": ("evidence.pdf", pdf, "application/pdf")},
        )
        assert pdf_response.status_code == 200, pdf_response.text
        docx_response = client.post(
            "/api/v1/ingest",
            data={"collection": "kb-formats"},
            files={
                "file": (
                    "evidence.docx",
                    docx,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert docx_response.status_code == 200, docx_response.text

        documents = client.get(
            "/api/v1/knowledge-bases/kb-formats/documents"
        ).json()["documents"]
        by_source = {item["source"]: item for item in documents}
        assert set(by_source) == {"evidence.pdf", "evidence.docx"}
        pdf_detail = client.get(
            f"/api/v1/knowledge-bases/kb-formats/documents/{by_source['evidence.pdf']['document_id']}"
        ).json()
        pdf_chunk = next(
            chunk for chunk in pdf_detail["chunks"] if "beta" in chunk["text"]
        )
        assert pdf_chunk["provenance"]["kind"] == "pdf_pages"
        assert 2 in pdf_chunk["provenance"]["pages"]
        pdf_locate = client.get(
            f"/api/v1/knowledge-bases/kb-formats/chunks/{pdf_chunk['chunk_id']}/locate"
        ).json()
        assert pdf_locate["location"]["kind"] == "pdf_pages"
        assert 2 in pdf_locate["location"]["pages"]

        docx_detail = client.get(
            f"/api/v1/knowledge-bases/kb-formats/documents/{by_source['evidence.docx']['document_id']}"
        ).json()
        docx_chunk = next(
            chunk for chunk in docx_detail["chunks"] if "蓝鲸" in chunk["text"]
        )
        assert docx_chunk["provenance"]["kind"] == "docx_paragraphs"
        docx_locate = client.get(
            f"/api/v1/knowledge-bases/kb-formats/chunks/{docx_chunk['chunk_id']}/locate"
        ).json()
        assert docx_locate["location"]["kind"] == "docx_paragraphs"

        # A scanned/blank PDF reports OCR guidance, not a generic failure.
        scanned = build_pdf([None])
        ocr = client.post(
            "/api/v1/ingest",
            data={"collection": "kb-formats"},
            files={"file": ("scan.pdf", scanned, "application/pdf")},
        )
        assert ocr.status_code == 400
        assert "OCR" in ocr.json()["detail"]
        corrupt = client.post(
            "/api/v1/ingest",
            data={"collection": "kb-formats"},
            files={"file": ("broken.pdf", b"not a pdf", "application/pdf")},
        )
        assert corrupt.status_code == 400
        too_large = client.post(
            "/api/v1/ingest",
            data={"collection": "kb-formats"},
            files={
                "file": (
                    "large.txt",
                    b"x" * 60_000,
                    "text/plain",
                )
            },
        )
        assert too_large.status_code == 413


def test_pending_deletion_rejects_queries_and_background_import(tmp_path):
    llm = FixedLLM()
    app = create_app(make_settings(tmp_path), embedder=FixedEmbedder(), llm_client=llm)
    with TestClient(app) as client:
        app.state.metadata_store.mark_deleting("kb-api")
        for endpoint in ("retrieve", "answer"):
            response = client.post(
                f"/api/v1/{endpoint}", json={"collection": "kb-api", "query": "oldword"},
            )
            assert response.status_code == 409
        response = client.post(
            "/api/v1/knowledge-bases/kb-api/import-jobs",
            files={"files": ("test.txt", b"new content", "text/plain")},
        )
        assert response.status_code == 409
        assert llm.calls == 0
