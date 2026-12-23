from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import threading
import time

import pytest

from app.config import Settings
from app.import_jobs import ImportJobError, ImportJobService
from app.metadata_store import MetadataStore

pytestmark = pytest.mark.integration


class FakeEmbedder:
    def __init__(
        self,
        *,
        fail_on: str | None = None,
        fail_times: int = 1,
        gate: threading.Event | None = None,
    ) -> None:
        self.document_calls: list[list[str]] = []
        self.fail_on = fail_on
        self.fail_times = fail_times
        self.failures = 0
        self.gate = gate
        self.started = threading.Event()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        if self.gate is not None:
            self.started.set()
            self.gate.wait(timeout=10)
        if self.fail_on is not None and self.failures < self.fail_times:
            if any(self.fail_on in text for text in texts):
                self.failures += 1
                raise RuntimeError("injected embedding failure")
        return [[1.0, 0.0, 0.0] for _ in texts]


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "metadata.db",
        chroma_path=tmp_path / "data" / "chroma",
        corpus_path=tmp_path / "data" / "corpus",
        import_staging_dir=tmp_path / "data" / "staging",
        chunk_size_chars=100,
        chunk_overlap_chars=20,
        retrieval_index_mode="auto",
        rerank_mode="linear",
        top_k=5,
        context_k=3,
    )


def make_service(
    tmp_path: Path,
    *,
    embedder: FakeEmbedder | None = None,
) -> ImportJobService:
    settings = make_settings(tmp_path)
    settings.ensure_directories()
    store = MetadataStore(settings.sqlite_path)
    return ImportJobService(
        settings=settings,
        metadata_store=store,
        embedder=embedder or FakeEmbedder(),
        vector_stores={},
    )


def test_import_job_records_success_skip_failure_and_retry(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    job = service.submit(
        "kb-jobs",
        [
            ("guides/a.md", "# A\nalpha content".encode("utf-8")),
            ("bad.xyz", b"unsupported"),
        ],
    )
    final = service.wait(job.job_id, timeout=20)

    assert final.status == "partial"
    assert final.total_files == 2
    assert final.processed_files == 2
    assert final.succeeded == 1
    assert final.skipped == 0
    assert final.failed == 1
    statuses = {item.relative_path: item for item in final.files}
    assert statuses["guides/a.md"].status == "ok"
    assert statuses["guides/a.md"].document_id
    assert statuses["bad.xyz"].status == "failed"
    assert "unsupported" in (statuses["bad.xyz"].message or "")

    retry = service.retry(job.job_id)
    assert retry.retry_of == job.job_id
    assert retry.total_files == 1
    assert retry.files[0].relative_path == "bad.xyz"
    retried = service.wait(retry.job_id, timeout=20)
    assert retried.status == "failed"
    assert retried.failed == 1


def test_failed_file_retry_succeeds_without_reupload(tmp_path: Path) -> None:
    embedder = FakeEmbedder(fail_on="retryme", fail_times=1)
    service = make_service(tmp_path, embedder=embedder)
    job = service.submit(
        "kb-retry",
        [("doc.md", "# Doc\nretryme unique evidence".encode("utf-8"))],
    )
    failed = service.wait(job.job_id, timeout=20)
    assert failed.status == "failed"
    assert failed.files[0].status == "failed"
    assert "injected embedding failure" in (failed.files[0].message or "")

    retry = service.retry(job.job_id)
    completed = service.wait(retry.job_id, timeout=20)
    assert completed.status == "completed"
    assert completed.retry_of == job.job_id
    assert completed.succeeded == 1
    assert completed.files[0].status == "ok"
    assert completed.files[0].document_id

    store = MetadataStore(service.settings.sqlite_path)
    assert store.count_active_documents("kb-retry") == 1
    assert store.fts_search("kb-retry", "retryme", limit=5)


def test_identical_active_submission_is_deduplicated(tmp_path: Path) -> None:
    gate = threading.Event()
    embedder = FakeEmbedder(gate=gate)
    service = make_service(tmp_path, embedder=embedder)
    files = [("a.md", b"# A\nalpha evidence")]
    first = service.submit("kb-dedupe", files)
    assert embedder.started.wait(timeout=10)

    second = service.submit("kb-dedupe", files)
    assert second.job_id == first.job_id
    assert second.deduplicated is True

    gate.set()
    final = service.wait(first.job_id, timeout=20)
    assert final.status == "completed"
    assert final.succeeded == 1
    store = MetadataStore(service.settings.sqlite_path)
    assert store.count_active_chunks("kb-dedupe") == 1
    assert len(embedder.document_calls) == 1


def test_completed_duplicate_submission_skips_without_reembedding(
    tmp_path: Path,
) -> None:
    embedder = FakeEmbedder()
    service = make_service(tmp_path, embedder=embedder)
    files = [("a.md", b"# A\nalpha evidence")]
    first = service.submit("kb-dupe-done", files)
    first_final = service.wait(first.job_id, timeout=20)
    assert first_final.status == "completed"
    calls = len(embedder.document_calls)

    second = service.submit("kb-dupe-done", files)
    assert second.job_id != first.job_id
    second_final = service.wait(second.job_id, timeout=20)
    assert second_final.status == "completed"
    assert second_final.skipped == 1
    assert second_final.succeeded == 0
    assert len(embedder.document_calls) == calls
    store = MetadataStore(service.settings.sqlite_path)
    assert store.count_active_documents("kb-dupe-done") == 1


def test_recover_interrupted_job_and_resume_queued_job(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    settings = service.settings
    store = MetadataStore(settings.sqlite_path)
    staging = settings.import_staging_dir / "job_crashed_source"
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "crashed.md").write_text("# Crashed\ncrashed evidence", encoding="utf-8")
    store.create_import_job(
        job_id="job_crashed",
        collection="kb-recover",
        relative_paths=["crashed.md"],
        fingerprint="f" * 64,
        staging_dir=str(staging),
    )
    store.update_import_job(
        "job_crashed",
        status="running",
        started_at=datetime.now(UTC).isoformat(),
    )
    store.update_import_job_file(
        "job_crashed",
        "crashed.md",
        status="running",
        attempts=1,
    )

    queued_staging = settings.import_staging_dir / "job_queued_source"
    queued_staging.mkdir(parents=True, exist_ok=True)
    (queued_staging / "queued.md").write_text("# Queued\nqueued evidence", encoding="utf-8")
    store.create_import_job(
        job_id="job_queued",
        collection="kb-recover",
        relative_paths=["queued.md"],
        fingerprint="e" * 64,
        staging_dir=str(queued_staging),
    )

    restarted = make_service(tmp_path)
    recovered = restarted.recover_and_resume()
    assert recovered["interrupted"] == 1
    assert recovered["resumed"] == 1

    crashed = restarted.get("job_crashed")
    assert crashed.status == "interrupted"
    assert crashed.files[0].status == "pending"
    assert crashed.files[0].message == "process restarted"

    queued = restarted.wait("job_queued", timeout=20)
    assert queued.status == "completed"
    assert queued.files[0].status == "ok"

    retry = restarted.retry("job_crashed")
    retried = restarted.wait(retry.job_id, timeout=20)
    assert retried.status == "completed"
    assert retried.retry_of == "job_crashed"
    assert retried.files[0].document_id
    assert MetadataStore(settings.sqlite_path).count_active_documents(
        "kb-recover"
    ) == 2


def test_retry_errors_are_clear(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    with pytest.raises(ImportJobError, match="not found"):
        service.retry("job_missing")
    with pytest.raises(ImportJobError, match="not found"):
        service.get("job_missing")

    job = service.submit("kb-ok", [("ok.md", b"# OK\nok evidence")])
    service.wait(job.job_id, timeout=20)
    with pytest.raises(ImportJobError, match="no failed"):
        service.retry(job.job_id)

    failed_embedder = FakeEmbedder(fail_on="missing", fail_times=5)
    failing = make_service(tmp_path / "missing", embedder=failed_embedder)
    failed_job = failing.submit(
        "kb-missing",
        [("missing.md", b"# Missing\nmissing evidence")],
    )
    failing.wait(failed_job.job_id, timeout=20)
    # Remove staged files to simulate expired staging.
    import shutil

    staging = failing.settings.import_staging_dir / failed_job.job_id
    shutil.rmtree(staging, ignore_errors=True)
    with pytest.raises(ImportJobError, match="staging|re-upload"):
        failing.retry(failed_job.job_id)
