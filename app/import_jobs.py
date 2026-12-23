"""Background, resumable, deduplicated directory import jobs (task 05)."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
from threading import Lock
from typing import Any
from uuid import uuid4

from app.config import Settings
from app.embedder import Embedder
from app.ingestion import IngestService
from app.metadata_store import MetadataStore
from app.models import (
    ImportJobFileStatus,
    ImportJobListResponse,
    ImportJobSummary,
)
from app.paths import safe_relative_path
from app.vector_store import VectorStore


class ImportJobError(ValueError):
    """Raised for invalid or non-retryable import job requests."""


class ImportJobService:
    """Persist job state in SQLite and process files on bounded workers."""

    def __init__(
        self,
        *,
        settings: Settings,
        metadata_store: MetadataStore,
        embedder: Embedder | None = None,
        vector_stores: dict[str, VectorStore] | None = None,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self.settings = settings
        self.metadata_store = metadata_store
        self._embedder = embedder
        self._vector_stores = vector_stores if vector_stores is not None else {}
        self._owns_executor = executor is None
        self._executor = executor or ThreadPoolExecutor(
            max_workers=settings.import_job_workers,
            thread_name_prefix="evidence-import",
        )
        self._submission_lock = Lock()
        self._futures: dict[str, Future[Any]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit(
        self,
        collection: str,
        files: list[tuple[str, bytes]],
    ) -> ImportJobSummary:
        """Stage and enqueue a batch; identical active submissions dedupe."""
        if not files:
            raise ImportJobError("at least one file is required")
        normalized: list[tuple[str, bytes]] = []
        seen_paths: set[str] = set()
        for filename, content in files:
            relative = safe_relative_path(filename)
            relative_text = relative.as_posix()
            if relative_text in seen_paths:
                raise ImportJobError(
                    f"duplicate path in import request: {relative_text}"
                )
            seen_paths.add(relative_text)
            if len(content) > self.settings.max_upload_bytes:
                raise ImportJobError(
                    f"file exceeds max_upload_bytes: {relative_text}"
                )
            normalized.append((relative_text, bytes(content)))
        normalized.sort(key=lambda item: item[0])
        fingerprint = _fingerprint(collection, normalized)
        with self._submission_lock:
            existing = self.metadata_store.find_active_import_job(
                collection,
                fingerprint,
            )
            if existing is not None:
                return self._summary(existing, deduplicated=True)
            self._ensure_collection_ready(collection)
            job_id = f"job_{uuid4().hex}"
            staging_dir = self.settings.import_staging_dir / job_id
            staging_dir.mkdir(parents=True, exist_ok=False)
            try:
                for relative_text, content in normalized:
                    target = staging_dir / relative_text
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
                self.metadata_store.create_import_job(
                    job_id=job_id,
                    collection=collection,
                    relative_paths=[path for path, _ in normalized],
                    fingerprint=fingerprint,
                    staging_dir=str(staging_dir),
                )
            except Exception:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise
            self._submit_job(job_id)
            job = self.metadata_store.get_import_job(job_id)
            if job is None:  # pragma: no cover - defensive
                raise ImportJobError(f"job disappeared after creation: {job_id}")
            return self._summary(job)

    def retry(self, job_id: str) -> ImportJobSummary:
        """Create a new job containing only failed/pending files of one job."""
        job = self.metadata_store.get_import_job(job_id)
        if job is None:
            raise ImportJobError(f"import job not found: {job_id}")
        self.metadata_store.require_available(job["collection"])
        stale = [
            item
            for item in job["files"]
            if item["status"] in {"failed", "pending", "running"}
        ]
        if not stale:
            raise ImportJobError("job has no failed or pending files to retry")
        old_staging = Path(str(job.get("staging_dir") or ""))
        if not old_staging.is_dir():
            raise ImportJobError(
                "staging files for this job are no longer available; "
                "re-upload the files"
            )
        with self._submission_lock:
            new_job_id = f"job_{uuid4().hex}"
            new_staging = self.settings.import_staging_dir / new_job_id
            new_staging.mkdir(parents=True, exist_ok=False)
            paths: list[str] = []
            try:
                for item in stale:
                    relative = str(item["relative_path"])
                    source = old_staging / relative
                    if not source.is_file():
                        raise ImportJobError(
                            f"staged file missing for retry: {relative}"
                        )
                    target = new_staging / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                    paths.append(relative)
                self.metadata_store.create_import_job(
                    job_id=new_job_id,
                    collection=str(job["collection"]),
                    relative_paths=paths,
                    fingerprint=str(job.get("fingerprint") or ""),
                    staging_dir=str(new_staging),
                    retry_of=job_id,
                )
            except Exception:
                shutil.rmtree(new_staging, ignore_errors=True)
                raise
            self._submit_job(new_job_id)
            new_job = self.metadata_store.get_import_job(new_job_id)
            if new_job is None:  # pragma: no cover - defensive
                raise ImportJobError(
                    f"retry job disappeared after creation: {new_job_id}"
                )
            return self._summary(new_job)

    def get(self, job_id: str) -> ImportJobSummary:
        job = self.metadata_store.get_import_job(job_id)
        if job is None:
            raise ImportJobError(f"import job not found: {job_id}")
        return self._summary(job)

    def list(
        self,
        *,
        collection: str | None = None,
        limit: int = 20,
    ) -> ImportJobListResponse:
        rows = self.metadata_store.list_import_jobs(
            collection=collection,
            limit=limit,
        )
        jobs: list[ImportJobSummary] = []
        for row in rows:
            full = self.metadata_store.get_import_job(str(row["job_id"]))
            if full is not None:
                jobs.append(self._summary(full))
        return ImportJobListResponse(jobs=jobs)

    def recover_and_resume(self) -> dict[str, int]:
        """Recover interrupted jobs and resume queued jobs after a restart."""
        interrupted = self.metadata_store.recover_interrupted_import_jobs()
        queued = [
            row
            for row in self.metadata_store.list_import_jobs(limit=500)
            if row["status"] == "queued"
        ]
        resumed = 0
        for row in queued:
            job_id = str(row["job_id"])
            with self._submission_lock:
                if job_id in self._futures and not self._futures[job_id].done():
                    continue
                self._submit_job(job_id)
                resumed += 1
        return {"interrupted": interrupted, "resumed": resumed}

    def wait(self, job_id: str, timeout: float = 60.0) -> ImportJobSummary:
        """Wait for a submitted job; useful for tests and CLI-like callers."""
        future = self._futures.get(job_id)
        if future is not None:
            try:
                future.result(timeout=timeout)
            except TimeoutError:
                pass
            except Exception:
                pass
        return self.get(job_id)

    def shutdown(self) -> None:
        if self._owns_executor:
            self._executor.shutdown(wait=False, cancel_futures=False)

    # ------------------------------------------------------------------
    # Internal execution
    # ------------------------------------------------------------------

    def _submit_job(self, job_id: str) -> None:
        future = self._executor.submit(self._run_job, job_id)
        self._futures[job_id] = future

    def _run_job(self, job_id: str) -> None:
        job = self.metadata_store.get_import_job(job_id)
        if job is None:
            return
        started_at = datetime.now(UTC).isoformat()
        self.metadata_store.update_import_job(
            job_id,
            status="running",
            started_at=started_at,
        )
        staging = Path(str(job.get("staging_dir") or ""))
        collection = str(job["collection"])
        try:
            ingest = self._build_ingest_service(collection)
        except Exception as exc:
            self.metadata_store.update_import_job(
                job_id,
                status="failed",
                error=f"service initialization failed: {exc}"[:500],
                completed_at=datetime.now(UTC).isoformat(),
            )
            for item in job["files"]:
                self.metadata_store.update_import_job_file(
                    job_id,
                    str(item["relative_path"]),
                    status="failed",
                    message=f"service initialization failed: {exc}"[:500],
                    attempts=int(item.get("attempts") or 0),
                )
            return

        for item in job["files"]:
            relative = str(item["relative_path"])
            attempts = int(item.get("attempts") or 0) + 1
            self.metadata_store.update_import_job_file(
                job_id,
                relative,
                status="running",
                attempts=attempts,
            )
            file_path = staging / relative
            try:
                if not file_path.is_file():
                    raise ImportJobError("staged file is missing")
                response = ingest.ingest_path(
                    file_path,
                    source_root=staging,
                )
                status = "skipped" if response.status == "skipped" else "ok"
                message = response.message or response.status
                self.metadata_store.update_import_job_file(
                    job_id,
                    relative,
                    status=status,
                    message=message,
                    document_id=response.document_id,
                    chunks=response.chunks,
                    attempts=attempts,
                )
            except Exception as exc:
                self.metadata_store.update_import_job_file(
                    job_id,
                    relative,
                    status="failed",
                    message=str(exc)[:500],
                    attempts=attempts,
                )
        final = self.metadata_store.get_import_job(job_id)
        if final is None:  # pragma: no cover - defensive
            return
        failed = int(final["failed"])
        processed = int(final["processed_files"])
        if failed == 0:
            status = "completed"
        elif processed == failed:
            status = "failed"
        else:
            status = "partial"
        error = None
        if failed:
            failed_paths = [
                str(item["relative_path"])
                for item in final["files"]
                if item["status"] == "failed"
            ]
            error = f"{failed} file(s) failed: {', '.join(failed_paths[:5])}"
        self.metadata_store.update_import_job(
            job_id,
            status=status,
            error=error,
            completed_at=datetime.now(UTC).isoformat(),
        )

    def _ensure_collection_ready(self, collection: str) -> None:
        from app.knowledge_bases import validate_collection_name

        collection = validate_collection_name(collection)
        self.metadata_store.require_available(collection)
        if self.metadata_store.has_collection(collection):
            if not self.metadata_store.fts_table_exists(collection):
                self.metadata_store.rebuild_fts(collection)
            return
        vector_store = self._resolve_vector_store(collection)
        if vector_store.count() > 0:
            raise ImportJobError(
                f"collection {collection!r} has unmigrated vectors; run the "
                "migration tool before importing"
            )
        self.metadata_store.ensure_collection(collection)
        self.metadata_store.rebuild_fts(collection)

    def _build_ingest_service(self, collection: str) -> IngestService:
        return IngestService(
            settings=self.settings,
            embedder=self._resolve_embedder(),
            metadata_store=self.metadata_store,
            vector_store=self._resolve_vector_store(collection),
        )

    def _resolve_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(
                self.settings.embedding_model,
                local_files_only=self.settings.embedding_local_files_only,
            )
        return self._embedder

    def _resolve_vector_store(self, collection: str) -> VectorStore:
        if collection not in self._vector_stores:
            self._vector_stores[collection] = VectorStore(
                self.settings.chroma_path,
                collection_name=collection,
            )
        return self._vector_stores[collection]

    def _summary(
        self,
        job: dict[str, Any],
        *,
        deduplicated: bool = False,
    ) -> ImportJobSummary:
        files = [
            ImportJobFileStatus(
                relative_path=str(item["relative_path"]),
                status=str(item["status"]),
                message=item.get("message"),
                document_id=item.get("document_id"),
                chunks=int(item.get("chunks") or 0),
                attempts=int(item.get("attempts") or 0),
                updated_at=item.get("updated_at"),
            )
            for item in job.get("files", [])
        ]
        return ImportJobSummary(
            job_id=str(job["job_id"]),
            collection=str(job["collection"]),
            status=str(job["status"]),
            total_files=int(job.get("total_files") or 0),
            processed_files=int(job.get("processed_files") or 0),
            succeeded=int(job.get("succeeded") or 0),
            skipped=int(job.get("skipped") or 0),
            failed=int(job.get("failed") or 0),
            retry_of=job.get("retry_of"),
            error=job.get("error"),
            files=files,
            created_at=str(job["created_at"]),
            started_at=job.get("started_at"),
            completed_at=job.get("completed_at"),
            deduplicated=deduplicated,
        )


def _fingerprint(
    collection: str,
    files: list[tuple[str, bytes]],
) -> str:
    payload = {
        "collection": collection,
        "files": [
            {
                "path": path,
                "sha256": sha256(content).hexdigest(),
            }
            for path, content in sorted(files, key=lambda item: item[0])
        ],
    }
    return sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
