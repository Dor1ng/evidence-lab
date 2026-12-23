"""Service that coordinates loading, chunking, embedding, and persistence.

Task 05 turns ingestion into a staged version switch:

1. Load + chunk + embed the new content without touching the active version.
2. Persist global document/chunk/content rows and stage Chroma vectors with
   ``active=False``.
3. Atomically switch the SQLite active-version pointer, collection/chunk
   mapping and FTS table.
4. Flip Chroma's active metadata; if this or the SQLite switch fails, restore
   the previous version and clean up the staging rows.

SQLite and Chroma have no shared transaction.  SQLite's collection mapping is
the retrieval authority; Chroma active metadata is a fast prefilter.  This
makes compensation deterministic and keeps stale vectors out of answers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.chunker import ChunkingError, chunk_document
from app.config import Settings
from app.embedder import Embedder
from app.loader import DocumentLoadError, load_document
from app.metadata_store import MetadataStore
from app.models import Chunk, Document, IngestResponse
from app.vector_store import VectorStore


class IngestError(RuntimeError):
    """Raised when a document version cannot be committed safely."""


@dataclass(frozen=True, slots=True)
class _StagedVersion:
    document: Document
    chunks: list[Chunk]
    text: str
    logical_path: str
    collection: str
    document_id: str


class IngestService:
    """Ingest one local document into the metadata and vector stores."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedder: Embedder,
        metadata_store: MetadataStore,
        vector_store: VectorStore,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.metadata_store = metadata_store
        self.vector_store = vector_store

    def ingest_path(
        self,
        path: str | Path,
        *,
        source_root: str | Path | None = None,
    ) -> IngestResponse:
        """Ingest/update one document idempotently with version switching."""
        loaded = load_document(
            path,
            source_root=source_root,
            max_bytes=self.settings.max_upload_bytes,
            max_pdf_pages=self.settings.pdf_max_pages,
            timeout_seconds=self.settings.document_processing_timeout_seconds,
        )
        chunked = chunk_document(
            loaded.document,
            loaded.text,
            chunk_size_chars=self.settings.chunk_size_chars,
            chunk_overlap_chars=self.settings.chunk_overlap_chars,
        )
        collection = self.vector_store.collection_name
        self.metadata_store.require_available(collection)
        self.metadata_store.ensure_collection(collection)
        logical_path = _normalize_logical_path(chunked.document.source)
        new_document = chunked.document
        new_chunks = chunked.chunks
        previous = self.metadata_store.get_active_document_by_path(
            collection,
            logical_path,
        )

        if previous is not None:
            previous_document: Document = previous["document"]
            if previous_document.sha256 == new_document.sha256:
                # Use the persisted chunk boundaries even if settings changed.
                ids = self.metadata_store.list_chunks_for_collection_document(
                    collection, previous_document.document_id, active_only=True,
                )
                missing = self.vector_store.missing_chunk_ids(ids)
                if missing:
                    chunks = [
                        chunk for chunk in self.metadata_store.list_chunks(previous_document.document_id)
                        if chunk.chunk_id in missing
                    ]
                    embeddings = self.embedder.embed_documents([chunk.text for chunk in chunks])
                    self.vector_store.upsert_chunks(previous_document, chunks, embeddings)
                    if not self.vector_store.contains_chunk_ids(ids):
                        raise IngestError("vector repair incomplete")
                    return IngestResponse(
                        status="repaired", collection=collection, chunks=len(chunks),
                        document_id=previous_document.document_id, logical_path=logical_path,
                        version=previous["version"], message="restored missing vectors",
                    )
                return IngestResponse(
                    status="skipped",
                    collection=collection,
                    documents=0,
                    chunks=0,
                    skipped=1,
                    document_id=previous_document.document_id,
                    logical_path=logical_path,
                    version=previous["version"],
                    previous_document_id=previous_document.document_id,
                    message="same content already active",
                )

        same_document = self.metadata_store.get_collection_document(
            collection,
            new_document.document_id,
        )
        if same_document is not None and (
            previous is None
            or same_document["logical_path"] != logical_path
        ):
            # Identical content under another path in the same collection
            # would share chunk IDs and create an ambiguous active mapping.
            return IngestResponse(
                status="skipped",
                collection=collection,
                documents=0,
                chunks=0,
                skipped=1,
                document_id=new_document.document_id,
                logical_path=logical_path,
                version=same_document["version"],
                previous_document_id=previous["document"].document_id
                if previous is not None
                else None,
                message=(
                    "identical content already exists in this collection at "
                    f"{same_document['logical_path']}"
                ),
            )

        staged = _StagedVersion(
            document=new_document,
            chunks=new_chunks,
            text=loaded.text,
            logical_path=logical_path,
            collection=collection,
            document_id=new_document.document_id,
        )
        previous_document_id = (
            previous["document"].document_id if previous is not None else None
        )
        previous_chunk_ids = (
            self.metadata_store.list_chunks_for_collection_document(
                collection,
                previous_document_id,
            )
            if previous_document_id is not None
            else []
        )

        return self._commit_staged(
            staged,
            previous_document_id=previous_document_id,
            previous_chunk_ids=previous_chunk_ids,
            previous_version=previous["version"] if previous else None,
        )

    def _commit_staged(
        self,
        staged: _StagedVersion,
        *,
        previous_document_id: str | None,
        previous_chunk_ids: list[str],
        previous_version: int | None,
    ) -> IngestResponse:
        new_chunk_ids = [chunk.chunk_id for chunk in staged.chunks]
        embeddings: list[list[float]] = []
        if staged.chunks:
            embeddings = self.embedder.embed_documents(
                [chunk.text for chunk in staged.chunks]
            )
            if len(embeddings) != len(staged.chunks):
                raise ValueError(
                    "embedding count must match the number of chunks"
                )

        # Persist global rows and full text.  They are not visible to
        # retrieval until the mapping/FTS switch below succeeds.
        self.metadata_store.save_document_and_chunks(
            staged.document,
            staged.chunks,
        )
        self.metadata_store.save_document_content(
            staged.document.document_id,
            staged.text,
            metadata={
                "loader": staged.document.metadata.get("loader"),
                "source": staged.document.source,
            },
        )

        try:
            if staged.chunks:
                self.vector_store.upsert_chunks(
                    staged.document,
                    staged.chunks,
                    embeddings,
                    active=False,
                )
        except Exception:
            self._cleanup_unreferenced(staged.document.document_id)
            raise

        try:
            version = self.metadata_store.activate_document_version(
                staged.collection,
                staged.logical_path,
                staged.document.document_id,
                staged.chunks,
            )
        except Exception:
            self._discard_vector_staging(staged, new_chunk_ids)
            self._cleanup_unreferenced(staged.document.document_id)
            raise

        try:
            if previous_chunk_ids:
                self.vector_store.set_active(
                    previous_chunk_ids,
                    active=False,
                )
            if new_chunk_ids:
                self.vector_store.set_active(new_chunk_ids, active=True)
        except Exception as exc:
            compensation_error: Exception | None = None
            try:
                self.metadata_store.rollback_document_version(
                    staged.collection,
                    staged.logical_path,
                    previous_document_id=previous_document_id,
                    new_document_id=staged.document.document_id,
                )
            except Exception as rollback_exc:  # pragma: no cover - defensive
                compensation_error = rollback_exc
            try:
                if previous_chunk_ids:
                    self.vector_store.set_active(
                        previous_chunk_ids,
                        active=True,
                    )
                if new_chunk_ids:
                    self.vector_store.set_active(new_chunk_ids, active=False)
                    self.vector_store.delete_chunk_ids(new_chunk_ids)
            except Exception as chroma_exc:  # pragma: no cover - defensive
                compensation_error = compensation_error or chroma_exc
            self._cleanup_unreferenced(staged.document.document_id)
            message = (
                "failed to switch Chroma active version and compensate: "
                f"{compensation_error}"
                if compensation_error is not None
                else f"failed to switch Chroma active version: {exc}"
            )
            raise IngestError(message) from exc

        return IngestResponse(
            status="updated" if previous_document_id else "ok",
            collection=staged.collection,
            documents=1,
            chunks=len(staged.chunks),
            skipped=0,
            document_id=staged.document.document_id,
            logical_path=staged.logical_path,
            version=version,
            previous_document_id=previous_document_id,
            message=(
                f"replaced version {previous_version}"
                if previous_document_id and previous_version is not None
                else None
            ),
        )

    def _discard_vector_staging(
        self,
        staged: _StagedVersion,
        new_chunk_ids: list[str],
    ) -> None:
        """Best-effort removal of inactive vectors after an SQLite failure."""
        if not new_chunk_ids:
            return
        try:
            self.vector_store.delete_chunk_ids(new_chunk_ids)
        except Exception:
            # Vectors were staged with active=False; SQLite mapping never
            # activated them, so they cannot enter retrieval.  The integrity
            # checker reports them for later cleanup.
            pass

    def _cleanup_unreferenced(self, document_id: str) -> None:
        try:
            self.metadata_store.delete_document_if_unreferenced(document_id)
        except Exception:
            pass


def _normalize_logical_path(source: str) -> str:
    normalized = source.replace("\\", "/").strip()
    if not normalized:
        raise ValueError("document source must not be empty")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"invalid logical document path: {source!r}")
    return "/".join(parts)


__all__ = [
    "ChunkingError",
    "DocumentLoadError",
    "IngestError",
    "IngestService",
]
