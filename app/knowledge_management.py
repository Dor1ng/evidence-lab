"""Knowledge-base, document-version and preview operations (task 05)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import Settings
from app.embedder import Embedder
from app.knowledge_bases import validate_collection_name
from app.metadata_store import MetadataStore
from app.migration import reconstruct_text
from app.models import (
    ChunkLocateResponse,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummary,
    KnowledgeBaseChunkPreview,
    ReindexResponse,
)
from app.vector_store import VectorStore, delete_collection_store, list_collection_names


class CollectionExistsError(ValueError):
    """Raised when creating a knowledge base whose name is already in use."""


class DocumentNotFoundError(LookupError):
    """Raised when a document/chunk is not part of the requested collection."""


class RestoreError(RuntimeError):
    """Raised when switching the active document version cannot complete."""


class KnowledgeManagementService:
    """Manage collection lifecycle while preserving global history."""

    def __init__(
        self,
        *,
        settings: Settings,
        metadata_store: MetadataStore,
        vector_stores: dict[str, VectorStore] | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings
        self.metadata_store = metadata_store
        self._vector_stores = vector_stores if vector_stores is not None else {}
        self._embedder: Embedder | None = embedder

    def resolve_vector_store(self, collection: str) -> VectorStore:
        collection = validate_collection_name(collection)
        if collection not in self._vector_stores:
            self._vector_stores[collection] = VectorStore(
                self.settings.chroma_path,
                collection_name=collection,
            )
        return self._vector_stores[collection]

    def resolve_embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(
                self.settings.embedding_model,
                local_files_only=self.settings.embedding_local_files_only,
            )
        return self._embedder

    # ------------------------------------------------------------------
    # Collections
    # ------------------------------------------------------------------

    def list_collection_summaries(self) -> list[dict[str, Any]]:
        """Return registered active counts plus legacy Chroma-only collections."""
        from app.knowledge_bases import list_knowledge_bases

        registered = {
            item["name"]: item
            for item in self.metadata_store.list_collections()
        }
        summaries: dict[str, dict[str, Any]] = {}
        for name, item in registered.items():
            summaries[name] = {
                "collection": name,
                "document_count": item["document_count"],
                "chunk_count": item["chunk_count"],
                "description": item.get("description", ""),
            }
        for legacy in list_knowledge_bases(self.settings.chroma_path):
            if legacy.collection in summaries:
                continue
            summaries[legacy.collection] = {
                "collection": legacy.collection,
                "document_count": legacy.document_count,
                "chunk_count": legacy.chunk_count,
                "description": "",
            }
        if "default" not in summaries:
            summaries["default"] = {
                "collection": "default",
                "document_count": 0,
                "chunk_count": 0,
                "description": "",
            }
        return sorted(
            summaries.values(),
            key=lambda item: (
                item["collection"] != "default",
                item["collection"].casefold(),
            ),
        )

    def create_collection(
        self,
        name: str,
        description: str = "",
    ) -> dict[str, Any]:
        collection = validate_collection_name(name)
        self.metadata_store.require_available(collection)
        if self.metadata_store.has_collection(collection):
            raise CollectionExistsError(
                f"knowledge base already exists: {collection}"
            )
        vector_store = self.resolve_vector_store(collection)
        if vector_store.count() > 0:
            raise CollectionExistsError(
                f"Chroma collection {collection!r} already has vectors but no "
                "SQLite mapping; migrate/backfill it before creating it"
            )
        self.metadata_store.ensure_collection(
            collection,
            description=description,
        )
        # Ensure the FTS table exists even for an empty collection; this makes
        # auto mode treat a newly created KB as mapped.
        self.metadata_store.rebuild_fts(collection)
        return {
            "collection": collection,
            "document_count": 0,
            "chunk_count": 0,
            "description": description,
            "vector_count": vector_store.count(),
        }

    def delete_collection(self, name: str, *, confirm: bool = False) -> dict[str, Any]:
        collection = validate_collection_name(name)
        if not confirm:
            raise ValueError("confirm=true is required to delete a knowledge base")
        if collection == "default":
            raise ValueError("the default knowledge base cannot be deleted")
        # Persist the block before touching Chroma, including for legacy stores.
        # Retrying after a crash is safe even if Chroma is already gone.
        self.metadata_store.mark_deleting(collection)
        try:
            vectors = 0
            deleted_chroma = False
            if collection in list_collection_names(self.settings.chroma_path):
                vectors = self.resolve_vector_store(collection).count()
                deleted_chroma = delete_collection_store(
                    self.settings.chroma_path, collection,
                )
                if not deleted_chroma and collection in list_collection_names(self.settings.chroma_path):
                    raise RuntimeError("Chroma collection deletion did not complete")
            removed = self.metadata_store.delete_collection_mapping(collection, finish_deletion=True)
        except Exception as exc:
            self.metadata_store.mark_deleting(collection, str(exc))
            raise
        finally:
            self._vector_stores.pop(collection, None)
        return {
            "collection": collection,
            "documents_removed": removed["versions_removed"],
            "versions_removed": removed["versions_removed"],
            "chunks_removed": removed["chunks_unbound"],
            "vectors_removed": vectors,
            "chroma_deleted": deleted_chroma,
            "traces_preserved": True,
        }

    # ------------------------------------------------------------------
    # Document listing / detail / locate
    # ------------------------------------------------------------------

    def list_documents(
        self,
        collection: str,
        *,
        page: int = 1,
        page_size: int = 20,
        include_inactive: bool = False,
    ) -> DocumentListResponse:
        collection = validate_collection_name(collection)
        if page < 1:
            raise ValueError("page must be at least 1")
        if page_size < 1 or page_size > 200:
            raise ValueError("page_size must be between 1 and 200")
        mappings = self.metadata_store.list_collection_documents(
            collection,
            include_inactive=include_inactive,
        )
        total = len(mappings)
        pages = (total + page_size - 1) // page_size if total else 0
        start = (page - 1) * page_size
        page_items = mappings[start : start + page_size]
        return DocumentListResponse(
            collection=collection,
            page=page,
            page_size=page_size,
            total=total,
            pages=pages,
            documents=[_summary(item) for item in page_items],
        )

    def get_document(
        self,
        collection: str,
        document_id: str,
    ) -> DocumentDetailResponse:
        collection = validate_collection_name(collection)
        mapping = self.metadata_store.get_collection_document(
            collection,
            document_id,
        )
        if mapping is None:
            raise DocumentNotFoundError(
                f"document {document_id} is not part of {collection}"
            )
        document = mapping["document"]
        chunks = self.metadata_store.list_collection_chunks(
            collection,
            document_id=document_id,
            active_only=False,
        )
        if not chunks:
            chunks = self.metadata_store.list_chunks(document_id)
        content = _content_for(
            self.metadata_store,
            document,
            chunks,
        )
        versions = [
            _summary(item)
            for item in self.metadata_store.list_document_versions(
                collection,
                mapping["logical_path"],
            )
        ]
        return DocumentDetailResponse(
            collection=collection,
            document=_summary(mapping),
            content=content,
            chunks=[_chunk_preview(chunk) for chunk in chunks],
            versions=versions,
        )

    def locate_chunk(
        self,
        collection: str,
        chunk_id: str,
    ) -> ChunkLocateResponse:
        collection = validate_collection_name(collection)
        located = self.metadata_store.get_collection_chunk(
            collection,
            chunk_id,
            active_only=False,
        )
        if located is None:
            raise DocumentNotFoundError(
                f"chunk {chunk_id} is not mapped in {collection}"
            )
        chunk, document, _ = located
        mapping = self.metadata_store.get_collection_document(
            collection,
            document.document_id,
        )
        chunks = self.metadata_store.list_collection_chunks(
            collection,
            document_id=document.document_id,
            active_only=False,
        )
        content = _content_for(self.metadata_store, document, chunks)
        provenance = chunk.provenance or {}
        primary = provenance.get("primary") if isinstance(provenance, dict) else None
        location: dict[str, Any] = {
            "kind": provenance.get("kind", "text") if provenance else "text",
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
        }
        if isinstance(provenance, dict):
            for key in ("pages", "paragraphs"):
                if key in provenance:
                    location[key] = provenance[key]
        if isinstance(primary, dict):
            location.update(
                {
                    key: value
                    for key, value in primary.items()
                    if key in {"kind", "page", "paragraph", "start_char", "end_char", "style"}
                }
            )
            location["start_char"] = chunk.start_char
            location["end_char"] = chunk.end_char
        summary = (
            _summary(mapping)
            if mapping is not None
            else DocumentSummary(
                document_id=document.document_id,
                source=document.source,
                logical_path=document.source,
                title=document.title,
                mime_type=document.mime_type,
                chunk_count=document.chunk_count,
                version=1,
                is_active=True,
                added_at=document.created_at.isoformat(),
                updated_at=document.created_at.isoformat(),
                sha256=document.sha256,
            )
        )
        return ChunkLocateResponse(
            collection=collection,
            document=summary,
            chunk=_chunk_preview(chunk),
            content=content,
            location=location,
        )

    # ------------------------------------------------------------------
    # Deletion / reindex
    # ------------------------------------------------------------------

    def delete_document(
        self,
        collection: str,
        document_id: str,
        *,
        confirm: bool = False,
    ) -> DocumentDeleteResponse:
        collection = validate_collection_name(collection)
        if not confirm:
            raise ValueError("confirm=true is required to delete a document")
        self.metadata_store.require_available(collection)
        removed = self.metadata_store.remove_collection_document(
            collection,
            document_id,
        )
        if removed["versions_removed"] == 0:
            raise DocumentNotFoundError(
                f"document {document_id} is not part of {collection}"
            )
        vectors = 0
        if removed["chunk_ids"]:
            vectors = self.resolve_vector_store(collection).delete_chunk_ids(
                removed["chunk_ids"]
            )
        return DocumentDeleteResponse(
            collection=collection,
            document_id=document_id,
            versions_removed=removed["versions_removed"],
            chunks_unbound=removed["chunks_unbound"],
            vectors_removed=vectors,
            traces_preserved=True,
        )

    def reindex_document(
        self,
        collection: str,
        document_id: str,
    ) -> ReindexResponse:
        collection = validate_collection_name(collection)
        self.metadata_store.require_available(collection)
        mapping = self.metadata_store.get_collection_document(
            collection,
            document_id,
        )
        if mapping is None:
            raise DocumentNotFoundError(
                f"document {document_id} is not part of {collection}"
            )
        if not mapping["is_active"]:
            raise ValueError(
                "only the active document version can be reindexed"
            )
        chunks = self.metadata_store.list_chunks_for_collection_document(
            collection,
            document_id,
            active_only=False,
        )
        chunk_objects = [
            chunk
            for chunk in (
                self.metadata_store.get_chunk(chunk_id)
                for chunk_id in chunks
            )
            if chunk is not None and chunk.document_id == document_id
        ]
        if not chunk_objects:
            return ReindexResponse(
                collection=collection,
                document_id=document_id,
                status="skipped",
                version=mapping["version"],
                chunks=0,
                vectors=0,
                message="document has no chunks",
            )
        document = mapping["document"]
        embeddings = self.resolve_embedder().embed_documents(
            [chunk.text for chunk in chunk_objects]
        )
        if len(embeddings) != len(chunk_objects):
            raise ValueError(
                "embedding count must match the number of chunks"
            )
        vector_store = self.resolve_vector_store(collection)
        # Keep the previous active version until the new vectors are written.
        vector_store.upsert_chunks(
            document,
            chunk_objects,
            embeddings,
            active=True,
        )
        version = self.metadata_store.activate_document_version(
            collection,
            mapping["logical_path"],
            document_id,
            chunk_objects,
            version_number=mapping["version"],
        )
        return ReindexResponse(
            collection=collection,
            document_id=document_id,
            status="ok",
            version=version,
            chunks=len(chunk_objects),
            vectors=len(chunk_objects),
            message="vectors and FTS rebuilt",
        )

    def restore_document_version(
        self,
        collection: str,
        document_id: str,
    ) -> DocumentDetailResponse:
        """Make a retained historical version active again (operator rollback).

        ``document_id`` is the version to restore (usually an inactive one).
        The previous active version becomes inactive but stays queryable via
        document detail/version history; FTS and Chroma active flags switch in
        the same order as ingestion, with compensation if Chroma fails.
        """
        collection = validate_collection_name(collection)
        self.metadata_store.require_available(collection)
        target = self.metadata_store.get_collection_document(
            collection,
            document_id,
        )
        if target is None:
            raise DocumentNotFoundError(
                f"document {document_id} is not part of {collection}"
            )
        logical_path = target["logical_path"]
        active = self.metadata_store.get_active_document_by_path(
            collection,
            logical_path,
        )
        if active is None:
            raise DocumentNotFoundError(
                f"document path {logical_path} has no active version"
            )
        active_id = active["document"].document_id
        if active_id == document_id:
            return self.get_document(collection, document_id)
        target_chunks = self.metadata_store.list_collection_chunks(
            collection,
            document_id=document_id,
            active_only=False,
        )
        active_chunks = self.metadata_store.list_collection_chunks(
            collection,
            document_id=active_id,
            active_only=False,
        )
        target_chunk_ids = [chunk.chunk_id for chunk in target_chunks]
        active_chunk_ids = [chunk.chunk_id for chunk in active_chunks]
        if not target_chunks:
            raise ValueError(
                "the version to restore has no chunks and cannot be activated"
            )
        vector_store = self.resolve_vector_store(collection)
        try:
            # activate_document_version keeps every historical mapping row
            # (target and previously active) and only flips active pointers,
            # mapping flags and the collection FTS rows.
            self.metadata_store.activate_document_version(
                collection,
                logical_path,
                document_id,
                target_chunks,
                version_number=target["version"],
            )
        except Exception as exc:
            raise RestoreError(
                f"failed to switch the SQLite version mapping: {exc}"
            ) from exc
        try:
            vector_store.set_active(target_chunk_ids, active=True)
            vector_store.set_active(active_chunk_ids, active=False)
        except Exception as exc:
            compensation_error: Exception | None = None
            try:
                # Switch the mapping back; both versions still exist.
                self.metadata_store.activate_document_version(
                    collection,
                    logical_path,
                    active_id,
                    active_chunks,
                    version_number=active["version"],
                )
                vector_store.set_active(active_chunk_ids, active=True)
                vector_store.set_active(target_chunk_ids, active=False)
            except Exception as rollback_exc:  # pragma: no cover - defensive
                compensation_error = rollback_exc
            message = (
                "failed to switch Chroma active version and compensate: "
                f"{compensation_error}"
                if compensation_error is not None
                else f"failed to switch Chroma active version: {exc}"
            )
            raise RestoreError(message) from exc
        return self.get_document(collection, document_id)

    # ------------------------------------------------------------------
    # Compatibility fallback for legacy / unmigrated collections
    # ------------------------------------------------------------------

    def has_mapping(self, collection: str) -> bool:
        return self.metadata_store.has_collection(collection)


def _content_for(
    metadata_store: MetadataStore,
    document: Any,
    chunks: list[Any],
) -> str:
    text = metadata_store.get_document_content(document.document_id)
    if text is not None:
        return text
    reconstructed = reconstruct_text(document, chunks)
    if reconstructed is not None:
        return reconstructed
    return "\n\n".join(chunk.text for chunk in chunks)


def _summary(mapping: dict[str, Any]) -> DocumentSummary:
    document = mapping["document"]
    return DocumentSummary(
        document_id=document.document_id,
        source=document.source,
        logical_path=mapping["logical_path"],
        title=document.title,
        mime_type=document.mime_type,
        chunk_count=document.chunk_count,
        version=mapping["version"],
        is_active=bool(mapping["is_active"]),
        added_at=mapping["added_at"],
        updated_at=mapping["updated_at"],
        sha256=document.sha256,
    )


def _chunk_preview(chunk: Any) -> KnowledgeBaseChunkPreview:
    return KnowledgeBaseChunkPreview(
        chunk_id=chunk.chunk_id,
        ordinal=chunk.ordinal,
        heading_path=chunk.heading_path,
        text=chunk.text,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
        provenance=chunk.provenance,
    )
