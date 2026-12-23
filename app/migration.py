"""Read-only inventory, legacy backfill and integrity checks for task 04.

The persistent collection mapping is derived from what each Chroma collection
actually contains.  Historical documents are never implicitly assigned to
``default``: a document is mapped only for collections in which its chunk IDs
are physically present.

Backfill is deliberately idempotent and non-destructive: Chroma vectors are
only tagged with an ``active`` metadata flag (all legacy members are mapped,
and the newest version per logical path is active), SQLite's canonical
document/chunk/trace rows are untouched, and full text is reconstructed from
the deterministic chunk offsets into ``document_contents`` when absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import chromadb

from app.metadata_store import MetadataStore
from app.models import Chunk, Document


@dataclass
class MigrationPlan:
    collection: str
    documents: list[dict[str, Any]] = field(default_factory=list)
    actual_chunk_ids: set[str] = field(default_factory=set)
    missing_sqlite_chunks: list[str] = field(default_factory=list)
    missing_sqlite_documents: list[str] = field(default_factory=list)
    content_rebuilt: list[str] = field(default_factory=list)
    content_failed: list[str] = field(default_factory=list)
    duplicate_sources: dict[str, list[str]] = field(default_factory=dict)
    chroma_count: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "collection": self.collection,
            "chroma_chunks": self.chroma_count,
            "actual_members": len(self.actual_chunk_ids),
            "mapped_documents": len(self.documents),
            "active_documents": sum(
                1 for item in self.documents if item.get("is_active")
            ),
            "duplicate_sources": self.duplicate_sources,
            "missing_sqlite_documents": self.missing_sqlite_documents,
            "missing_sqlite_chunks": self.missing_sqlite_chunks,
            "content_rebuilt": len(self.content_rebuilt),
            "content_rebuild_failed": self.content_failed,
        }


def _connect_chroma(path: str | Path) -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(path))


def _collection_members(
    chroma_path: str | Path,
) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    """Return ``{collection: [(chunk_id, metadata), ...]}`` for every collection."""
    client = _connect_chroma(chroma_path)
    result: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for collection in client.list_collections():
        payload = collection.get(include=["metadatas"])
        ids = payload.get("ids") or []
        metadatas = payload.get("metadatas") or []
        rows: list[tuple[str, dict[str, Any]]] = []
        for chunk_id, metadata in zip(ids, metadatas, strict=True):
            rows.append((str(chunk_id), dict(metadata or {})))
        result[collection.name] = rows
    return result


def _logical_path(metadata: Mapping[str, Any], document: Document | None) -> str:
    source = metadata.get("source") or (document.source if document else "")
    normalized = str(source).replace("\\", "/").strip()
    return "/".join(part for part in normalized.split("/") if part not in ("", "."))


def reconstruct_text(document: Document, chunks: list[Chunk]) -> str | None:
    """Public wrapper for deterministic chunk-offset text reconstruction."""
    return _reconstruct_text(document, chunks)


def _reconstruct_text(document: Document, chunks: list[Chunk]) -> str | None:
    """Rebuild exact normalized text from deterministic half-open offsets."""
    if document.char_count == 0:
        return ""
    buffer: list[str | None] = [None] * document.char_count
    for chunk in sorted(chunks, key=lambda item: (item.start_char, item.ordinal)):
        if chunk.start_char >= len(buffer):
            return None
        for offset, character in enumerate(chunk.text):
            position = chunk.start_char + offset
            if position >= len(buffer):
                return None
            existing = buffer[position]
            if existing is not None and existing != character:
                return None
            buffer[position] = character
    if any(character is None for character in buffer):
        return None
    return "".join(character for character in buffer if character is not None)


def build_plan(
    chroma_path: str | Path,
    metadata_store: MetadataStore,
    *,
    collections: Iterable[str] | None = None,
) -> list[MigrationPlan]:
    """Compute the mapping plan without writing anything."""
    members = _collection_members(chroma_path)
    selected = set(collections) if collections is not None else set(members)
    plans: list[MigrationPlan] = []
    for collection_name in sorted(selected):
        rows = members.get(collection_name, [])
        plan = MigrationPlan(
            collection=collection_name,
            chroma_count=len(rows),
        )
        plan.actual_chunk_ids = {chunk_id for chunk_id, _ in rows}
        grouped: dict[str, dict[str, Any]] = {}
        for chunk_id, metadata in rows:
            document_id = str(metadata.get("document_id") or "")
            if not document_id:
                plan.missing_sqlite_documents.append(f"chunk:{chunk_id}:no_document_id")
                continue
            entry = grouped.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "chunk_ids": [],
                    "source": metadata.get("source"),
                },
            )
            entry["chunk_ids"].append(chunk_id)

        by_path: dict[str, list[dict[str, Any]]] = {}
        for document_id, entry in grouped.items():
            document = metadata_store.get_document(document_id)
            if document is None:
                plan.missing_sqlite_documents.append(document_id)
                continue
            chunks = metadata_store.list_chunks(document_id)
            by_id = {chunk.chunk_id: chunk for chunk in chunks}
            mapped_chunks: list[Chunk] = []
            for chunk_id in entry["chunk_ids"]:
                chunk = by_id.get(chunk_id)
                if chunk is None:
                    plan.missing_sqlite_chunks.append(chunk_id)
                    continue
                mapped_chunks.append(chunk)
            if not mapped_chunks:
                continue
            path = _logical_path({"source": entry.get("source")}, document)
            if not path:
                path = document.source.replace("\\", "/")
            record = {
                "document_id": document_id,
                "document": document,
                "logical_path": path,
                "chunks": mapped_chunks,
                "created_at": document.created_at,
                "source": path,
            }
            by_path.setdefault(path, []).append(record)

        ordered_records: list[dict[str, Any]] = []
        for path in sorted(by_path):
            versions = sorted(
                by_path[path],
                key=lambda item: (
                    item["created_at"],
                    item["document_id"],
                ),
            )
            if len(versions) > 1:
                plan.duplicate_sources[path] = [
                    item["document_id"] for item in versions
                ]
            for index, item in enumerate(versions, start=1):
                is_active = index == len(versions)
                ordered_records.append(
                    {
                        "document_id": item["document_id"],
                        "document": item["document"],
                        "logical_path": path,
                        "version": index,
                        "is_active": is_active,
                        "chunks": item["chunks"],
                    }
                )
                document = item["document"]
                if metadata_store.get_document_content(item["document_id"]) is None:
                    text = _reconstruct_text(document, item["chunks"])
                    if text is None:
                        plan.content_failed.append(item["document_id"])
                    else:
                        plan.content_rebuilt.append(item["document_id"])
        plan.documents = ordered_records
        plans.append(plan)
    return plans


def _set_chroma_active(
    chroma_path: str | Path,
    plan: MigrationPlan,
) -> int:
    client = _connect_chroma(chroma_path)
    collection = next(
        (
            item
            for item in client.list_collections()
            if item.name == plan.collection
        ),
        None,
    )
    if collection is None:
        return 0
    active_ids: list[str] = []
    inactive_ids: list[str] = []
    for record in plan.documents:
        target = active_ids if record.get("is_active") else inactive_ids
        target.extend(chunk.chunk_id for chunk in record["chunks"])
    updated = 0
    for ids, active in ((active_ids, True), (inactive_ids, False)):
        if not ids:
            continue
        payload = collection.get(ids=ids, include=["metadatas"])
        found_ids = payload.get("ids") or []
        metadatas = payload.get("metadatas") or []
        updates: list[str] = []
        new_metadatas: list[dict[str, Any]] = []
        for chunk_id, metadata in zip(found_ids, metadatas, strict=True):
            updates.append(str(chunk_id))
            new_metadatas.append({**dict(metadata or {}), "active": active})
        if updates:
            collection.update(ids=updates, metadatas=new_metadatas)
            updated += len(updates)
    return updated


def apply_plan(
    chroma_path: str | Path,
    metadata_store: MetadataStore,
    plans: list[MigrationPlan],
) -> list[dict[str, Any]]:
    """Apply a verified plan: Chroma flags first, then SQLite mapping + FTS."""
    results: list[dict[str, Any]] = []
    for plan in plans:
        # Chroma flags are harmless to the legacy path if the SQLite step
        # fails; setting them first lets the mapping rollback be a no-op for
        # old retrieval behavior.
        updated = _set_chroma_active(chroma_path, plan)
        for record in plan.documents:
            document = record["document"]
            if metadata_store.get_document_content(document.document_id) is None:
                text = _reconstruct_text(document, record["chunks"])
                if text is not None:
                    metadata_store.save_document_content(
                        document.document_id,
                        text,
                        metadata={"migration": "reconstructed-from-chunks"},
                    )
        mapping = metadata_store.replace_collection_mapping(
            plan.collection,
            plan.documents,
        )
        result = plan.as_dict()
        result["chroma_metadata_updated"] = updated
        result["mapping"] = mapping
        results.append(result)
    return results


def verify_mapping(
    chroma_path: str | Path,
    metadata_store: MetadataStore,
    *,
    collections: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compare Chroma membership, SQLite mapping, FTS and active pointers."""
    members = _collection_members(chroma_path)
    selected = set(collections) if collections is not None else set(members)
    selected |= {row["name"] for row in metadata_store.list_collections()}
    collection_reports: list[dict[str, Any]] = []
    for collection_name in sorted(selected):
        chroma_ids = {chunk_id for chunk_id, _ in members.get(collection_name, [])}
        mappings = metadata_store.list_collection_documents(
            collection_name,
            include_inactive=True,
        )
        mapped_ids = {
            chunk.chunk_id
            for chunk in metadata_store.list_collection_chunks(
                collection_name,
                active_only=False,
            )
        }
        active_ids = {
            chunk.chunk_id
            for chunk in metadata_store.list_collection_chunks(
                collection_name,
                active_only=True,
            )
        }
        active_paths = [
            item["logical_path"]
            for item in mappings
            if item["is_active"]
        ]
        duplicate_active_paths = sorted(
            {
                path
                for path in active_paths
                if active_paths.count(path) > 1
            }
        )
        fts = metadata_store.fts_status(collection_name)
        content_missing = [
            item["document_id"]
            for item in mappings
            if metadata_store.get_document_content(item["document_id"]) is None
        ]
        collection_reports.append(
            {
                "collection": collection_name,
                "chroma_chunks": len(chroma_ids),
                "mapped_documents": len(mappings),
                "mapped_chunks": len(mapped_ids),
                "active_chunks": len(active_ids),
                "missing_in_mapping": sorted(chroma_ids - mapped_ids),
                "extra_in_mapping": sorted(mapped_ids - chroma_ids),
                "duplicate_active_paths": duplicate_active_paths,
                "fts": fts,
                "content_missing": content_missing,
                "ok": (
                    chroma_ids == mapped_ids
                    and not duplicate_active_paths
                    and fts["consistent"]
                    and not content_missing
                ),
            }
        )
    return {
        "collections": collection_reports,
        "ok": all(item["ok"] for item in collection_reports),
        "checked_at": datetime.now().astimezone().isoformat(),
    }


def rollback_mapping(
    chroma_path: str | Path,
    metadata_store: MetadataStore,
    collections: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Restore pre-task-04 retrieval behavior for selected collections.

    Drops mapping/FTS rows and sets every Chroma vector active again.  Global
    documents, chunks, generated content and historical traces are retained.
    """
    members = _collection_members(chroma_path)
    selected = (
        set(collections)
        if collections is not None
        else set(members) | {row["name"] for row in metadata_store.list_collections()}
    )
    client = _connect_chroma(chroma_path)
    chroma_collections = {item.name: item for item in client.list_collections()}
    report: list[dict[str, Any]] = []
    for collection_name in sorted(selected):
        collection = chroma_collections.get(collection_name)
        restored = 0
        if collection is not None:
            ids = collection.get(include=[]).get("ids") or []
            if ids:
                payload = collection.get(ids=ids, include=["metadatas"])
                metadatas = payload.get("metadatas") or []
                updates = [
                    {**dict(metadata or {}), "active": True}
                    for metadata in metadatas
                ]
                collection.update(ids=[str(item) for item in ids], metadatas=updates)
                restored = len(ids)
        removed = metadata_store.delete_collection_mapping(collection_name)
        report.append(
            {
                "collection": collection_name,
                "chroma_vectors_reactivated": restored,
                **removed,
            }
        )
    return {"collections": report}
