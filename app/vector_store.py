"""Persistent Chroma storage for chunk embeddings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chromadb

from app.knowledge_bases import validate_collection_name
from app.models import Chunk, Document


@dataclass(frozen=True)
class VectorMatch:
    """One chunk-level vector similarity result."""

    chunk_id: str
    score: float


class VectorStore:
    """Read and write chunk embeddings in one persistent Chroma collection."""

    def __init__(
        self,
        chroma_path: str | Path,
        collection_name: str = "default",
    ) -> None:
        self.chroma_path = Path(chroma_path)
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = validate_collection_name(collection_name)
        self.client = chromadb.PersistentClient(path=str(self.chroma_path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        document: Document,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        *,
        active: bool = True,
    ) -> None:
        """Upsert chunks so stable chunk IDs update instead of duplicating.

        ``active`` is the Chroma-side version filter.  SQLite's collection
        mapping remains the authority; the metadata flag lets vector queries
        skip old versions without loading every collection ID.
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have equal length")
        if not chunks:
            return

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "document_id": chunk.document_id,
                    "source": document.source,
                    "title": document.title or "",
                    "mime_type": document.mime_type,
                    "ordinal": chunk.ordinal,
                    "heading_path": json.dumps(
                        chunk.heading_path,
                        ensure_ascii=False,
                    ),
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "sha256": chunk.sha256,
                    "character_count": chunk.character_count,
                    "active": bool(active),
                }
                for chunk in chunks
            ],
        )

    def delete_chunk_ids(self, chunk_ids: Sequence[str]) -> int:
        """Delete specific vectors from this collection (other KBs untouched)."""
        ids = list(dict.fromkeys(str(chunk_id) for chunk_id in chunk_ids))
        if not ids:
            return 0
        existing = set(self.collection.get(ids=ids, include=[]).get("ids") or [])
        if existing:
            self.collection.delete(ids=sorted(existing))
        return len(existing)

    def set_active(self, chunk_ids: Sequence[str], *, active: bool) -> int:
        """Set the active metadata flag on existing vectors in this collection."""
        ids = list(dict.fromkeys(str(chunk_id) for chunk_id in chunk_ids))
        if not ids:
            return 0
        result = self.collection.get(ids=ids, include=["metadatas"])
        found_ids = result.get("ids") or []
        metadatas = result.get("metadatas") or []
        updates: list[str] = []
        update_metadatas: list[dict[str, object]] = []
        for chunk_id, metadata in zip(found_ids, metadatas, strict=True):
            if not isinstance(metadata, dict):
                metadata = {}
            updates.append(str(chunk_id))
            update_metadatas.append({**metadata, "active": bool(active)})
        if updates:
            self.collection.update(ids=updates, metadatas=update_metadatas)
        return len(updates)

    def missing_chunk_ids(self, chunk_ids: Sequence[str]) -> set[str]:
        expected = set(chunk_ids)
        if not expected:
            return set()
        return expected.difference(self.collection.get(ids=list(expected), include=[])["ids"])

    def contains_chunk_ids(self, chunk_ids: Sequence[str]) -> bool:
        """Return whether every supplied chunk ID is already indexed."""
        return not self.missing_chunk_ids(chunk_ids)

    def list_chunk_ids(self) -> set[str]:
        """Return all chunk IDs stored in this collection."""
        result = self.collection.get(include=[])
        return set(result.get("ids") or [])

    def count(self) -> int:
        """Return the number of vectors in the collection."""
        return self.collection.count()

    def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        where: dict[str, object] | None = None,
    ) -> list[VectorMatch]:
        """Return the closest chunks ordered by cosine similarity."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.count() == 0:
            return []

        query_kwargs: dict[str, object] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["distances"],
        }
        if where:
            query_kwargs["where"] = where
        result = self.collection.query(**query_kwargs)
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        return [
            VectorMatch(
                chunk_id=chunk_id,
                score=1.0 - float(distance),
            )
            for chunk_id, distance in zip(ids, distances, strict=True)
        ]


def delete_collection_store(
    chroma_path: str | Path,
    collection_name: str,
) -> bool:
    """Delete one Chroma collection; other collections and SQLite are untouched."""
    client = chromadb.PersistentClient(path=str(chroma_path))
    existing = {item.name for item in client.list_collections()}
    if collection_name not in existing:
        return False
    client.delete_collection(name=collection_name)
    return True


def list_collection_names(chroma_path: str | Path) -> list[str]:
    """Return Chroma collection names without loading documents or metadata."""
    client = chromadb.PersistentClient(path=str(chroma_path))
    return sorted(item.name for item in client.list_collections())
