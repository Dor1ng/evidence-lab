"""Discover and preview Chroma-backed knowledge bases."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any, Mapping

import chromadb

from app.models import (
    KnowledgeBaseChunkPreview,
    KnowledgeBaseDocumentPreview,
    KnowledgeBasePreviewResponse,
    KnowledgeBaseSummary,
)


DEFAULT_COLLECTION_NAME = "default"
_COLLECTION_NAME_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_-]{1,61}[A-Za-z0-9]$"
)


def validate_collection_name(name: str) -> str:
    """Return a trimmed collection name or raise on unsupported syntax."""
    candidate = name.strip()
    if not _COLLECTION_NAME_PATTERN.fullmatch(candidate):
        raise ValueError(
            "collection name must be 3-63 ASCII letters, digits, "
            "underscores, or hyphens, and start and end with "
            "a letter or digit"
        )
    return candidate


def list_knowledge_bases(
    chroma_path: str | Path,
) -> list[KnowledgeBaseSummary]:
    """Return collection summaries with the default knowledge base first."""
    client = chromadb.PersistentClient(path=str(chroma_path))
    summaries: list[KnowledgeBaseSummary] = []
    for collection in client.list_collections():
        summaries.append(_summarize_collection(collection))

    if not any(
        summary.collection == DEFAULT_COLLECTION_NAME
        for summary in summaries
    ):
        summaries.append(
            KnowledgeBaseSummary(
                collection=DEFAULT_COLLECTION_NAME,
                document_count=0,
                chunk_count=0,
            )
        )

    summaries.sort(
        key=lambda summary: (
            summary.collection != DEFAULT_COLLECTION_NAME,
            summary.collection.casefold(),
        )
    )
    return summaries


def preview_knowledge_base(
    chroma_path: str | Path,
    collection_name: str,
    *,
    max_chunks_per_document: int = 2,
    max_documents: int = 100,
) -> KnowledgeBasePreviewResponse:
    """Return a bounded, read-only preview of one collection."""
    collection_name = validate_collection_name(collection_name)
    if max_chunks_per_document < 1:
        raise ValueError("max_chunks_per_document must be at least 1")
    if max_documents < 1:
        raise ValueError("max_documents must be at least 1")

    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = next(
        (
            candidate
            for candidate in client.list_collections()
            if candidate.name == collection_name
        ),
        None,
    )
    if collection is None:
        return KnowledgeBasePreviewResponse(
            collection=collection_name,
            document_count=0,
            chunk_count=0,
        )

    result = collection.get(include=["documents", "metadatas"])
    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    grouped: dict[str, list[tuple[str, str, Mapping[str, Any], str]]] = (
        defaultdict(list)
    )
    for chunk_id, text, metadata in zip(
        ids,
        documents,
        metadatas,
        strict=True,
    ):
        safe_metadata = metadata if isinstance(metadata, Mapping) else {}
        document_id = _metadata_text(safe_metadata, "document_id") or "unknown"
        source = _metadata_text(safe_metadata, "source") or document_id
        grouped[document_id].append(
            (
                chunk_id,
                source,
                safe_metadata,
                str(text or ""),
            )
        )

    document_previews: list[KnowledgeBaseDocumentPreview] = []
    for document_id, group in grouped.items():
        group.sort(
            key=lambda entry: (
                _metadata_int(entry[2], "ordinal"),
                entry[0],
            )
        )
        first_metadata = group[0][2]
        chunks = [
            KnowledgeBaseChunkPreview(
                chunk_id=chunk_id,
                ordinal=_metadata_int(metadata, "ordinal"),
                heading_path=_parse_heading_path(metadata),
                text=text,
            )
            for chunk_id, _, metadata, text in group[
                :max_chunks_per_document
            ]
        ]
        document_previews.append(
            KnowledgeBaseDocumentPreview(
                document_id=document_id,
                source=group[0][1],
                title=_metadata_text(first_metadata, "title") or None,
                mime_type=_metadata_text(first_metadata, "mime_type") or "",
                chunk_count=len(group),
                chunks=chunks,
            )
        )

    document_previews.sort(
        key=lambda item: (item.source.casefold(), item.document_id)
    )
    visible_documents = document_previews[:max_documents]
    return KnowledgeBasePreviewResponse(
        collection=collection_name,
        document_count=len(document_previews),
        chunk_count=len(ids),
        documents=visible_documents,
        documents_truncated=len(document_previews) - len(visible_documents),
    )


def _summarize_collection(collection: Any) -> KnowledgeBaseSummary:
    result = collection.get(include=["metadatas"])
    metadatas = result.get("metadatas") or []
    document_ids = {
        document_id
        for metadata in metadatas
        if isinstance(metadata, Mapping)
        and (document_id := _metadata_text(metadata, "document_id"))
    }
    return KnowledgeBaseSummary(
        collection=collection.name,
        document_count=len(document_ids),
        chunk_count=len(result.get("ids") or []),
    )


def _metadata_text(metadata: Mapping[str, Any], key: str) -> str:
    value = metadata.get(key)
    return str(value) if value is not None else ""


def _metadata_int(metadata: Mapping[str, Any], key: str) -> int:
    value = metadata.get(key)
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _parse_heading_path(metadata: Mapping[str, Any]) -> list[str]:
    raw = metadata.get("heading_path")
    if not isinstance(raw, str) or not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if str(item)]
