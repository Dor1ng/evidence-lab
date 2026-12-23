"""SQLite persistence for documents and their chunks."""

from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime
from functools import wraps
import json
from pathlib import Path
import sqlite3
from threading import RLock
from typing import Any, Callable, Iterable, Sequence, TypeVar

from app.lexical_index import (
    FtsMatch,
    create_fts_table,
    drop_fts_table,
    fts_search as run_fts_search,
    fts_table_name,
    heading_tokens,
    index_tokens,
    insert_fts_rows,
)
from app.models import Chunk, Document, ExperimentRun, RetrievalTrace


SCHEMA_VERSION = 2
_SQLITE_TIMEOUT_SECONDS = 30.0
_WRITE_BATCH_SIZE = 400
_MethodT = TypeVar("_MethodT", bound=Callable[..., Any])


def _serialized_write(method: _MethodT) -> _MethodT:
    """Serialize in-process mutations; SQLite WAL + busy_timeout handles cross-process."""

    @wraps(method)
    def wrapper(self: "MetadataStore", *args: Any, **kwargs: Any) -> Any:
        with self._write_lock:
            return method(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    title TEXT,
    char_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    heading_path_json TEXT NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    character_count INTEGER NOT NULL,
    provenance_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (document_id) REFERENCES documents(document_id)
        ON DELETE CASCADE,
    UNIQUE (document_id, ordinal)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id
ON chunks(document_id);

CREATE TABLE IF NOT EXISTS document_contents (
    document_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(document_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS pending_collection_deletions (
    collection TEXT PRIMARY KEY,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS collections (
    name TEXT PRIMARY KEY,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS collection_documents (
    collection TEXT NOT NULL,
    document_id TEXT NOT NULL,
    logical_path TEXT NOT NULL,
    version_number INTEGER NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    added_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (collection, document_id),
    FOREIGN KEY (collection) REFERENCES collections(name)
        ON DELETE CASCADE,
    FOREIGN KEY (document_id) REFERENCES documents(document_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_collection_documents_active
ON collection_documents(collection, is_active);

CREATE INDEX IF NOT EXISTS idx_collection_documents_document
ON collection_documents(document_id);

CREATE UNIQUE INDEX IF NOT EXISTS idx_collection_documents_one_active
ON collection_documents(collection, logical_path)
WHERE is_active = 1;

CREATE TABLE IF NOT EXISTS collection_chunks (
    collection TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    added_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (collection, chunk_id),
    FOREIGN KEY (collection) REFERENCES collections(name)
        ON DELETE CASCADE,
    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id)
        ON DELETE CASCADE,
    FOREIGN KEY (document_id) REFERENCES documents(document_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_collection_chunks_active
ON collection_chunks(collection, is_active);

CREATE INDEX IF NOT EXISTS idx_collection_chunks_chunk
ON collection_chunks(chunk_id);

CREATE INDEX IF NOT EXISTS idx_collection_chunks_document
ON collection_chunks(collection, document_id);

CREATE TABLE IF NOT EXISTS import_jobs (
    job_id TEXT PRIMARY KEY,
    collection TEXT NOT NULL,
    status TEXT NOT NULL,
    total_files INTEGER NOT NULL DEFAULT 0,
    processed_files INTEGER NOT NULL DEFAULT 0,
    succeeded INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    fingerprint TEXT,
    retry_of TEXT,
    staging_dir TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    options_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_import_jobs_collection
ON import_jobs(collection, created_at);

CREATE INDEX IF NOT EXISTS idx_import_jobs_status
ON import_jobs(status);

CREATE TABLE IF NOT EXISTS import_job_files (
    job_id TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT,
    document_id TEXT,
    chunks INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (job_id, relative_path),
    FOREIGN KEY (job_id) REFERENCES import_jobs(job_id)
        ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS retrieval_traces (
    trace_id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    collection TEXT NOT NULL,
    created_at TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    trace_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_retrieval_traces_created_at
ON retrieval_traces(created_at);

CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id TEXT PRIMARY KEY,
    experiment_name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    run_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_experiment_runs_experiment_name
ON experiment_runs(experiment_name);
"""


class CollectionDeletingError(ValueError):
    """A failed or ongoing collection deletion blocks new operations."""


class MetadataStore:
    """Persist canonical document and chunk records in SQLite."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        read_only: bool = False,
    ) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = RLock()
        self._read_only = read_only
        if not read_only:
            self._initialize()

    def has_document(self, document_id: str) -> bool:
        """Return whether a document has already been stored."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT 1 FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return row is not None

    def get_document(self, document_id: str) -> Document | None:
        """Load one document by its stable identifier."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        return _document_from_row(row) if row is not None else None

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        """Load one chunk by its stable identifier."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            ).fetchone()
        return _chunk_from_row(row) if row is not None else None

    def list_chunks(self, document_id: str) -> list[Chunk]:
        """Return a document's chunks in their original order."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM chunks
                WHERE document_id = ?
                ORDER BY ordinal
                """,
                (document_id,),
            ).fetchall()
        return [_chunk_from_row(row) for row in rows]

    def list_chunks_with_documents(
        self,
    ) -> list[tuple[Chunk, Document]]:
        """Return all chunks paired with their source document."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT
                    c.chunk_id AS chunk_chunk_id,
                    c.document_id AS chunk_document_id,
                    c.ordinal AS chunk_ordinal,
                    c.text AS chunk_text,
                    c.heading_path_json AS chunk_heading_path_json,
                    c.start_char AS chunk_start_char,
                    c.end_char AS chunk_end_char,
                    c.sha256 AS chunk_sha256,
                    c.character_count AS chunk_character_count,
                    c.provenance_json AS chunk_provenance_json,
                    d.document_id AS document_document_id,
                    d.source AS document_source,
                    d.sha256 AS document_sha256,
                    d.mime_type AS document_mime_type,
                    d.title AS document_title,
                    d.char_count AS document_char_count,
                    d.chunk_count AS document_chunk_count,
                    d.created_at AS document_created_at,
                    d.metadata_json AS document_metadata_json
                FROM chunks AS c
                JOIN documents AS d ON d.document_id = c.document_id
                ORDER BY d.source, c.ordinal, c.chunk_id
                """
            ).fetchall()

        return [
            (
                _chunk_from_row(_prefixed_row(row, "chunk_")),
                _document_from_row(_prefixed_row(row, "document_")),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Collection-scoped reads (task 04): never load every chunk for a query.
    # ------------------------------------------------------------------

    def get_chunks_with_documents_by_ids(
        self,
        chunk_ids: Iterable[str],
        *,
        collection: str | None = None,
        active_only: bool = False,
    ) -> dict[str, tuple[Chunk, Document]]:
        """Batch-load only the requested chunks and their documents.

        When ``collection`` is supplied, the join goes through
        ``collection_chunks`` so a candidate from another knowledge base or an
        inactive version can never be returned.  The query is bound to a
        bounded number of chunk IDs and uses the primary-key/index lookups;
        it never scans the full ``chunks`` table.
        """
        ids = sorted({str(chunk_id) for chunk_id in chunk_ids})
        if not ids:
            return {}
        records: dict[str, tuple[Chunk, Document]] = {}
        with closing(self._connect()) as connection:
            for start in range(0, len(ids), _WRITE_BATCH_SIZE):
                batch = ids[start : start + _WRITE_BATCH_SIZE]
                placeholders = ",".join("?" for _ in batch)
                if collection is not None:
                    sql = (
                        _CHUNK_DOCUMENT_SELECT
                        + " JOIN collection_chunks AS cc"
                        " ON cc.chunk_id = c.chunk_id"
                        " AND cc.document_id = c.document_id"
                        " WHERE cc.collection = ? AND cc.is_active = 1"
                        f" AND c.chunk_id IN ({placeholders})"
                    )
                    params: list[object] = [collection, *batch]
                else:
                    sql = (
                        _CHUNK_DOCUMENT_SELECT
                        + f" WHERE c.chunk_id IN ({placeholders})"
                    )
                    params = list(batch)
                for row in connection.execute(sql, params).fetchall():
                    chunk = _chunk_from_row(_prefixed_row(row, "chunk_"))
                    document = _document_from_row(
                        _prefixed_row(row, "document_")
                    )
                    records[chunk.chunk_id] = (chunk, document)
        return records

    @_serialized_write
    def mark_deleting(self, collection: str, error: str | None = None) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if error is None and connection.execute(
                "SELECT 1 FROM import_jobs WHERE collection = ? "
                "AND status IN ('queued', 'running') LIMIT 1", (collection,),
            ).fetchone():
                raise ValueError("wait for active imports before deleting this collection")
            connection.execute(
                "INSERT OR REPLACE INTO pending_collection_deletions "
                "(collection, last_error) VALUES (?, ?)",
                (collection, error),
            )

    def require_available(self, collection: str) -> None:
        with closing(self._connect()) as connection:
            _require_available(connection, collection)

    def active_chunk_ids(
        self, collection: str, candidates: Sequence[str] | None = None,
    ) -> set[str]:
        """Read IDs only. Full membership is needed only for legacy scanning."""
        sql = "SELECT chunk_id FROM collection_chunks WHERE collection = ? AND is_active = 1"
        with closing(self._connect()) as connection:
            if candidates is None:
                return {row[0] for row in connection.execute(sql, (collection,))}
            active: set[str] = set()
            for start in range(0, len(candidates), _WRITE_BATCH_SIZE):
                batch = candidates[start : start + _WRITE_BATCH_SIZE]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    sql + f" AND chunk_id IN ({placeholders})", (collection, *batch),
                )
                active.update(row[0] for row in rows)
            return active

    def has_collection(self, collection: str) -> bool:
        """Return whether a collection has a SQLite mapping/registry row."""
        with closing(self._connect()) as connection:
            try:
                row = connection.execute(
                    "SELECT 1 FROM collections WHERE name = ?",
                    (collection,),
                ).fetchone()
            except sqlite3.OperationalError as exc:
                if "no such table: collections" in str(exc):
                    return False
                raise
        return row is not None

    def get_collection(self, collection: str) -> dict[str, Any] | None:
        """Return one collection row with active document/chunk counts."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT
                    c.name,
                    c.description,
                    c.created_at,
                    c.updated_at,
                    c.metadata_json,
                    (
                        SELECT COUNT(*) FROM collection_documents AS cd
                        WHERE cd.collection = c.name AND cd.is_active = 1
                    ) AS active_document_count,
                    (
                        SELECT COUNT(*) FROM collection_chunks AS cc
                        WHERE cc.collection = c.name AND cc.is_active = 1
                    ) AS active_chunk_count
                FROM collections AS c
                WHERE c.name = ?
                """,
                (collection,),
            ).fetchone()
        return _collection_row(row) if row is not None else None

    def list_collections(self) -> list[dict[str, Any]]:
        """Return every registered collection with active counts."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT
                    c.name,
                    c.description,
                    c.created_at,
                    c.updated_at,
                    c.metadata_json,
                    (
                        SELECT COUNT(*) FROM collection_documents AS cd
                        WHERE cd.collection = c.name AND cd.is_active = 1
                    ) AS active_document_count,
                    (
                        SELECT COUNT(*) FROM collection_chunks AS cc
                        WHERE cc.collection = c.name AND cc.is_active = 1
                    ) AS active_chunk_count
                FROM collections AS c
                ORDER BY c.name
                """
            ).fetchall()
        return [_collection_row(row) for row in rows]

    def count_active_documents(self, collection: str) -> int:
        """Return the number of active logical documents in one collection."""
        return self._scalar_count(
            "SELECT COUNT(*) FROM collection_documents "
            "WHERE collection = ? AND is_active = 1",
            (collection,),
        )

    def count_active_chunks(self, collection: str) -> int:
        """Return the number of active chunks in one collection."""
        return self._scalar_count(
            "SELECT COUNT(*) FROM collection_chunks "
            "WHERE collection = ? AND is_active = 1",
            (collection,),
        )

    def get_active_collection_document(
        self,
        collection: str,
        document_id: str,
    ) -> dict[str, Any] | None:
        """Return one active document mapping plus its Document record."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT
                    cd.collection,
                    cd.document_id,
                    cd.logical_path,
                    cd.version_number,
                    cd.is_active,
                    cd.added_at,
                    cd.updated_at,
                    d.*
                FROM collection_documents AS cd
                JOIN documents AS d ON d.document_id = cd.document_id
                WHERE cd.collection = ? AND cd.document_id = ?
                  AND cd.is_active = 1
                """,
                (collection, document_id),
            ).fetchone()
        if row is None:
            return None
        mapping = _mapping_fields(row)
        mapping["document"] = _document_from_row(row)
        return mapping

    def get_collection_document(
        self,
        collection: str,
        document_id: str,
    ) -> dict[str, Any] | None:
        """Return a document mapping (active or inactive) plus its Document."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT
                    cd.collection,
                    cd.document_id,
                    cd.logical_path,
                    cd.version_number,
                    cd.is_active,
                    cd.added_at,
                    cd.updated_at,
                    d.*
                FROM collection_documents AS cd
                JOIN documents AS d ON d.document_id = cd.document_id
                WHERE cd.collection = ? AND cd.document_id = ?
                """,
                (collection, document_id),
            ).fetchone()
        if row is None:
            return None
        mapping = _mapping_fields(row)
        mapping["document"] = _document_from_row(row)
        return mapping

    def get_active_document_by_path(
        self,
        collection: str,
        logical_path: str,
    ) -> dict[str, Any] | None:
        """Return the active version of one logical path, if any."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT
                    cd.collection,
                    cd.document_id,
                    cd.logical_path,
                    cd.version_number,
                    cd.is_active,
                    cd.added_at,
                    cd.updated_at,
                    d.*
                FROM collection_documents AS cd
                JOIN documents AS d ON d.document_id = cd.document_id
                WHERE cd.collection = ? AND cd.logical_path = ?
                  AND cd.is_active = 1
                """,
                (collection, logical_path),
            ).fetchone()
        if row is None:
            return None
        mapping = _mapping_fields(row)
        mapping["document"] = _document_from_row(row)
        return mapping

    def list_collection_documents(
        self,
        collection: str,
        *,
        include_inactive: bool = False,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List document mappings for one collection, ordered for stable pages."""
        clauses = ["cd.collection = ?"]
        params: list[object] = [collection]
        if not include_inactive:
            clauses.append("cd.is_active = 1")
        sql = (
            "SELECT cd.collection, cd.document_id, cd.logical_path, "
            "cd.version_number, cd.is_active, cd.added_at, cd.updated_at, d.* "
            "FROM collection_documents AS cd "
            "JOIN documents AS d ON d.document_id = cd.document_id "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY cd.logical_path COLLATE NOCASE, "
            "cd.version_number DESC, cd.document_id"
        )
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([int(limit), max(0, int(offset))])
        elif offset:
            sql += " LIMIT -1 OFFSET ?"
            params.append(max(0, int(offset)))
        with closing(self._connect()) as connection:
            rows = connection.execute(sql, params).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            mapping = _mapping_fields(row)
            mapping["document"] = _document_from_row(row)
            result.append(mapping)
        return result

    def list_document_versions(
        self,
        collection: str,
        logical_path: str,
    ) -> list[dict[str, Any]]:
        """Return every version of a logical document, newest first."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT
                    cd.collection,
                    cd.document_id,
                    cd.logical_path,
                    cd.version_number,
                    cd.is_active,
                    cd.added_at,
                    cd.updated_at,
                    d.*
                FROM collection_documents AS cd
                JOIN documents AS d ON d.document_id = cd.document_id
                WHERE cd.collection = ? AND cd.logical_path = ?
                ORDER BY cd.version_number DESC
                """,
                (collection, logical_path),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            mapping = _mapping_fields(row)
            mapping["document"] = _document_from_row(row)
            result.append(mapping)
        return result

    def list_chunks_for_collection_document(
        self,
        collection: str,
        document_id: str,
        *,
        active_only: bool = False,
    ) -> list[str]:
        """Return chunk IDs bound to one document in one collection."""
        sql = (
            "SELECT chunk_id FROM collection_chunks "
            "WHERE collection = ? AND document_id = ?"
        )
        if active_only:
            sql += " AND is_active = 1"
        with closing(self._connect()) as connection:
            rows = connection.execute(
                sql + " ORDER BY chunk_id",
                (collection, document_id),
            ).fetchall()
        return [str(row["chunk_id"]) for row in rows]

    def list_collection_chunks(
        self,
        collection: str,
        *,
        document_id: str | None = None,
        active_only: bool = True,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Chunk]:
        """List chunks belonging to one collection, optionally one document."""
        clauses = ["cc.collection = ?"]
        params: list[object] = [collection]
        if active_only:
            clauses.append("cc.is_active = 1")
        if document_id is not None:
            clauses.append("cc.document_id = ?")
            params.append(document_id)
        sql = (
            "SELECT c.* FROM collection_chunks AS cc "
            "JOIN chunks AS c ON c.chunk_id = cc.chunk_id "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY c.document_id, c.ordinal, c.chunk_id"
        )
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([int(limit), max(0, int(offset))])
        with closing(self._connect()) as connection:
            rows = connection.execute(sql, params).fetchall()
        return [_chunk_from_row(row) for row in rows]

    def get_collection_chunk(
        self,
        collection: str,
        chunk_id: str,
        *,
        active_only: bool = True,
    ) -> tuple[Chunk, Document, dict[str, Any]] | None:
        """Locate one chunk inside one collection (active by default)."""
        clauses = ["cc.collection = ?", "cc.chunk_id = ?"]
        if active_only:
            clauses.append("cc.is_active = 1")
        with closing(self._connect()) as connection:
            row = connection.execute(
                _CHUNK_DOCUMENT_SELECT
                + " JOIN collection_chunks AS cc"
                " ON cc.chunk_id = c.chunk_id"
                " AND cc.document_id = c.document_id"
                f" WHERE {' AND '.join(clauses)}",
                (collection, chunk_id),
            ).fetchone()
        if row is None:
            return None
        chunk = _chunk_from_row(_prefixed_row(row, "chunk_"))
        document = _document_from_row(_prefixed_row(row, "document_"))
        return chunk, document, {"collection": collection}

    def list_chunk_collections(self, chunk_id: str) -> list[dict[str, Any]]:
        """Return every collection reference for a chunk (active or inactive)."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT collection, document_id, is_active, added_at, updated_at
                FROM collection_chunks
                WHERE chunk_id = ?
                ORDER BY collection
                """,
                (chunk_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def count_active_chunk_references(self, chunk_id: str) -> int:
        """Return how many collections actively reference a chunk."""
        return self._scalar_count(
            "SELECT COUNT(*) FROM collection_chunks "
            "WHERE chunk_id = ? AND is_active = 1",
            (chunk_id,),
        )

    def count_trace_references(self, chunk_id: str) -> int:
        """Return how many historical traces mention a chunk ID.

        The trace JSON is self-contained, so this is a diagnostic for safe
        physical cleanup; default document deletion never purges shared rows.
        """
        return self._scalar_count(
            "SELECT COUNT(*) FROM retrieval_traces WHERE trace_json LIKE ?",
            (f"%{chunk_id}%",),
        )

    def chunk_reference_report(self, chunk_id: str) -> dict[str, Any]:
        """Summarize collection and historical references for one chunk."""
        references = self.list_chunk_collections(chunk_id)
        return {
            "chunk_id": chunk_id,
            "collections": [row["collection"] for row in references],
            "active_collections": [
                row["collection"] for row in references if row["is_active"]
            ],
            "trace_references": self.count_trace_references(chunk_id),
            "safe_to_purge": (
                not any(row["is_active"] for row in references)
                and self.count_trace_references(chunk_id) == 0
            ),
        }

    def get_document_content(self, document_id: str) -> str | None:
        """Return stored normalized full text, or None for legacy rows."""
        with closing(self._connect()) as connection:
            try:
                row = connection.execute(
                    "SELECT text FROM document_contents WHERE document_id = ?",
                    (document_id,),
                ).fetchone()
            except sqlite3.OperationalError:
                return None
        return str(row["text"]) if row is not None else None

    @_serialized_write
    def save_document_content(
        self,
        document_id: str,
        text: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Store full normalized text for preview and citation location."""
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO document_contents
                        (document_id, text, metadata_json, created_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(document_id) DO UPDATE SET
                        text = excluded.text,
                        metadata_json = excluded.metadata_json
                    """,
                    (
                        document_id,
                        text,
                        json.dumps(
                            metadata or {},
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        datetime.now(UTC).isoformat(),
                    ),
                )

    @_serialized_write
    def ensure_collection(
        self,
        collection: str,
        *,
        description: str = "",
    ) -> None:
        """Register a collection row if it does not exist."""
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO collections
                        (name, description, created_at, updated_at, metadata_json)
                    VALUES (?, ?, ?, ?, '{}')
                    ON CONFLICT(name) DO NOTHING
                    """,
                    (collection, description, now, now),
                )

    @_serialized_write
    def save_document_and_chunks(
        self,
        document: Document,
        chunks: list[Chunk],
    ) -> None:
        """Atomically upsert one document and all of its chunks."""
        if document.chunk_count != len(chunks):
            raise ValueError("document.chunk_count must equal len(chunks)")
        if any(chunk.document_id != document.document_id for chunk in chunks):
            raise ValueError("all chunks must belong to the supplied document")

        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO documents (
                        document_id,
                        source,
                        sha256,
                        mime_type,
                        title,
                        char_count,
                        chunk_count,
                        created_at,
                        metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(document_id) DO UPDATE SET
                        source = excluded.source,
                        sha256 = excluded.sha256,
                        mime_type = excluded.mime_type,
                        title = excluded.title,
                        char_count = excluded.char_count,
                        chunk_count = excluded.chunk_count,
                        metadata_json = excluded.metadata_json
                    """,
                    (
                        document.document_id,
                        document.source,
                        document.sha256,
                        document.mime_type,
                        document.title,
                        document.char_count,
                        document.chunk_count,
                        document.created_at.isoformat(),
                        json.dumps(
                            document.metadata,
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                    ),
                )
                connection.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id,
                        document_id,
                        ordinal,
                        text,
                        heading_path_json,
                        start_char,
                        end_char,
                        sha256,
                        character_count,
                        provenance_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        document_id = excluded.document_id,
                        ordinal = excluded.ordinal,
                        text = excluded.text,
                        heading_path_json = excluded.heading_path_json,
                        start_char = excluded.start_char,
                        end_char = excluded.end_char,
                        sha256 = excluded.sha256,
                        character_count = excluded.character_count,
                        provenance_json = excluded.provenance_json
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.document_id,
                            chunk.ordinal,
                            chunk.text,
                            json.dumps(
                                chunk.heading_path,
                                ensure_ascii=False,
                            ),
                            chunk.start_char,
                            chunk.end_char,
                            chunk.sha256,
                            chunk.character_count,
                            json.dumps(
                                chunk.provenance,
                                ensure_ascii=False,
                                sort_keys=True,
                            ),
                        )
                        for chunk in chunks
                    ],
                )

    def count_documents(self) -> int:
        """Return the number of stored documents."""
        return self._count("documents")

    def count_chunks(self) -> int:
        """Return the number of stored chunks."""
        return self._count("chunks")

    # ------------------------------------------------------------------
    # Versioned collection membership and FTS maintenance (tasks 04/05)
    # ------------------------------------------------------------------

    @_serialized_write
    def activate_document_version(
        self,
        collection: str,
        logical_path: str,
        document_id: str,
        chunks: Sequence[Chunk],
        *,
        version_number: int | None = None,
    ) -> int:
        """Atomically activate one version, deactivating older path versions.

        The SQLite transaction updates the active-version pointer, the
        collection/chunk mapping and the collection's FTS table together.
        Chroma vectors are switched separately by the lifecycle service; the
        retrieval path filters candidates through this mapping as the
        authority, so a failed Chroma switch can be compensated from here.
        """
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as connection:
            with connection:
                _ensure_collection_row(connection, collection)
                old_full_rows = connection.execute(
                    """
                    SELECT cc.chunk_id
                    FROM collection_chunks AS cc
                    JOIN collection_documents AS cd
                      ON cd.collection = cc.collection
                     AND cd.document_id = cc.document_id
                    WHERE cc.collection = ? AND cd.logical_path = ?
                    """,
                    (collection, logical_path),
                ).fetchall()
                old_chunk_ids = {str(row[0]) for row in old_full_rows}
                if version_number is None:
                    row = connection.execute(
                        """
                        SELECT COALESCE(MAX(version_number), 0) AS version
                        FROM collection_documents
                        WHERE collection = ? AND logical_path = ?
                        """,
                        (collection, logical_path),
                    ).fetchone()
                    existing = connection.execute(
                        """
                        SELECT version_number
                        FROM collection_documents
                        WHERE collection = ? AND document_id = ?
                        """,
                        (collection, document_id),
                    ).fetchone()
                    version_number = (
                        int(existing["version_number"])
                        if existing is not None
                        else int(row["version"]) + 1
                    )
                else:
                    version_number = int(version_number)

                old_documents = connection.execute(
                    """
                    SELECT document_id FROM collection_documents
                    WHERE collection = ? AND logical_path = ?
                    """,
                    (collection, logical_path),
                ).fetchall()
                old_document_ids = [str(row["document_id"]) for row in old_documents]

                connection.execute(
                    """
                    UPDATE collection_documents
                    SET is_active = 0, updated_at = ?
                    WHERE collection = ? AND logical_path = ?
                    """,
                    (now, collection, logical_path),
                )
                if old_document_ids:
                    placeholders = ",".join("?" for _ in old_document_ids)
                    connection.execute(
                        "UPDATE collection_chunks SET is_active = 0, updated_at = ? "
                        f"WHERE collection = ? AND document_id IN ({placeholders})",
                        (now, collection, *old_document_ids),
                    )

                existing_row = connection.execute(
                    """
                    SELECT added_at FROM collection_documents
                    WHERE collection = ? AND document_id = ?
                    """,
                    (collection, document_id),
                ).fetchone()
                added_at = (
                    str(existing_row["added_at"])
                    if existing_row is not None
                    else now
                )
                connection.execute(
                    """
                    INSERT INTO collection_documents
                        (collection, document_id, logical_path, version_number,
                         is_active, added_at, updated_at)
                    VALUES (?, ?, ?, ?, 1, ?, ?)
                    ON CONFLICT(collection, document_id) DO UPDATE SET
                        logical_path = excluded.logical_path,
                        version_number = excluded.version_number,
                        is_active = 1,
                        updated_at = excluded.updated_at
                    """,
                    (
                        collection,
                        document_id,
                        logical_path,
                        version_number,
                        added_at,
                        now,
                    ),
                )
                new_chunk_ids = [chunk.chunk_id for chunk in chunks]
                if chunks:
                    connection.executemany(
                        """
                        INSERT INTO collection_chunks
                            (collection, chunk_id, document_id, is_active,
                             added_at, updated_at)
                        VALUES (?, ?, ?, 1, ?, ?)
                        ON CONFLICT(collection, chunk_id) DO UPDATE SET
                            document_id = excluded.document_id,
                            is_active = 1,
                            updated_at = excluded.updated_at
                        """,
                        [
                            (
                                collection,
                                chunk.chunk_id,
                                document_id,
                                now,
                                now,
                            )
                            for chunk in chunks
                        ],
                    )

                _create_fts_table(connection, collection)
                _delete_fts_chunks(
                    connection,
                    collection,
                    sorted(old_chunk_ids | set(new_chunk_ids)),
                )
                _insert_fts_chunks(connection, collection, chunks)
                connection.execute(
                    "UPDATE collections SET updated_at = ? WHERE name = ?",
                    (now, collection),
                )
        return version_number

    @_serialized_write
    def rollback_document_version(
        self,
        collection: str,
        logical_path: str,
        *,
        previous_document_id: str | None,
        new_document_id: str | None,
    ) -> int | None:
        """Restore the previous active version and remove the staged version.

        Used when the Chroma active-metadata switch fails after the SQLite
        switch.  ``new_document_id``'s mapping is removed; the global
        document/chunk rows are retained for diagnostics and safe cleanup.
        """
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as connection:
            with connection:
                _ensure_collection_row(connection, collection)
                new_chunk_ids: set[str] = set()
                if new_document_id is not None:
                    rows = connection.execute(
                        "SELECT chunk_id FROM chunks WHERE document_id = ?",
                        (new_document_id,),
                    ).fetchall()
                    new_chunk_ids = {str(row["chunk_id"]) for row in rows}
                    _create_fts_table(connection, collection)
                    _delete_fts_chunks(
                        connection,
                        collection,
                        sorted(new_chunk_ids),
                    )
                    connection.execute(
                        "DELETE FROM collection_chunks WHERE collection = ? AND document_id = ?",
                        (collection, new_document_id),
                    )
                    connection.execute(
                        "DELETE FROM collection_documents WHERE collection = ? AND document_id = ?",
                        (collection, new_document_id),
                    )

                connection.execute(
                    """
                    UPDATE collection_documents
                    SET is_active = 0, updated_at = ?
                    WHERE collection = ? AND logical_path = ?
                    """,
                    (now, collection, logical_path),
                )
                previous: int | None = None
                if previous_document_id is not None:
                    row = connection.execute(
                        """
                        SELECT version_number FROM collection_documents
                        WHERE collection = ? AND document_id = ?
                        """,
                        (collection, previous_document_id),
                    ).fetchone()
                    if row is not None:
                        previous = int(row["version_number"])
                        connection.execute(
                            """
                            UPDATE collection_documents
                            SET is_active = 1, updated_at = ?
                            WHERE collection = ? AND document_id = ?
                            """,
                            (now, collection, previous_document_id),
                        )
                        connection.execute(
                            """
                            UPDATE collection_chunks
                            SET is_active = 1, updated_at = ?
                            WHERE collection = ? AND document_id = ?
                            """,
                            (now, collection, previous_document_id),
                        )
                        previous_chunks = _load_chunks_for_document(
                            connection,
                            previous_document_id,
                        )
                        _create_fts_table(connection, collection)
                        _delete_fts_chunks(
                            connection,
                            collection,
                            [chunk.chunk_id for chunk in previous_chunks],
                        )
                        _insert_fts_chunks(
                            connection,
                            collection,
                            previous_chunks,
                        )
                connection.execute(
                    "UPDATE collections SET updated_at = ? WHERE name = ?",
                    (now, collection),
                )
        return previous

    @_serialized_write
    def remove_collection_document(
        self,
        collection: str,
        document_id: str,
    ) -> dict[str, int]:
        """Unbind a document (all its versions) from one collection.

        Global document/chunk rows and historical traces are preserved.  The
        caller removes the corresponding vectors from this collection's
        Chroma store only, so shared chunks in other knowledge bases remain
        intact.
        """
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as connection:
            with connection:
                rows = connection.execute(
                    """
                    SELECT document_id, logical_path
                    FROM collection_documents
                    WHERE collection = ? AND document_id = ?
                    """,
                    (collection, document_id),
                ).fetchall()
                if not rows:
                    return {
                        "versions_removed": 0,
                        "documents_removed": 0,
                        "chunks_unbound": 0,
                        "chunk_ids": [],
                    }
                paths = sorted({str(row["logical_path"]) for row in rows})
                placeholders = ",".join("?" for _ in paths)
                docs = connection.execute(
                    f"""
                    SELECT document_id FROM collection_documents
                    WHERE collection = ? AND logical_path IN ({placeholders})
                    """,
                    (collection, *paths),
                ).fetchall()
                doc_ids = [str(row["document_id"]) for row in docs]
                doc_ph = ",".join("?" for _ in doc_ids)
                chunk_rows = connection.execute(
                    f"""
                    SELECT chunk_id FROM collection_chunks
                    WHERE collection = ? AND document_id IN ({doc_ph})
                    """,
                    (collection, *doc_ids),
                ).fetchall()
                chunk_ids = sorted({str(row["chunk_id"]) for row in chunk_rows})
                _create_fts_table(connection, collection)
                _delete_fts_chunks(connection, collection, chunk_ids)
                connection.execute(
                    f"DELETE FROM collection_chunks WHERE collection = ? "
                    f"AND document_id IN ({doc_ph})",
                    (collection, *doc_ids),
                )
                connection.execute(
                    f"DELETE FROM collection_documents WHERE collection = ? "
                    f"AND logical_path IN ({placeholders})",
                    (collection, *paths),
                )
                connection.execute(
                    "UPDATE collections SET updated_at = ? WHERE name = ?",
                    (now, collection),
                )
        return {
            "versions_removed": len(doc_ids),
            "documents_removed": len(paths),
            "chunks_unbound": len(chunk_ids),
            "chunk_ids": chunk_ids,
        }

    @_serialized_write
    def replace_collection_mapping(
        self,
        collection: str,
        records: Sequence[dict[str, Any]],
    ) -> dict[str, int]:
        """Replace one collection's mapping from a verified (Chroma) inventory.

        Each record carries ``document_id``, ``logical_path``, ``version``,
        ``is_active`` and the actual ``chunks`` (Chunk objects) found in that
        Chroma collection.  Used by the legacy backfill tool; normal ingestion
        uses :meth:`activate_document_version`.
        """
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as connection:
            with connection:
                _ensure_collection_row(connection, collection)
                _drop_fts_table(connection, collection)
                _create_fts_table(connection, collection)
                connection.execute(
                    "DELETE FROM collection_chunks WHERE collection = ?",
                    (collection,),
                )
                connection.execute(
                    "DELETE FROM collection_documents WHERE collection = ?",
                    (collection,),
                )
                active_chunks: list[Chunk] = []
                active_docs = 0
                total_chunks = 0
                for record in records:
                    document_id = str(record["document_id"])
                    logical_path = str(record["logical_path"])
                    version = int(record.get("version", 1))
                    is_active = 1 if record.get("is_active") else 0
                    chunks: Sequence[Chunk] = record.get("chunks", [])
                    connection.execute(
                        """
                        INSERT INTO collection_documents
                            (collection, document_id, logical_path,
                             version_number, is_active, added_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(collection, document_id) DO UPDATE SET
                            logical_path = excluded.logical_path,
                            version_number = excluded.version_number,
                            is_active = excluded.is_active,
                            updated_at = excluded.updated_at
                        """,
                        (
                            collection,
                            document_id,
                            logical_path,
                            version,
                            is_active,
                            now,
                            now,
                        ),
                    )
                    if chunks:
                        connection.executemany(
                            """
                            INSERT INTO collection_chunks
                                (collection, chunk_id, document_id, is_active,
                                 added_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            ON CONFLICT(collection, chunk_id) DO UPDATE SET
                                document_id = excluded.document_id,
                                is_active = excluded.is_active,
                                updated_at = excluded.updated_at
                            """,
                            [
                                (
                                    collection,
                                    chunk.chunk_id,
                                    document_id,
                                    is_active,
                                    now,
                                    now,
                                )
                                for chunk in chunks
                            ],
                        )
                    total_chunks += len(chunks)
                    if is_active:
                        active_docs += 1
                        active_chunks.extend(chunks)
                _insert_fts_chunks(connection, collection, active_chunks)
                connection.execute(
                    "UPDATE collections SET updated_at = ? WHERE name = ?",
                    (now, collection),
                )
        return {
            "documents": len(records),
            "active_documents": active_docs,
            "chunks": total_chunks,
            "active_chunks": len(active_chunks),
        }

    @_serialized_write
    def delete_collection_mapping(
        self, collection: str, *, finish_deletion: bool = False,
    ) -> dict[str, int]:
        """Remove a collection's mapping and FTS table; keep global history."""
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if not finish_deletion:
                    _require_available(connection, collection)
                doc_count = connection.execute(
                    "SELECT COUNT(*) FROM collection_documents WHERE collection = ?",
                    (collection,),
                ).fetchone()[0]
                chunk_rows = connection.execute(
                    "SELECT COUNT(*) FROM collection_chunks WHERE collection = ?",
                    (collection,),
                ).fetchone()[0]
                _drop_fts_table(connection, collection)
                connection.execute(
                    "DELETE FROM collection_chunks WHERE collection = ?",
                    (collection,),
                )
                connection.execute(
                    "DELETE FROM collection_documents WHERE collection = ?",
                    (collection,),
                )
                connection.execute(
                    "DELETE FROM collections WHERE name = ?",
                    (collection,),
                )
                connection.execute(
                    "DELETE FROM pending_collection_deletions WHERE collection = ?",
                    (collection,),
                )
        return {
            "versions_removed": int(doc_count),
            "chunks_unbound": int(chunk_rows),
        }

    def fts_table_exists(self, collection: str) -> bool:
        """Return whether the collection's FTS table has been built."""
        return self._scalar_count(
            "SELECT COUNT(*) FROM sqlite_master "
            "WHERE type = 'table' AND name = ?",
            (fts_table_name(collection),),
        ) > 0

    def fts_search(
        self,
        collection: str,
        query_text: str,
        *,
        limit: int,
        heading_weight: float = 0.2,
    ) -> list[FtsMatch]:
        """Run the collection's BM25 query; missing FTS table means no hits."""
        with closing(self._connect()) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (fts_table_name(collection),),
            ).fetchone()
            if exists is None:
                return []
            return run_fts_search(
                connection,
                collection,
                query_text,
                limit=limit,
                heading_weight=heading_weight,
            )

    @_serialized_write
    def rebuild_fts(self, collection: str) -> int:
        """Rebuild one collection's FTS table from its active chunks."""
        with closing(self._connect()) as connection:
            with connection:
                _ensure_collection_row(connection, collection)
                _drop_fts_table(connection, collection)
                _create_fts_table(connection, collection)
                rows = connection.execute(
                    """
                    SELECT c.chunk_id, c.text, c.heading_path_json
                    FROM collection_chunks AS cc
                    JOIN chunks AS c ON c.chunk_id = cc.chunk_id
                    WHERE cc.collection = ? AND cc.is_active = 1
                    ORDER BY c.document_id, c.ordinal
                    """,
                    (collection,),
                ).fetchall()
                # Insert directly from the lightweight rows so we do not pay
                # for full Chunk validation on a large rebuild.
                _insert_fts_raw(
                    connection,
                    collection,
                    [
                        (
                            str(row["chunk_id"]),
                            index_tokens(str(row["text"])),
                            heading_tokens(
                                json.loads(row["heading_path_json"])
                            ),
                        )
                        for row in rows
                    ],
                )
                return len(rows)

    def fts_status(self, collection: str) -> dict[str, Any]:
        """Return FTS row count versus active-chunk count for integrity checks."""
        with closing(self._connect()) as connection:
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (fts_table_name(collection),),
            ).fetchone()
            fts_rows = 0
            if exists is not None:
                fts_rows = int(
                    connection.execute(
                        f'SELECT COUNT(*) FROM "{fts_table_name(collection)}"'
                    ).fetchone()[0]
                )
            active = int(
                connection.execute(
                    "SELECT COUNT(*) FROM collection_chunks "
                    "WHERE collection = ? AND is_active = 1",
                    (collection,),
                ).fetchone()[0]
            )
            inactive = int(
                connection.execute(
                    "SELECT COUNT(*) FROM collection_chunks "
                    "WHERE collection = ? AND is_active = 0",
                    (collection,),
                ).fetchone()[0]
            )
        return {
            "collection": collection,
            "fts_table": fts_table_name(collection),
            "fts_exists": exists is not None,
            "fts_rows": fts_rows,
            "active_chunks": active,
            "inactive_chunks": inactive,
            "consistent": exists is not None and fts_rows == active,
        }

    @_serialized_write
    def delete_document_if_unreferenced(self, document_id: str) -> bool:
        """Physically remove a staged/replaced document only if nothing uses it.

        Default lifecycle operations never call this; it is for failed-update
        compensation and explicit orphan cleanup.  A document is retained when
        any collection maps its chunks or any historical trace mentions one.
        """
        with closing(self._connect()) as connection:
            with connection:
                mapped = connection.execute(
                    "SELECT COUNT(*) FROM collection_documents WHERE document_id = ?",
                    (document_id,),
                ).fetchone()[0]
                if mapped:
                    return False
                chunk_rows = connection.execute(
                    "SELECT chunk_id FROM chunks WHERE document_id = ?",
                    (document_id,),
                ).fetchall()
                chunk_ids = [str(row["chunk_id"]) for row in chunk_rows]
                for chunk_id in chunk_ids:
                    refs = connection.execute(
                        "SELECT COUNT(*) FROM collection_chunks WHERE chunk_id = ?",
                        (chunk_id,),
                    ).fetchone()[0]
                    if refs:
                        return False
                    traces = connection.execute(
                        "SELECT COUNT(*) FROM retrieval_traces WHERE trace_json LIKE ?",
                        (f"%{chunk_id}%",),
                    ).fetchone()[0]
                    if traces:
                        return False
                connection.execute(
                    "DELETE FROM document_contents WHERE document_id = ?",
                    (document_id,),
                )
                connection.execute(
                    "DELETE FROM chunks WHERE document_id = ?",
                    (document_id,),
                )
                connection.execute(
                    "DELETE FROM documents WHERE document_id = ?",
                    (document_id,),
                )
        return True

    def _scalar_count(
        self,
        sql: str,
        params: Sequence[object] = (),
    ) -> int:
        with closing(self._connect()) as connection:
            row = connection.execute(sql, tuple(params)).fetchone()
        return int(row[0]) if row is not None else 0

    @_serialized_write
    def save_trace(self, trace: RetrievalTrace) -> None:
        """Persist a retrieval/answer trace as one canonical record."""
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO retrieval_traces (
                        trace_id,
                        query,
                        collection,
                        created_at,
                        latency_ms,
                        trace_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(trace_id) DO UPDATE SET
                        query = excluded.query,
                        collection = excluded.collection,
                        latency_ms = excluded.latency_ms,
                        trace_json = excluded.trace_json
                    """,
                    (
                        trace.trace_id,
                        trace.query,
                        trace.collection,
                        trace.created_at.isoformat(),
                        trace.latency_ms,
                        trace.model_dump_json(),
                    ),
                )

    def get_trace(self, trace_id: str) -> RetrievalTrace | None:
        """Load one retrieval trace by ID."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT trace_json FROM retrieval_traces WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
        if row is None:
            return None
        return RetrievalTrace.model_validate_json(row["trace_json"])

    def count_traces(self) -> int:
        """Return the number of stored retrieval traces."""
        return self._count("retrieval_traces")

    @_serialized_write
    def save_experiment_run(self, run: ExperimentRun) -> None:
        """Persist one experiment run summary as canonical JSON."""
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO experiment_runs (
                        run_id,
                        experiment_name,
                        status,
                        started_at,
                        completed_at,
                        run_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        experiment_name = excluded.experiment_name,
                        status = excluded.status,
                        started_at = excluded.started_at,
                        completed_at = excluded.completed_at,
                        run_json = excluded.run_json
                    """,
                    (
                        run.run_id,
                        run.experiment_name,
                        run.status,
                        run.started_at.isoformat(),
                        (
                            run.completed_at.isoformat()
                            if run.completed_at is not None
                            else None
                        ),
                        run.model_dump_json(),
                    ),
                )

    def get_experiment_run(self, run_id: str) -> ExperimentRun | None:
        """Load one experiment run summary by ID."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT run_json
                FROM experiment_runs
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return ExperimentRun.model_validate_json(row["run_json"])

    def count_experiment_runs(self) -> int:
        """Return the number of persisted experiment runs."""
        return self._count("experiment_runs")

    # ------------------------------------------------------------------
    # Background import jobs (task 05)
    # ------------------------------------------------------------------

    @_serialized_write
    def create_import_job(
        self,
        *,
        job_id: str,
        collection: str,
        relative_paths: Sequence[str],
        fingerprint: str,
        staging_dir: str,
        retry_of: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        paths = list(relative_paths)
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                _require_available(connection, collection)
                connection.execute(
                    """
                    INSERT INTO import_jobs (
                        job_id, collection, status, total_files,
                        processed_files, succeeded, skipped, failed,
                        fingerprint, retry_of, staging_dir, error,
                        created_at, options_json
                    ) VALUES (?, ?, 'queued', ?, 0, 0, 0, 0, ?, ?, ?, NULL, ?, '{}')
                    """,
                    (
                        job_id,
                        collection,
                        len(paths),
                        fingerprint,
                        retry_of,
                        staging_dir,
                        now,
                    ),
                )
                if paths:
                    connection.executemany(
                        """
                        INSERT INTO import_job_files
                            (job_id, relative_path, status, message,
                             document_id, chunks, attempts, updated_at)
                        VALUES (?, ?, 'pending', NULL, NULL, 0, 0, ?)
                        """,
                        [(job_id, path, now) for path in paths],
                    )

    def get_import_job(self, job_id: str) -> dict[str, Any] | None:
        """Return one job with its per-file rows."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM import_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            files = connection.execute(
                """
                SELECT * FROM import_job_files
                WHERE job_id = ?
                ORDER BY relative_path
                """,
                (job_id,),
            ).fetchall()
        payload = dict(row)
        payload["files"] = [dict(item) for item in files]
        return payload

    def list_import_jobs(
        self,
        *,
        collection: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Return recent jobs (newest first) without per-file rows."""
        params: list[object] = []
        where = ""
        if collection is not None:
            where = "WHERE collection = ?"
            params.append(collection)
        params.append(max(1, int(limit)))
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM import_jobs
                {where}
                ORDER BY created_at DESC, job_id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def find_active_import_job(
        self,
        collection: str,
        fingerprint: str,
    ) -> dict[str, Any] | None:
        """Find a queued/running job for the same collection + file payload."""
        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT * FROM import_jobs
                WHERE collection = ? AND fingerprint = ?
                  AND status IN ('queued', 'running')
                ORDER BY created_at DESC LIMIT 1
                """,
                (collection, fingerprint),
            ).fetchone()
        return dict(row) if row is not None else None

    @_serialized_write
    def update_import_job_file(
        self,
        job_id: str,
        relative_path: str,
        *,
        status: str,
        message: str | None = None,
        document_id: str | None = None,
        chunks: int = 0,
        attempts: int | None = None,
    ) -> None:
        """Update one file row and recompute job counters atomically."""
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as connection:
            with connection:
                if attempts is None:
                    connection.execute(
                        """
                        UPDATE import_job_files
                        SET status = ?, message = ?, document_id = ?,
                            chunks = ?, updated_at = ?
                        WHERE job_id = ? AND relative_path = ?
                        """,
                        (
                            status,
                            message,
                            document_id,
                            int(chunks),
                            now,
                            job_id,
                            relative_path,
                        ),
                    )
                else:
                    connection.execute(
                        """
                        UPDATE import_job_files
                        SET status = ?, message = ?, document_id = ?,
                            chunks = ?, attempts = ?, updated_at = ?
                        WHERE job_id = ? AND relative_path = ?
                        """,
                        (
                            status,
                            message,
                            document_id,
                            int(chunks),
                            int(attempts),
                            now,
                            job_id,
                            relative_path,
                        ),
                    )
                _recompute_import_job_counts(connection, job_id)

    @_serialized_write
    def update_import_job(
        self,
        job_id: str,
        *,
        status: str,
        error: str | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
    ) -> None:
        """Update job status and optional timestamps/error."""
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    UPDATE import_jobs
                    SET status = ?,
                        error = COALESCE(?, error),
                        started_at = COALESCE(?, started_at),
                        completed_at = COALESCE(?, completed_at)
                    WHERE job_id = ?
                    """,
                    (status, error, started_at, completed_at, job_id),
                )

    @_serialized_write
    def recover_interrupted_import_jobs(self) -> int:
        """Mark jobs left running by a dead process as interrupted.

        Pending/queued jobs remain queued so the service can resume them at
        startup; per-file running rows are reset to pending for a clean retry.
        """
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as connection:
            with connection:
                rows = connection.execute(
                    "SELECT job_id FROM import_jobs WHERE status = 'running'"
                ).fetchall()
                interrupted = [str(row["job_id"]) for row in rows]
                if interrupted:
                    placeholders = ",".join("?" for _ in interrupted)
                    connection.execute(
                        f"""
                        UPDATE import_jobs
                        SET status = 'interrupted',
                            completed_at = ?,
                            error = COALESCE(error, 'process restarted')
                        WHERE job_id IN ({placeholders})
                        """,
                        (now, *interrupted),
                    )
                    connection.execute(
                        f"""
                        UPDATE import_job_files
                        SET status = 'pending', message = 'process restarted',
                            updated_at = ?
                        WHERE job_id IN ({placeholders})
                          AND status IN ('running', 'pending')
                        """,
                        (now, *interrupted),
                    )
                connection.execute(
                    """
                    UPDATE import_job_files
                    SET status = 'pending', message = 'process restarted',
                        updated_at = ?
                    WHERE status = 'running'
                    """,
                    (now,),
                )
        return len(interrupted)

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(_SCHEMA)
            chunk_columns = {
                str(row["name"])
                for row in connection.execute(
                    "PRAGMA table_info(chunks)"
                ).fetchall()
            }
            if "provenance_json" not in chunk_columns:
                connection.execute(
                    "ALTER TABLE chunks ADD COLUMN "
                    "provenance_json TEXT NOT NULL DEFAULT '{}'"
                )
            connection.execute(
                """
                INSERT OR IGNORE INTO schema_migrations
                    (version, applied_at, description)
                VALUES (?, ?, ?)
                """,
                (
                    SCHEMA_VERSION,
                    datetime.now(UTC).isoformat(),
                    "collection mapping, versions, FTS5 and import jobs",
                ),
            )
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        if self._read_only:
            connection = sqlite3.connect(
                self.database_path.absolute().as_uri() + "?mode=ro",
                uri=True,
                timeout=_SQLITE_TIMEOUT_SECONDS,
            )
        else:
            connection = sqlite3.connect(
                self.database_path,
                timeout=_SQLITE_TIMEOUT_SECONDS,
            )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            f"PRAGMA busy_timeout = {int(_SQLITE_TIMEOUT_SECONDS * 1000)}"
        )
        return connection

    def _count(self, table: str) -> int:
        if table not in {
            "documents",
            "chunks",
            "retrieval_traces",
            "experiment_runs",
        }:
            raise ValueError(f"unsupported table: {table}")

        with closing(self._connect()) as connection:
            row = connection.execute(
                f"SELECT COUNT(*) AS count FROM {table}"
            ).fetchone()
        return int(row["count"])


def _document_from_row(row: sqlite3.Row) -> Document:
    return Document(
        document_id=row["document_id"],
        source=row["source"],
        sha256=row["sha256"],
        mime_type=row["mime_type"],
        title=row["title"],
        char_count=row["char_count"],
        chunk_count=row["chunk_count"],
        created_at=datetime.fromisoformat(row["created_at"]),
        metadata=json.loads(row["metadata_json"]),
    )


def _chunk_from_row(row: sqlite3.Row) -> Chunk:
    provenance = {}
    if "provenance_json" in row.keys():
        raw_provenance = row["provenance_json"]
        if raw_provenance:
            try:
                provenance = json.loads(raw_provenance)
            except (TypeError, ValueError):
                provenance = {}
    return Chunk(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        ordinal=row["ordinal"],
        text=row["text"],
        heading_path=json.loads(row["heading_path_json"]),
        start_char=row["start_char"],
        end_char=row["end_char"],
        sha256=row["sha256"],
        character_count=row["character_count"],
        provenance=provenance,
    )


def _prefixed_row(row: sqlite3.Row, prefix: str) -> dict[str, object]:
    return {
        str(key)[len(prefix) :]: value
        for key, value in dict(row).items()
        if str(key).startswith(prefix)
    }


_CHUNK_DOCUMENT_SELECT = """
SELECT
    c.chunk_id AS chunk_chunk_id,
    c.document_id AS chunk_document_id,
    c.ordinal AS chunk_ordinal,
    c.text AS chunk_text,
    c.heading_path_json AS chunk_heading_path_json,
    c.start_char AS chunk_start_char,
    c.end_char AS chunk_end_char,
    c.sha256 AS chunk_sha256,
    c.character_count AS chunk_character_count,
    c.provenance_json AS chunk_provenance_json,
    d.document_id AS document_document_id,
    d.source AS document_source,
    d.sha256 AS document_sha256,
    d.mime_type AS document_mime_type,
    d.title AS document_title,
    d.char_count AS document_char_count,
    d.chunk_count AS document_chunk_count,
    d.created_at AS document_created_at,
    d.metadata_json AS document_metadata_json
FROM chunks AS c
JOIN documents AS d ON d.document_id = c.document_id
"""


def _collection_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "name": str(row["name"]),
        "description": str(row["description"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
        "metadata": json.loads(row["metadata_json"] or "{}"),
        "document_count": int(row["active_document_count"]),
        "chunk_count": int(row["active_chunk_count"]),
    }


def _mapping_fields(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "collection": str(row["collection"]),
        "document_id": str(row["document_id"]),
        "logical_path": str(row["logical_path"]),
        "version": int(row["version_number"]),
        "version_number": int(row["version_number"]),
        "is_active": bool(row["is_active"]),
        "added_at": str(row["added_at"]),
        "updated_at": str(row["updated_at"]),
    }


def _ensure_collection_row(
    connection: sqlite3.Connection,
    collection: str,
) -> None:
    now = datetime.now(UTC).isoformat()
    connection.execute(
        """
        INSERT INTO collections
            (name, description, created_at, updated_at, metadata_json)
        VALUES (?, '', ?, ?, '{}')
        ON CONFLICT(name) DO NOTHING
        """,
        (collection, now, now),
    )


def _create_fts_table(
    connection: sqlite3.Connection,
    collection: str,
) -> None:
    create_fts_table(connection, collection)


def _drop_fts_table(
    connection: sqlite3.Connection,
    collection: str,
) -> None:
    drop_fts_table(connection, collection)


def _delete_fts_chunks(
    connection: sqlite3.Connection,
    collection: str,
    chunk_ids: Sequence[str],
) -> None:
    ids = list(dict.fromkeys(str(chunk_id) for chunk_id in chunk_ids))
    if not ids:
        return
    table = fts_table_name(collection)
    for start in range(0, len(ids), _WRITE_BATCH_SIZE):
        batch = ids[start : start + _WRITE_BATCH_SIZE]
        placeholders = ",".join("?" for _ in batch)
        connection.execute(
            f'DELETE FROM "{table}" WHERE chunk_id IN ({placeholders})',
            batch,
        )


def _insert_fts_raw(
    connection: sqlite3.Connection,
    collection: str,
    rows: Sequence[tuple[str, str, str]],
) -> None:
    """Insert ``(chunk_id, body_tokens, heading_tokens)`` into an FTS table."""
    if not rows:
        return
    table = fts_table_name(collection)
    payload = [
        (body_tokens, heading, chunk_id)
        for chunk_id, body_tokens, heading in rows
    ]
    for start in range(0, len(payload), _WRITE_BATCH_SIZE):
        batch = payload[start : start + _WRITE_BATCH_SIZE]
        connection.executemany(
            f'INSERT INTO "{table}" (body, heading, chunk_id) VALUES (?, ?, ?)',
            batch,
        )


def _insert_fts_chunks(
    connection: sqlite3.Connection,
    collection: str,
    chunks: Sequence[Chunk],
) -> None:
    rows = [
        (
            chunk.chunk_id,
            index_tokens(chunk.text),
            heading_tokens(chunk.heading_path),
        )
        for chunk in chunks
    ]
    _insert_fts_raw(connection, collection, rows)


def _recompute_import_job_counts(
    connection: sqlite3.Connection,
    job_id: str,
) -> None:
    rows = connection.execute(
        "SELECT status FROM import_job_files WHERE job_id = ?",
        (job_id,),
    ).fetchall()
    statuses = [str(row["status"]) for row in rows]
    succeeded = statuses.count("ok")
    skipped = statuses.count("skipped")
    failed = statuses.count("failed")
    processed = succeeded + skipped + failed
    connection.execute(
        """
        UPDATE import_jobs
        SET total_files = ?, processed_files = ?,
            succeeded = ?, skipped = ?, failed = ?
        WHERE job_id = ?
        """,
        (len(statuses), processed, succeeded, skipped, failed, job_id),
    )


def _load_chunks_for_document(
    connection: sqlite3.Connection,
    document_id: str,
) -> list[Chunk]:
    rows = connection.execute(
        "SELECT * FROM chunks WHERE document_id = ? ORDER BY ordinal, chunk_id",
        (document_id,),
    ).fetchall()
    return [_chunk_from_row(row) for row in rows]


def _require_available(connection: sqlite3.Connection, collection: str) -> None:
    if connection.execute(
        "SELECT 1 FROM pending_collection_deletions WHERE collection = ?",
        (collection,),
    ).fetchone():
        raise CollectionDeletingError(f"collection {collection!r} is pending deletion")
