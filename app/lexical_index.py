"""Shared lexical tokenization and SQLite FTS5 helpers.

The index and the query side deliberately use the same tokenization function
(:func:`app.query.query_terms`): English identifiers are kept whole (with a
small plural normalization), while CJK runs are indexed as the full run plus
2- and 3-character n-grams.  The index stores a whitespace-separated token
string so FTS5's unicode61 tokenizer sees exactly the same terms as a BM25
query.

FTS tables are created per Chroma collection:
``chunks_fts_<sha256(collection)[:16]>``.  A collection can therefore never
match a row from another collection, even by a query-construction bug; the
table itself is the isolation boundary.  Only active chunks are stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import sqlite3
from typing import Iterable, Sequence

from app.query import query_terms


LEXICAL_INDEX_VERSION = "cjk-ngram-en-v1"
FTS_TOKENIZER = "unicode61 remove_diacritics 2"


@dataclass(frozen=True, slots=True)
class FtsMatch:
    """One BM25 lexical hit returned from a collection's FTS table."""

    chunk_id: str
    score: float


def fts_table_name(collection: str) -> str:
    """Return the deterministic, SQL-safe FTS table name for a collection."""
    digest = sha256(collection.encode("utf-8")).hexdigest()[:16]
    return f"chunks_fts_{digest}"


def index_tokens(text: str) -> str:
    """Return the canonical, whitespace-separated index token string."""
    return " ".join(sorted(query_terms(text)))


def heading_tokens(heading_path: Sequence[str]) -> str:
    """Tokenize a heading path consistently with body text."""
    if not heading_path:
        return ""
    return index_tokens(" > ".join(str(item) for item in heading_path))


def fts_match_query(text: str) -> str | None:
    """Build a safe FTS5 OR query from the shared lexical terms.

    Returns ``None`` when the text has no lexical terms so callers can skip
    the FTS query and fall back to an empty lexical candidate list.
    """
    tokens = sorted(query_terms(text))
    if not tokens:
        return None
    # Tokens come from a strict ASCII/CJK regex, so quoting is sufficient to
    # avoid FTS5 operator injection; double quotes are escaped defensively.
    terms = ['"' + token.replace('"', '""') + '"' for token in tokens]
    return " OR ".join(terms)


@lru_cache(maxsize=1)
def fts5_available() -> bool:
    """Return whether the current SQLite build can create an FTS5 table."""
    try:
        with sqlite3.connect(":memory:") as connection:
            connection.execute(
                "CREATE VIRTUAL TABLE _fts5_probe USING fts5(x)"
            )
        return True
    except sqlite3.Error:
        return False


def fts_search(
    connection: sqlite3.Connection,
    collection: str,
    query_text: str,
    *,
    limit: int,
    heading_weight: float = 0.2,
) -> list[FtsMatch]:
    """Run a collection-scoped BM25 query and return positive scores.

    FTS5's ``bm25()`` returns negative numbers where more negative is better;
    this helper negates the value so callers can use the same "higher is
    better" convention as the vector and linear scores.  Ordering is by
    descending positive score, then ascending ``chunk_id`` for deterministic
    ties.
    """
    if limit < 1:
        return []
    match = fts_match_query(query_text)
    if match is None:
        return []
    table = fts_table_name(collection)
    weight = max(0.0, min(1.0, float(heading_weight)))
    sql = (
        f'SELECT chunk_id, -bm25("{table}", 1.0, {weight:.6f}) AS score '
        f'FROM "{table}" WHERE "{table}" MATCH ? '
        "ORDER BY score DESC, chunk_id ASC LIMIT ?"
    )
    rows = connection.execute(sql, (match, int(limit))).fetchall()
    matches: list[FtsMatch] = []
    for row in rows:
        score = float(row[1])
        matches.append(
            FtsMatch(chunk_id=str(row[0]), score=max(0.0, score))
        )
    return matches


def insert_fts_rows(
    connection: sqlite3.Connection,
    collection: str,
    rows: Iterable[tuple[str, str, str]],
) -> None:
    """Insert ``(chunk_id, body_tokens, heading_token_string)`` rows."""
    table = fts_table_name(collection)
    payload = [
        (body_tokens, heading, chunk_id)
        for chunk_id, body_tokens, heading in rows
    ]
    if not payload:
        return
    connection.executemany(
        f'INSERT INTO "{table}" (body, heading, chunk_id) VALUES (?, ?, ?)',
        payload,
    )


def create_fts_table(
    connection: sqlite3.Connection,
    collection: str,
) -> None:
    """Create the collection's FTS table if it does not exist."""
    table = fts_table_name(collection)
    connection.execute(
        f'CREATE VIRTUAL TABLE IF NOT EXISTS "{table}" USING fts5('
        f"body, heading, chunk_id UNINDEXED, tokenize='{FTS_TOKENIZER}')"
    )


def drop_fts_table(
    connection: sqlite3.Connection,
    collection: str,
) -> None:
    """Drop the collection's FTS table if it exists."""
    table = fts_table_name(collection)
    connection.execute(f'DROP TABLE IF EXISTS "{table}"')
