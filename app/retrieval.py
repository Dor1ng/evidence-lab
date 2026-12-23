"""Hybrid retrieval service and trace creation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite
import re
from time import perf_counter
from typing import Any, Callable
from uuid import uuid4

from app.concurrency import InferenceLimiter, NullLimiter
from app.config import Settings
from app.embedder import Embedder
from app.lexical_index import fts5_available, fts_table_name
from app.metadata_store import MetadataStore
from app.models import Chunk, Document, RetrievalHit, RetrievalTrace
from app.query import (
    concept_score, expand_query, lexical_query, lexical_score, query_concepts,
)
from app.reranker import (
    CrossEncoderScorer,
    RerankerSpec,
    configured_scorer_metadata,
    get_cached_reranker,
)
from app.vector_store import VectorMatch, VectorStore


@dataclass(frozen=True)
class LexicalMatch:
    """One metadata-backed lexical candidate."""

    chunk_id: str
    score: float


@dataclass(frozen=True)
class _Candidate:
    chunk: Chunk
    document: Document
    vector_score: float | None
    vector_rank: int | None
    lexical_score: float
    lexical_rank: int | None

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id


@dataclass(frozen=True)
class _RerankOutcome:
    """Reranked order plus enough detail to audit every ranking stage."""

    hits: list[tuple[_Candidate, float]]
    after_rerank: list[tuple[_Candidate, float]]
    info: dict[str, object]


class RetrievalService:
    """Retrieve ranked chunks and persist a complete retrieval trace."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedder: Embedder,
        metadata_store: MetadataStore,
        vector_store: VectorStore,
        reranker: CrossEncoderScorer | None = None,
        limiter: InferenceLimiter | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.metadata_store = metadata_store
        self.vector_store = vector_store
        self.reranker = reranker
        self.limiter = limiter

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        persist: bool = True,
        queue_ms: float = 0.0,
        progress: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> RetrievalTrace:
        """Return hybrid candidates, selected context, and one trace."""
        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be empty")
        expanded_query = expand_query(normalized_query)
        lexical_text = lexical_query(normalized_query)

        returned_hit_limit = self.settings.top_k if top_k is None else top_k
        if returned_hit_limit < 1:
            raise ValueError("top_k must be at least 1")

        started_at = perf_counter()
        collection = self.vector_store.collection_name
        self.metadata_store.require_available(collection)
        mapped = self.metadata_store.has_collection(collection)
        use_fts, backend_fallback_reason = self._resolve_lexical_backend(mapped)
        if use_fts and self.settings.fts_ranking_mode == "bilingual":
            groups = query_concepts(normalized_query)
            terms = dict.fromkeys(t for g in groups for t in g if t.isascii())
            lexical_text = " ".join([lexical_text, *terms])
        trace = RetrievalTrace(
            trace_id=f"trace_{uuid4().hex}",
            query=normalized_query,
            collection=self.vector_store.collection_name,
            config={
                "top_k": returned_hit_limit,
                "context_k": self.settings.context_k,
                "embedding_model": self.settings.embedding_model,
                "rerank_mode": self.settings.rerank_mode,
                "rerank_model": self.settings.rerank_model,
                "rerank_model_revision": self.settings.rerank_model_revision,
                "rerank_max_length": self.settings.rerank_max_length,
                "rerank_batch_size": self.settings.rerank_batch_size,
                "rerank_device": self.settings.rerank_device,
                "rerank_local_files_only": (
                    self.settings.rerank_local_files_only
                ),
                "rerank_fallback": self.settings.rerank_fallback,
                "rerank_vector_weight": self.settings.rerank_vector_weight,
                "rerank_lexical_weight": self.settings.rerank_lexical_weight,
                "lexical_recall_enabled": self.settings.lexical_recall_enabled,
                "lexical_heading_weight": self.settings.lexical_heading_weight,
                "source_diversity_penalty": (
                    self.settings.source_diversity_penalty
                ),
                "context_dedup_enabled": self.settings.context_dedup_enabled,
                "rrf_k": self.settings.rrf_k,
                "evidence_gate_enabled": self.settings.evidence_gate_enabled,
                "evidence_gate_score_source": (
                    self.settings.evidence_gate_score_source
                ),
                "evidence_gate_low_threshold": (
                    self.settings.evidence_gate_low_threshold
                ),
                "evidence_gate_high_threshold": (
                    self.settings.evidence_gate_high_threshold
                ),
                "evidence_gate_vector_low_threshold": (
                    self.settings.evidence_gate_vector_low_threshold
                ),
                "evidence_gate_vector_high_threshold": (
                    self.settings.evidence_gate_vector_high_threshold
                ),
                "evidence_gate_cross_encoder_low_threshold": (
                    self.settings.evidence_gate_cross_encoder_low_threshold
                ),
                "evidence_gate_cross_encoder_high_threshold": (
                    self.settings.evidence_gate_cross_encoder_high_threshold
                ),
                "evidence_gate_threshold_version": (
                    self.settings.evidence_gate_threshold_version
                ),
                "query_expansion": expanded_query,
                "lexical_query": lexical_text,
                "retrieval_index_mode": self.settings.retrieval_index_mode,
                "lexical_backend": (
                    (
                        f"fts5_bm25+{self.settings.fts_ranking_mode}"
                        if self.settings.fts_ranking_mode != "bm25"
                        else "fts5_bm25"
                    )
                    if use_fts
                    else "legacy_coverage"
                ),
                "fts_shortlist_size": (
                    self.settings.fts_shortlist_size if use_fts else None
                ),
                "fts_ranking_mode": (
                    self.settings.fts_ranking_mode if use_fts else None
                ),
                "fts_heading_weight": (
                    self.settings.lexical_heading_weight if use_fts else None
                ),
                "fts_table": (
                    fts_table_name(collection) if use_fts else None
                ),
                "collection_mapping_used": mapped,
                "candidate_metadata_batch": mapped,
                "backend_fallback_reason": backend_fallback_reason,
            },
            model=self.settings.embedding_model,
        )

        timings: dict[str, float] = {"queue": float(queue_ms)}
        cache_meta: dict[str, object] | None = None
        limiter = self.limiter or NullLimiter()
        candidate_pool_size = 0
        vector_filter_mode: str | None = None
        vector_overfetch_count = 0
        collection_active_count = 0
        vector_store_count = 0
        _emit(progress, "retrieve", "started", {"queue_ms": float(queue_ms)})
        try:
            _emit(progress, "embedding", "started", {})
            embed_started = perf_counter()
            with limiter.embedding_slot() as embedding_wait:
                query_embedding = self.embedder.embed_query(expanded_query)
            timings["query_embedding"] = (
                perf_counter() - embed_started
            ) * 1000.0
            timings["embedding_wait"] = float(embedding_wait)
            cache_meta = getattr(self.embedder, "last_query_meta", None)
            if isinstance(cache_meta, dict):
                cache_meta = dict(cache_meta)
            _emit(
                progress,
                "embedding",
                "completed",
                {
                    "elapsed_ms": timings["query_embedding"],
                    "wait_ms": timings["embedding_wait"],
                },
            )

            _emit(progress, "vector", "started", {})
            vector_started = perf_counter()
            vector_store_count = self.vector_store.count()
            if mapped:
                collection_active_count = (
                    self.metadata_store.count_active_chunks(collection)
                )
                candidate_pool_size = _candidate_pool_size(
                    returned_hit_limit,
                    collection_active_count,
                    self.settings.candidate_pool_size,
                )
                (
                    matches,
                    vector_filter_mode,
                    vector_overfetch_count,
                ) = self._vector_search_scoped(
                    query_embedding,
                    candidate_pool_size,
                    collection=collection,
                    active_count=collection_active_count,
                    chroma_count=vector_store_count,
                )
            else:
                collection_count = vector_store_count
                candidate_pool_size = _candidate_pool_size(
                    returned_hit_limit,
                    collection_count,
                    self.settings.candidate_pool_size,
                )
                matches = (
                    self.vector_store.search(
                        query_embedding,
                        top_k=candidate_pool_size,
                    )
                    if collection_count
                    else []
                )
            timings["vector_recall"] = (
                perf_counter() - vector_started
            ) * 1000.0
            _emit(
                progress,
                "vector",
                "completed",
                {"elapsed_ms": timings["vector_recall"]},
            )

            lexical_stage = "bm25" if use_fts else "lexical"
            _emit(progress, lexical_stage, "started", {})
            lexical_started = perf_counter()
            if use_fts:
                lexical_matches = self._lexical_candidates_fts(
                    lexical_text,
                    candidate_pool_size,
                    collection=collection,
                )
            else:
                collection_chunk_ids = (
                    self.metadata_store.active_chunk_ids(collection)
                    if mapped else self.vector_store.list_chunk_ids()
                )
                lexical_matches = self._lexical_candidates(
                    lexical_text,
                    candidate_pool_size,
                    allowed_chunk_ids=collection_chunk_ids,
                )
            records = None
            if mapped:
                records = self.metadata_store.get_chunks_with_documents_by_ids(
                    [match.chunk_id for match in matches]
                    + [match.chunk_id for match in lexical_matches],
                    collection=collection,
                )
            timings["lexical_recall"] = (
                perf_counter() - lexical_started
            ) * 1000.0
            _emit(
                progress,
                lexical_stage,
                "completed",
                {
                    "elapsed_ms": timings["lexical_recall"],
                    "candidates": len(lexical_matches),
                },
            )

            (
                raw_hits,
                reranked_hits,
                errors,
                rerank_info,
            ) = self._build_hits(
                matches,
                lexical_matches,
                candidate_pool_size=candidate_pool_size,
                query=normalized_query,
                records=records,
                timings=timings,
                progress=progress,
                limiter=limiter,
            )
        except Exception as exc:
            timings["retrieval_total"] = (perf_counter() - started_at) * 1000.0
            trace = trace.model_copy(
                update={
                    "config": {
                        **trace.config,
                        "candidate_pool_size": candidate_pool_size,
                        "timings_ms": timings,
                    },
                    "timings_ms": timings,
                    "latency_ms": (perf_counter() - started_at) * 1000,
                    "errors": [f"retrieval_error:{exc}"],
                }
            )
            _emit(
                progress,
                "retrieve",
                "failed",
                {"error": str(exc), "trace_id": trace.trace_id},
            )
            if persist:
                self.metadata_store.save_trace(trace)
            raise

        _emit(progress, "context", "started", {})
        context_started = perf_counter()
        candidate_hits = reranked_hits[:returned_hit_limit]
        selected_hits = _select_context(
            candidate_hits,
            self.settings.context_k,
            deduplicate=self.settings.context_dedup_enabled,
        )
        timings["context_selection"] = (
            perf_counter() - context_started
        ) * 1000.0
        _emit(
            progress,
            "context",
            "completed",
            {"elapsed_ms": timings["context_selection"]},
        )
        ranking_stages = {
            "after_merge": [
                hit.chunk.chunk_id for hit in raw_hits
            ],
            "after_rerank": list(rerank_info.get("after_rerank", [])),
            "after_source_penalty": list(
                rerank_info.get("after_source_penalty", [])
            ),
            "after_context_selection": [
                hit.chunk.chunk_id for hit in selected_hits
            ],
        }
        trace = trace.model_copy(
            update={
                "config": {
                    **trace.config,
                    "candidate_pool_size": candidate_pool_size,
                    "vector_candidates": len(matches),
                    "lexical_candidates": len(lexical_matches),
                    "merged_candidates": len(raw_hits),
                    "collection_active_chunks": collection_active_count,
                    "vector_active_filter": vector_filter_mode,
                    "vector_overfetch_count": vector_overfetch_count,
                    "vector_store_count": vector_store_count,
                    "effective_rerank_mode": rerank_info[
                        "effective_mode"
                    ],
                    "rerank_fallback": rerank_info["fallback"],
                    "rerank_fallback_reason": rerank_info[
                        "fallback_reason"
                    ],
                    "rerank_scorer": rerank_info["scorer"],
                    "ranking_stages": ranking_stages,
                    "linear_reference": rerank_info.get(
                        "linear_reference"
                    ),
                    "timings_ms": timings,
                    "query_embedding_cache": cache_meta,
                    "embedding_wait_ms": timings.get("embedding_wait"),
                    "rerank_wait_ms": rerank_info.get("rerank_wait_ms"),
                },
                "raw_candidates": raw_hits,
                "reranked_hits": reranked_hits,
                "candidate_hits": candidate_hits,
                "selected_hits": selected_hits,
                "rerank": rerank_info,
                "timings_ms": timings,
                "latency_ms": (perf_counter() - started_at) * 1000,
                "errors": errors,
            }
        )
        timings["retrieval_total"] = trace.latency_ms
        trace = trace.model_copy(
            update={
                "timings_ms": timings,
                "config": {**trace.config, "timings_ms": timings},
            }
        )
        _emit(
            progress,
            "retrieve",
            "completed",
            {
                "elapsed_ms": trace.latency_ms,
                "trace_id": trace.trace_id,
            },
        )
        if persist:
            self.metadata_store.save_trace(trace)
        return trace

    def _build_hits(
        self,
        vector_matches: list[VectorMatch],
        lexical_matches: list[LexicalMatch],
        *,
        candidate_pool_size: int,
        query: str,
        records: dict[str, tuple[Chunk, Document]] | None = None,
        timings: dict[str, float] | None = None,
        progress: Callable[[str, str, dict[str, Any]], None] | None = None,
        limiter: Any | None = None,
    ) -> tuple[
        list[RetrievalHit],
        list[RetrievalHit],
        list[str],
        dict[str, object],
    ]:
        merge_started = perf_counter()
        _emit(progress, "merge", "started", {})
        errors: list[str] = []
        vector_scores = {
            match.chunk_id: match.score for match in vector_matches
        }
        vector_ranks = {
            match.chunk_id: rank
            for rank, match in enumerate(vector_matches, start=1)
        }
        lexical_scores = {
            match.chunk_id: match.score for match in lexical_matches
        }
        lexical_ranks = {
            match.chunk_id: rank
            for rank, match in enumerate(lexical_matches, start=1)
        }

        chunk_documents = (
            records
            if records is not None
            else {
                chunk.chunk_id: (chunk, document)
                for chunk, document in (
                    self.metadata_store.list_chunks_with_documents()
                )
            }
        )
        candidate_ids = set(vector_scores) | set(lexical_scores)
        candidates: list[_Candidate] = []
        for chunk_id in candidate_ids:
            records = chunk_documents.get(chunk_id)
            if records is None:
                errors.append(f"missing_chunk:{chunk_id}")
                continue
            chunk, document = records
            candidates.append(
                _Candidate(
                    chunk=chunk,
                    document=document,
                    vector_score=vector_scores.get(chunk_id),
                    vector_rank=vector_ranks.get(chunk_id),
                    lexical_score=lexical_scores.get(chunk_id, 0.0),
                    lexical_rank=lexical_ranks.get(chunk_id),
                )
            )

        candidates.sort(
            key=lambda candidate: (
                -_candidate_merge_score(candidate, self.settings.rrf_k),
                -(candidate.vector_score or 0.0),
                -candidate.lexical_score,
                candidate.chunk_id,
            )
        )
        candidates = candidates[:candidate_pool_size]
        if timings is not None:
            timings["candidate_merge"] = (
                perf_counter() - merge_started
            ) * 1000.0
        _emit(
            progress,
            "merge",
            "completed",
            {"elapsed_ms": timings.get("candidate_merge", 0.0) if timings else 0.0},
        )
        if not candidates:
            if timings is not None:
                timings["rerank"] = 0.0
                timings["rerank_wait"] = 0.0
            _emit(progress, "rerank", "skipped", {"reason": "empty_candidates"})
            return [], [], errors, self._empty_rerank_info()

        raw_hits = [
            _candidate_to_hit(
                candidate,
                rank=rank,
                merge_constant=self.settings.rrf_k,
                score=_candidate_merge_score(
                    candidate,
                    self.settings.rrf_k,
                ),
            )
            for rank, candidate in enumerate(candidates, start=1)
        ]
        _emit(progress, "rerank", "started", {})
        rerank_started = perf_counter()
        outcome = self._rerank(candidates, query=query, limiter=limiter)
        info = outcome.info
        if timings is not None:
            timings["rerank"] = (perf_counter() - rerank_started) * 1000.0
            timings["rerank_wait"] = float(
                info.get("rerank_wait_ms", 0.0) or 0.0
            )
        _emit(
            progress,
            "rerank",
            "completed",
            {
                "elapsed_ms": timings.get("rerank", 0.0) if timings else 0.0,
                "effective_mode": info.get("effective_mode"),
            },
        )
        after_rerank_ranks = {
            candidate.chunk_id: rank
            for rank, (candidate, _score) in enumerate(
                outcome.after_rerank,
                start=1,
            )
        }
        source_penalty_ranks = {
            candidate.chunk_id: rank
            for rank, (candidate, _score) in enumerate(
                outcome.hits,
                start=1,
            )
        }
        raw_scores = info.get("raw_scores", {})
        linear_scores = info.get("linear_scores", {})
        linear_ranks = info.get("linear_ranks", {})
        if not isinstance(raw_scores, dict):
            raw_scores = {}
        if not isinstance(linear_scores, dict):
            linear_scores = {}
        if not isinstance(linear_ranks, dict):
            linear_ranks = {}

        effective_mode = str(info["effective_mode"])
        requested_mode = str(info["requested_mode"])
        fallback = bool(info["fallback"])
        retriever = _retriever_label(
            self.settings,
            effective_mode=effective_mode,
            fallback=fallback,
        )
        reranked_hits = [
            _candidate_to_hit(
                candidate,
                rank=index,
                merge_constant=self.settings.rrf_k,
                score=score,
                retriever=retriever,
                extra_metadata={
                    "rerank_mode": effective_mode,
                    "requested_rerank_mode": requested_mode,
                    "rerank_fallback": fallback,
                    "rerank_raw_score": raw_scores.get(
                        candidate.chunk_id,
                        score,
                    ),
                    "rerank_score": score,
                    "rerank_rank": after_rerank_ranks[
                        candidate.chunk_id
                    ],
                    "source_penalty_rank": source_penalty_ranks[
                        candidate.chunk_id
                    ],
                    "linear_score": linear_scores.get(
                        candidate.chunk_id
                    ),
                    "linear_rank": linear_ranks.get(candidate.chunk_id),
                },
            )
            for index, (candidate, score) in enumerate(
                outcome.hits,
                start=1,
            )
        ]
        return raw_hits, reranked_hits, errors, info

    def _resolve_lexical_backend(self, mapped: bool) -> tuple[bool, str | None]:
        """Choose FTS5 or the legacy full-scan path for this request.

        ``auto`` only takes the new path when this collection has a mapping
        row and a built FTS table; unmigrated collections and manual test
        fixtures keep the legacy behavior.  Explicit ``fts`` refuses to fall
        back silently: it rebuilds a missing FTS table from the mapping, and
        errors when the collection was never migrated.  ``legacy`` always
        forces the old path for a controlled A/B comparison.
        """
        mode = self.settings.retrieval_index_mode
        collection = self.vector_store.collection_name
        if mode == "legacy":
            return False, "forced_legacy"
        if mode == "fts":
            if not mapped:
                raise RuntimeError(
                    "retrieval_index_mode=fts requires a migrated collection "
                    f"mapping for {collection!r}; run the migration tool first"
                )
            if not fts5_available():
                raise RuntimeError(
                    "retrieval_index_mode=fts requires SQLite FTS5 support"
                )
            if not self.metadata_store.fts_table_exists(collection):
                self.metadata_store.rebuild_fts(collection)
            return True, None
        # auto
        if not mapped:
            return False, "collection_not_migrated"
        if not fts5_available():
            return False, "fts5_unavailable"
        if not self.metadata_store.fts_table_exists(collection):
            return False, "fts_table_missing"
        return True, None

    def _vector_search_scoped(
        self,
        query_embedding: list[float],
        candidate_pool_size: int,
        *,
        collection: str,
        active_count: int,
        chroma_count: int,
    ) -> tuple[list[VectorMatch], str, int]:
        """Vector search filtered to active members of one collection.

        The Chroma metadata ``active`` flag is the fast path.  If it is stale
        or absent (for example a manually created mapping), the method
        overfetches and filters through the SQLite collection mapping so the
        candidate pool is still filled without ever loading all chunk text.
        """
        if candidate_pool_size < 1 or active_count < 1 or chroma_count < 1:
            return [], "empty", 0
        target = min(candidate_pool_size, active_count, chroma_count)
        try:
            hits = self.vector_store.search(
                query_embedding,
                top_k=target,
                where={"active": True},
            )
        except Exception:
            hits = []
        # A stale positive flag must not consume a candidate slot.
        if hits:
            active = self.metadata_store.active_chunk_ids(
                collection, [hit.chunk_id for hit in hits],
            )
            hits = [hit for hit in hits if hit.chunk_id in active]
        if len(hits) >= target:
            return hits[:target], "metadata_active", 0

        # Stale/missing active metadata: overfetch a bounded window and keep
        # only IDs that SQLite still maps as active in this collection.
        overfetch = min(
            chroma_count,
            max(target * 4, target + 20),
        )
        wide = self.vector_store.search(query_embedding, top_k=overfetch)
        allowed = self.metadata_store.active_chunk_ids(
            collection, [match.chunk_id for match in wide],
        )
        filtered = [
            match for match in wide if match.chunk_id in allowed
        ]
        merged: list[VectorMatch] = []
        seen: set[str] = set()
        for match in [*hits, *filtered]:
            if match.chunk_id in seen:
                continue
            merged.append(match)
            seen.add(match.chunk_id)
            if len(merged) >= target:
                break
        return merged, "sqlite_overfetch_fallback", len(wide)

    def _lexical_candidates_fts(
        self,
        query: str,
        limit: int,
        *,
        collection: str,
    ) -> list[LexicalMatch]:
        """BM25 lexical candidates from the collection's own FTS table."""
        if not self.settings.lexical_recall_enabled or limit < 1:
            return []
        shortlist = self.metadata_store.fts_search(
            collection,
            query,
            limit=self.settings.fts_shortlist_size,
            heading_weight=self.settings.lexical_heading_weight,
        )
        if not shortlist:
            return []
        if self.settings.fts_ranking_mode == "bm25":
            return [
                LexicalMatch(chunk_id=match.chunk_id, score=match.score)
                for match in shortlist[:limit]
            ]

        # Quality-preserving two-stage lexical ranking: FTS5 BM25 is the
        # collection-scoped shortlist, then the existing equal-weight
        # body/heading coverage score orders the BM25 candidates.  Pure BM25
        # over-rewards rare n-grams and length-normalizes short technical
        # chunks; the A/B remains available via fts_ranking_mode=bm25.
        records = self.metadata_store.get_chunks_with_documents_by_ids(
            [match.chunk_id for match in shortlist],
            collection=collection,
        )
        heading_weight = self.settings.lexical_heading_weight
        scored: list[LexicalMatch] = []
        groups = (
            query_concepts(query) if self.settings.fts_ranking_mode == "bilingual" else ()
        )
        for match in shortlist:
            pair = records.get(match.chunk_id)
            if pair is None:
                continue
            chunk, _document = pair
            body = lexical_score(query, chunk.text)
            heading = lexical_score(query, " > ".join(chunk.heading_path))
            combined = (1.0 - heading_weight) * body + heading_weight * heading
            if groups:
                combined = 0.5 * combined + 0.5 * concept_score(groups, chunk.text)
            if combined > 0:
                scored.append(
                    LexicalMatch(
                        chunk_id=match.chunk_id,
                        score=combined,
                    )
                )
        scored.sort(key=lambda item: (-item.score, item.chunk_id))
        return scored[:limit]

    def _lexical_candidates(
        self,
        query: str,
        limit: int,
        *,
        allowed_chunk_ids: set[str],
    ) -> list[LexicalMatch]:
        if not self.settings.lexical_recall_enabled or limit < 1:
            return []

        scored: list[LexicalMatch] = []
        heading_weight = self.settings.lexical_heading_weight
        for chunk, _document in self.metadata_store.list_chunks_with_documents():
            if chunk.chunk_id not in allowed_chunk_ids:
                continue
            body_score = lexical_score(query, chunk.text)
            heading_score = lexical_score(
                query,
                " > ".join(chunk.heading_path),
            )
            combined = (
                (1.0 - heading_weight) * body_score
                + heading_weight * heading_score
            )
            if combined > 0:
                scored.append(
                    LexicalMatch(
                        chunk_id=chunk.chunk_id,
                        score=combined,
                    )
                )

        scored.sort(key=lambda match: (-match.score, match.chunk_id))
        return scored[:limit]

    def _rerank(
        self,
        candidates: list[_Candidate],
        *,
        query: str,
        limiter: Any | None = None,
    ) -> _RerankOutcome:
        requested_mode = self.settings.rerank_mode
        rerank_wait_ms = 0.0
        linear_scores = _linear_scores(candidates, self.settings)
        linear_after_rerank = _sort_scored(candidates, linear_scores)
        linear_after_penalty, _ = _maybe_apply_source_penalty(
            linear_after_rerank,
            penalty=self.settings.source_diversity_penalty,
        )
        linear_reference = {
            "after_rerank": [
                candidate.chunk_id
                for candidate, _score in linear_after_rerank
            ],
            "after_source_penalty": [
                candidate.chunk_id
                for candidate, _score in linear_after_penalty
            ],
        }
        linear_ranks = {
            candidate.chunk_id: rank
            for rank, (candidate, _score) in enumerate(
                linear_after_penalty,
                start=1,
            )
        }

        effective_mode = requested_mode
        fallback = False
        fallback_reason: str | None = None
        skipped_reason: str | None = None
        scorer_metadata: dict[str, object] | None = None
        penalty_applied = False
        raw_scores: dict[str, float]
        after_rerank: list[tuple[_Candidate, float]]
        hits: list[tuple[_Candidate, float]]

        if requested_mode == "none":
            raw_scores = {
                candidate.chunk_id: _candidate_merge_score(
                    candidate,
                    self.settings.rrf_k,
                )
                for candidate in candidates
            }
            after_rerank = _sort_scored(candidates, raw_scores)
            hits = after_rerank
        elif requested_mode == "rrf":
            raw_scores = _rrf_scores(candidates, self.settings.rrf_k)
            after_rerank = _sort_scored(candidates, raw_scores)
            hits, penalty_applied = _maybe_apply_source_penalty(
                after_rerank,
                penalty=self.settings.source_diversity_penalty,
            )
        elif requested_mode == "linear":
            raw_scores = linear_scores
            after_rerank = linear_after_rerank
            hits, penalty_applied = _maybe_apply_source_penalty(
                after_rerank,
                penalty=self.settings.source_diversity_penalty,
            )
        elif requested_mode == "cross_encoder":
            try:
                scorer = self._resolve_reranker()
                scorer_metadata = dict(scorer.metadata)
                scorer_metadata.setdefault("loaded", True)
                active_limiter = limiter or NullLimiter()
                with active_limiter.reranker_slot() as rerank_wait_ms:
                    raw_scores = _score_with_cross_encoder(
                        scorer,
                        query=query,
                        candidates=candidates,
                    )
                after_rerank = _sort_scored(candidates, raw_scores)
                hits, penalty_applied = _maybe_apply_source_penalty(
                    after_rerank,
                    penalty=self.settings.source_diversity_penalty,
                )
                effective_mode = "cross_encoder"
            except Exception as exc:
                reason = _failure_reason(exc)
                if self.settings.rerank_fallback == "error":
                    raise RuntimeError(
                        f"cross_encoder unavailable: {reason}"
                    ) from exc
                fallback = True
                fallback_reason = reason
                effective_mode = "linear"
                raw_scores = linear_scores
                after_rerank = linear_after_rerank
                hits = linear_after_penalty
                penalty_applied = self.settings.source_diversity_penalty > 0
                if scorer_metadata is None:
                    scorer_metadata = configured_scorer_metadata(
                        self.settings
                    )
                scorer_metadata = {
                    **scorer_metadata,
                    "loaded": False,
                    "error": reason,
                }
        else:  # pragma: no cover - guarded by Settings validation
            raise ValueError(f"unsupported rerank_mode: {requested_mode}")

        info: dict[str, object] = {
            "requested_mode": requested_mode,
            "effective_mode": effective_mode,
            "fallback": fallback,
            "fallback_reason": fallback_reason,
            "skipped_reason": skipped_reason,
            "scorer": scorer_metadata,
            "source_penalty": self.settings.source_diversity_penalty,
            "source_penalty_applied": penalty_applied,
            "rerank_wait_ms": rerank_wait_ms,
            "candidate_count": len(candidates),
            "raw_scores": raw_scores,
            "linear_scores": linear_scores,
            "linear_ranks": linear_ranks,
            "after_rerank": [
                candidate.chunk_id
                for candidate, _score in after_rerank
            ],
            "after_source_penalty": [
                candidate.chunk_id
                for candidate, _score in hits
            ],
            "linear_reference": linear_reference,
        }
        return _RerankOutcome(
            hits=hits,
            after_rerank=after_rerank,
            info=info,
        )

    def _resolve_reranker(self) -> CrossEncoderScorer:
        if self.reranker is None:
            self.reranker = get_cached_reranker(
                RerankerSpec.from_settings(self.settings)
            )
        return self.reranker

    def _empty_rerank_info(self) -> dict[str, object]:
        requested_mode = self.settings.rerank_mode
        return {
            "requested_mode": requested_mode,
            # No candidate was scored, so no reranker actually took effect.
            "effective_mode": "none",
            "fallback": False,
            "fallback_reason": None,
            "skipped_reason": "empty_candidates",
            "scorer": None,
            "source_penalty": self.settings.source_diversity_penalty,
            "source_penalty_applied": False,
            "rerank_wait_ms": 0.0,
            "candidate_count": 0,
            "raw_scores": {},
            "linear_scores": {},
            "linear_ranks": {},
            "after_rerank": [],
            "after_source_penalty": [],
            "linear_reference": {
                "after_rerank": [],
                "after_source_penalty": [],
            },
        }


def _emit(
    progress: Callable[[str, str, dict[str, Any]], None] | None,
    stage: str,
    status: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """Invoke a progress callback without letting observer bugs break retrieval."""
    if progress is None:
        return
    try:
        progress(stage, status, extra or {})
    except Exception:
        pass


def _candidate_merge_score(candidate: _Candidate, rrf_k: int) -> float:
    score = 0.0
    if candidate.vector_rank is not None:
        score += 1.0 / (rrf_k + candidate.vector_rank)
    if candidate.lexical_rank is not None:
        score += 1.0 / (rrf_k + candidate.lexical_rank)
    return score


def _rrf_scores(
    candidates: list[_Candidate],
    rrf_k: int,
) -> dict[str, float]:
    fallback_rank = len(candidates) + 1
    scores: dict[str, float] = {}
    for candidate in candidates:
        vector_rank = candidate.vector_rank or fallback_rank
        lexical_rank = candidate.lexical_rank or fallback_rank
        scores[candidate.chunk_id] = (
            1.0 / (rrf_k + vector_rank)
            + 1.0 / (rrf_k + lexical_rank)
        )
    return scores


def _linear_scores(
    candidates: list[_Candidate],
    settings: Settings,
) -> dict[str, float]:
    vector_scores = {
        candidate.chunk_id: candidate.vector_score
        for candidate in candidates
        if candidate.vector_score is not None
    }
    lexical_scores = {
        candidate.chunk_id: candidate.lexical_score
        for candidate in candidates
    }
    normalized_vectors = _normalize_scores(vector_scores)
    normalized_lexical = _normalize_scores(lexical_scores)
    return {
        candidate.chunk_id: (
            settings.rerank_vector_weight
            * normalized_vectors.get(candidate.chunk_id, 0.0)
            + settings.rerank_lexical_weight
            * normalized_lexical.get(candidate.chunk_id, 0.0)
        )
        for candidate in candidates
    }


def _sort_scored(
    candidates: list[_Candidate],
    scores: dict[str, float],
) -> list[tuple[_Candidate, float]]:
    scored = [
        (candidate, scores[candidate.chunk_id])
        for candidate in candidates
    ]
    scored.sort(
        key=lambda item: (
            -item[1],
            -(item[0].vector_score or 0.0),
            -item[0].lexical_score,
            item[0].chunk_id,
        )
    )
    return scored


def _maybe_apply_source_penalty(
    scored: list[tuple[_Candidate, float]],
    *,
    penalty: float,
) -> tuple[list[tuple[_Candidate, float]], bool]:
    if penalty <= 0:
        return scored, False
    return _diversify_by_source(scored, penalty=penalty), True


def _score_with_cross_encoder(
    scorer: CrossEncoderScorer,
    *,
    query: str,
    candidates: list[_Candidate],
) -> dict[str, float]:
    passages = [candidate.chunk.text for candidate in candidates]
    values = scorer.score(query, passages)
    if len(values) != len(candidates):
        raise ValueError(
            "cross-encoder returned "
            f"{len(values)} scores for {len(candidates)} candidates"
        )
    scores: dict[str, float] = {}
    for candidate, value in zip(candidates, values, strict=True):
        score = float(value)
        if not isfinite(score):
            raise ValueError(
                "cross-encoder returned a non-finite score for "
                f"{candidate.chunk_id}"
            )
        scores[candidate.chunk_id] = score
    return scores


def _failure_reason(exc: Exception) -> str:
    reason = f"{type(exc).__name__}: {exc}".strip()
    return reason[:500]


def _retriever_label(
    settings: Settings,
    *,
    effective_mode: str,
    fallback: bool,
) -> str:
    if effective_mode == "none":
        return (
            "vector"
            if not settings.lexical_recall_enabled
            else "hybrid-merge"
        )
    return f"hybrid-{effective_mode}"


def _candidate_to_hit(
    candidate: _Candidate,
    *,
    rank: int,
    merge_constant: int,
    score: float,
    retriever: str = "hybrid-candidate",
    extra_metadata: dict[str, object] | None = None,
) -> RetrievalHit:
    metadata: dict[str, object] = {
        "source": candidate.document.source,
        "title": candidate.document.title or "",
        "vector_rank": candidate.vector_rank,
        "lexical_rank": candidate.lexical_rank,
        "vector_score": candidate.vector_score,
        "lexical_score": candidate.lexical_score,
        "merge_score": _candidate_merge_score(
            candidate,
            merge_constant,
        ),
        "candidate_sources": [
            name
            for name, present in (
                ("vector", candidate.vector_rank is not None),
                ("lexical", candidate.lexical_rank is not None),
            )
            if present
        ],
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return RetrievalHit(
        chunk=candidate.chunk,
        score=score,
        rank=rank,
        retriever=retriever,
        metadata=metadata,
    )


def _select_context(
    hits: list[RetrievalHit],
    limit: int,
    *,
    deduplicate: bool,
) -> list[RetrievalHit]:
    if not deduplicate:
        return hits[:limit]

    selected: list[RetrievalHit] = []
    seen: set[str] = set()
    for hit in hits:
        fingerprint = _text_fingerprint(hit.chunk.text)
        if fingerprint in seen:
            continue
        selected.append(hit)
        seen.add(fingerprint)
        if len(selected) == limit:
            break

    if len(selected) < limit:
        selected_ids = {hit.chunk.chunk_id for hit in selected}
        selected.extend(
            hit
            for hit in hits
            if hit.chunk.chunk_id not in selected_ids
        )
    return selected[:limit]


def _diversify_by_source(
    scored: list[tuple[_Candidate, float]],
    *,
    penalty: float,
) -> list[tuple[_Candidate, float]]:
    remaining = list(scored)
    selected: list[tuple[_Candidate, float]] = []
    source_counts: Counter[str] = Counter()

    while remaining:
        best_index = max(
            range(len(remaining)),
            key=lambda index: (
                remaining[index][1]
                - penalty * source_counts[remaining[index][0].document.source],
                remaining[index][1],
                remaining[index][0].chunk_id,
            ),
        )
        candidate, score = remaining.pop(best_index)
        selected.append((candidate, score))
        source_counts[candidate.document.source] += 1
    return selected


def _text_fingerprint(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _candidate_pool_size(
    returned_hit_limit: int,
    collection_count: int,
    configured_size: int | None,
) -> int:
    if configured_size is not None:
        return min(configured_size, collection_count)
    return min(max(returned_hit_limit * 4, 20), collection_count)


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    minimum = min(scores.values())
    maximum = max(scores.values())
    if maximum == minimum:
        return {key: 1.0 for key in scores}
    return {
        key: (value - minimum) / (maximum - minimum)
        for key, value in scores.items()
    }
