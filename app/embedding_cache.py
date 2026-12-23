"""Bounded query-embedding cache with single-flight duplicate suppression."""

from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
import json
from threading import Event, Lock, local
from typing import Any, Callable, Sequence


EmbeddingVector = list[float]


class EmbeddingCache:
    """LRU cache for query embeddings keyed by model/preprocess/actual input.

    Concurrent requests for the same key are coalesced: one caller computes
    while others wait for the same result and count as ``coalesced``.  The
    cache is bounded by entry count, so a stream of distinct queries cannot
    grow memory without bound.
    """

    def __init__(
        self,
        *,
        max_entries: int,
        model_version: str,
        preprocess_version: str,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.max_entries = max_entries
        self.model_version = model_version
        self.preprocess_version = preprocess_version
        self._lock = Lock()
        self._entries: OrderedDict[str, EmbeddingVector] = OrderedDict()
        self._inflight: dict[str, Event] = {}
        self._errors: dict[str, Exception] = {}
        self._stats = {
            "hits": 0,
            "misses": 0,
            "coalesced": 0,
            "evictions": 0,
            "errors": 0,
        }

    def key_for(self, text: str) -> str:
        payload = json.dumps(
            {
                "model_version": self.model_version,
                "preprocess_version": self.preprocess_version,
                "input": text,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return sha256(payload.encode("utf-8")).hexdigest()

    def get_or_compute(
        self,
        text: str,
        compute: Callable[[], EmbeddingVector],
    ) -> tuple[EmbeddingVector, dict[str, Any]]:
        key = self.key_for(text)
        while True:
            with self._lock:
                cached = self._entries.get(key)
                if cached is not None:
                    self._entries.move_to_end(key)
                    self._stats["hits"] += 1
                    return list(cached), {
                        "cache_hit": True,
                        "cache_key": key[:16],
                        "coalesced": False,
                    }
                existing_event = self._inflight.get(key)
                if existing_event is None:
                    event = Event()
                    self._inflight[key] = event
                    owner = True
                else:
                    event = existing_event
                    owner = False
            if not owner:
                event.wait(timeout=60.0)
                with self._lock:
                    cached = self._entries.get(key)
                    if cached is not None:
                        self._entries.move_to_end(key)
                        self._stats["coalesced"] += 1
                        return list(cached), {
                            "cache_hit": True,
                            "cache_key": key[:16],
                            "coalesced": True,
                        }
                    error = self._errors.get(key)
                    if error is not None:
                        self._errors.pop(key, None)
                        self._stats["errors"] += 1
                        raise RuntimeError(
                            f"coalesced embedding computation failed: {error}"
                        ) from error
                # Event fired without a result (e.g. waiter timeout): retry as
                # a normal owner instead of busy-looping.
                continue

            try:
                vector = list(compute())
            except Exception as exc:
                with self._lock:
                    self._stats["misses"] += 1
                    self._stats["errors"] += 1
                    self._errors[key] = exc
                    self._inflight.pop(key, None)
                    event.set()
                raise
            with self._lock:
                self._stats["misses"] += 1
                self._entries[key] = list(vector)
                self._entries.move_to_end(key)
                evicted = 0
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
                    evicted += 1
                self._stats["evictions"] += evicted
                self._errors.pop(key, None)
                self._inflight.pop(key, None)
                event.set()
            return vector, {
                "cache_hit": False,
                "cache_key": key[:16],
                "coalesced": False,
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            total = (
                self._stats["hits"]
                + self._stats["misses"]
                + self._stats["coalesced"]
            )
            served = self._stats["hits"] + self._stats["coalesced"]
            return {
                "enabled": True,
                "max_entries": self.max_entries,
                "size": len(self._entries),
                "model_version": self.model_version,
                "preprocess_version": self.preprocess_version,
                **dict(self._stats),
                "requests": total,
                "hit_rate": (served / total) if total else 0.0,
            }

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._errors.clear()


class CachedEmbedder:
    """Embedder facade with bounded query caching and per-call hit metadata."""

    def __init__(
        self,
        base: Any,
        *,
        enabled: bool,
        max_entries: int,
        model_version: str,
        preprocess_version: str,
        model_name: str = "",
    ) -> None:
        self.base = base
        self.enabled = enabled
        self.model_name = model_name or getattr(base, "model_name", "")
        self._local = local()
        self.cache: EmbeddingCache | None = (
            EmbeddingCache(
                max_entries=max_entries,
                model_version=model_version,
                preprocess_version=preprocess_version,
            )
            if enabled
            else None
        )
        self._disabled_stats = {
            "hits": 0,
            "misses": 0,
            "coalesced": 0,
            "errors": 0,
        }
        self._stats_lock = Lock()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.base.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        if self.cache is None:
            with self._stats_lock:
                self._disabled_stats["misses"] += 1
            self._local.last_meta = {
                "cache_hit": False,
                "cache_key": None,
                "coalesced": False,
                "encoded": True,
            }
            return self.base.embed_query(query)
        vector, meta = self.cache.get_or_compute(
            query,
            lambda: self.base.embed_query(query),
        )
        self._local.last_meta = {**meta, "encoded": not meta["cache_hit"]}
        return vector

    @property
    def last_query_meta(self) -> dict[str, Any] | None:
        return getattr(self._local, "last_meta", None)

    def snapshot(self) -> dict[str, Any]:
        if self.cache is not None:
            payload = self.cache.snapshot()
            payload["model_name"] = self.model_name
            return payload
        with self._stats_lock:
            stats = dict(self._disabled_stats)
        return {
            "enabled": False,
            "size": 0,
            "max_entries": 0,
            "model_name": self.model_name,
            **stats,
            "requests": stats["misses"],
            "hit_rate": 0.0,
        }

    @property
    def model_version(self) -> str:
        if self.cache is not None:
            return self.cache.model_version
        return str(getattr(self.base, "model_version", self.model_name or "unknown"))

    def clear_cache(self) -> None:
        if self.cache is not None:
            self.cache.clear()
