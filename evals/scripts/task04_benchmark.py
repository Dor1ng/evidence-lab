"""Task 04 benchmark: legacy full-scan vs collection-scoped FTS5/BM25.

This script has two deliberately separate purposes:

1. **Synthetic performance corpus** (sizes 1k / 10k / 100k chunks): measure
   build time, disk usage, query latency / throughput and peak working set for
   the legacy full-scan path (``retrieval_index_mode=legacy``) and the new
   collection-mapping + per-collection FTS5 path (``retrieval_index_mode=fts``,
   default two-stage ``coverage`` ranking).  The corpus, its embeddings and its
   queries are deterministic and synthetic; nothing here is a quality claim
   about the real corpus.
2. **Real dev quality corpus** (the nine ``task04/quality`` JSONL runs):
   re-evaluate the saved traces with :func:`evals.retrieval_metrics.
   evaluate_retrieval` (Recall@5 / MRR@5 / nDCG@5) and report latency and
   cross-encoder fallback counts.  This is real retrieval quality on the
   Week 5 corpus; the synthetic benchmark must never be mixed into it.

Worker isolation
----------------
``--build`` and ``--query`` are worker modes executed as subprocesses by
``--run`` so that peak working set (``psapi``) belongs to that one phase and
one backend.  Workers always write raw JSON/JSONL next to the summary under
``evals/results/task04/benchmark/``.  The only runtime data they touch lives
under ``--runtime-root`` (default ``.runtime/task04-bench``), never
``data/chroma``, ``data/evidence_lab.db``, ``.runtime/week5-v1``, the quality
results, or ``evals/results`` history.

Reproduction (run from ``projects/evidence-lab``)::

    ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task04_benchmark.py --help
    ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task04_benchmark.py --quality-only
    ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task04_benchmark.py --run

The full run waits until the nine quality JSONLs exist and their sizes have
been stable for ``--quality-stability-seconds`` (default 30) before starting
any CPU-heavy work.  ``--run`` is serial: one worker at a time.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from time import perf_counter
import traceback
from typing import Any, Iterable, Iterator, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import Settings  # noqa: E402
from app.lexical_index import (  # noqa: E402
    fts5_available,
    fts_match_query,
    fts_table_name,
)
from app.metadata_store import (  # noqa: E402
    MetadataStore,
    _CHUNK_DOCUMENT_SELECT,
)
from app.models import Chunk, Document  # noqa: E402
from app.retrieval import RetrievalService  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402
from evals.retrieval_metrics import (  # noqa: E402
    evaluate_retrieval,
    load_jsonl,
    measure_peak_memory,
    read_peak_working_set_bytes,
)

SCRIPT_PATH = Path(__file__).resolve()
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "evals" / "results" / "task04" / "benchmark"
DEFAULT_RUNTIME_ROOT = PROJECT_ROOT / ".runtime" / "task04-bench"
QUALITY_DIR = PROJECT_ROOT / "evals" / "results" / "task04" / "quality"
DATASET_PATH = PROJECT_ROOT / "evals" / "datasets" / "questions.jsonl"
SPLITS_PATH = PROJECT_ROOT / "evals" / "splits.json"

BENCHMARK_SCHEMA = "task04-benchmark-v1"
CORPUS_SPEC = "task04-synthetic-v2"
DEFAULT_SIZES = (1000, 10000, 100000)
DEFAULT_COLLECTION = "task04-bench"
DEFAULT_DIMENSION = 16
DEFAULT_QUERIES = None  # auto: 10 for 1k/10k, 5 for larger sizes
DEFAULT_WARMUP = 1
DEFAULT_CHROMA_BATCH_SIZE = 500
SEED = 20260404

# Fixed retrieval knobs for every benchmark arm.  These mirror the task 04
# defaults and are recorded verbatim in the summary.
FTS_SHORTLIST_SIZE = 200
FTS_RANKING_MODE = "coverage"
RERANK_MODE = "linear"
CANDIDATE_POOL_SIZE = 20
TOP_K = 5
CONTEXT_K = 5
LEXICAL_HEADING_WEIGHT = 0.2
RERANK_VECTOR_WEIGHT = 0.5
RERANK_LEXICAL_WEIGHT = 0.5
SOURCE_DIVERSITY_PENALTY = 0.05
RRF_K = 60
FAKE_EMBEDDING_MODEL = "task04-fake-hash-embedding-v1"

# Quality arms: exactly the nine runs in evals/results/task04/quality.
QUALITY_ARMS: tuple[dict[str, str], ...] = (
    {
        "arm": "legacy-linear",
        "file": "legacy-linear.jsonl",
        "backend": "legacy",
        "rerank": "linear",
        "label": "legacy full-scan + linear rerank (baseline)",
    },
    {
        "arm": "fts-linear-coverage",
        "file": "fts-linear-coverage.jsonl",
        "backend": "fts",
        "rerank": "linear",
        "label": "FTS5 BM25 shortlist + coverage rerank + linear rerank",
    },
    {
        "arm": "fts-bm25-linear",
        "file": "fts-bm25-linear.jsonl",
        "backend": "fts",
        "rerank": "linear",
        "label": "FTS5 pure BM25 lexical order + linear rerank",
    },
    {
        "arm": "legacy-vector-only",
        "file": "legacy-vector-only.jsonl",
        "backend": "legacy",
        "rerank": "none",
        "label": "legacy vector-only baseline (lexical recall off)",
    },
    {
        "arm": "fts-vector-only",
        "file": "fts-vector-only.jsonl",
        "backend": "fts",
        "rerank": "none",
        "label": "FTS path vector-only baseline (lexical recall off)",
    },
    {
        "arm": "legacy-hybrid-merge",
        "file": "legacy-hybrid-merge.jsonl",
        "backend": "legacy",
        "rerank": "none",
        "label": "legacy hybrid merge-only (no rerank)",
    },
    {
        "arm": "fts-hybrid-merge",
        "file": "fts-hybrid-merge.jsonl",
        "backend": "fts",
        "rerank": "none",
        "label": "FTS hybrid merge-only (no rerank)",
    },
    {
        "arm": "legacy-ce",
        "file": "legacy-ce.jsonl",
        "backend": "legacy",
        "rerank": "cross_encoder",
        "label": "legacy full-scan + cross-encoder rerank",
    },
    {
        "arm": "fts-ce",
        "file": "fts-ce.jsonl",
        "backend": "fts",
        "rerank": "cross_encoder",
        "label": "FTS5 coverage + cross-encoder rerank",
    },
)

# Counters recorded around every measured query.  They make the "legacy full
# scan / FTS never lists all Chroma IDs" claim auditable per query.
METADATA_COUNTERS = (
    "list_chunks_with_documents",
    "get_chunks_with_documents_by_ids",
    "fts_search",
    "count_active_chunks",
    "rebuild_fts",
)
VECTOR_COUNTERS = ("search", "list_chunk_ids", "count")

# Bilingual technical topics.  Every chunk shares the generic vocabulary that
# benchmark queries use, and carries one unique marker token so a known target
# chunk can be checked for smoke-level retrieval correctness.
_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("consensus", "共识算法", "quorum replication and Raft log commit"),
    ("sharding", "分片路由", "hash ring placement and rebalancing"),
    ("caching", "缓存淘汰", "LRU eviction and hit ratio"),
    ("indexing", "倒排索引", "inverted index and posting list"),
    ("queueing", "任务队列", "backpressure and retry budgets"),
    ("storage", "存储引擎", "LSM compaction and snapshot isolation"),
    ("observability", "可观测性", "trace sampling and tail latency"),
    ("security", "访问控制", "token rotation and audit logging"),
    ("scheduling", "调度策略", "fair sharing and preemption"),
    ("retrieval", "检索排序", "BM25 recall and coverage rerank"),
)

_WARMUP_QUERY = "分布式 系统 预热 warmup 共识协议 日志复制 一致性"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _local_now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _percentile_nearest_rank(
    values: Sequence[float],
    percentile: float,
) -> float:
    """Nearest-rank percentile, identical to build_v1_report.percentile."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(
        0,
        min(
            len(ordered) - 1,
            math.ceil(percentile * len(ordered)) - 1,
        ),
    )
    return ordered[index]


def _latency_stats(latencies: Sequence[float]) -> dict[str, Any]:
    values = [float(value) for value in latencies]
    if not values:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
            "sum_ms": None,
        }
    return {
        "count": len(values),
        "mean_ms": round(sum(values) / len(values), 4),
        "p50_ms": round(_percentile_nearest_rank(values, 0.50), 4),
        "p95_ms": round(_percentile_nearest_rank(values, 0.95), 4),
        "min_ms": round(min(values), 4),
        "max_ms": round(max(values), 4),
        "sum_ms": round(sum(values), 4),
    }


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _count_files(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return 1
    return sum(len(files) for _root, _dirs, files in os.walk(path))


def _read_ram_gb() -> dict[str, float] | None:
    """Return total/available physical RAM in GiB using Win32 if available."""
    try:
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
            ctypes.byref(status)
        ):
            return None
        gib = 1024.0**3
        return {
            "total_gib": round(status.ullTotalPhys / gib, 2),
            "available_gib": round(status.ullAvailPhys / gib, 2),
        }
    except Exception:  # noqa: BLE001 - environment reporting must not fail
        return None


def _cpu_model() -> str | None:
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        )
        value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
        return str(value).strip()
    except Exception:  # noqa: BLE001
        try:
            return platform.processor() or None
        except Exception:  # noqa: BLE001
            return None


def _package_version(distribution: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(distribution)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Deterministic synthetic corpus and queries
# ---------------------------------------------------------------------------


def _corpus_shape(size: int) -> tuple[int, int]:
    """Return ``(documents, chunks_per_document)`` for a synthetic size."""
    if size < 10:
        raise ValueError("synthetic size must be at least 10 chunks")
    if size <= 1000:
        per_document = 10
    elif size <= 10000:
        per_document = 50 if size % 50 == 0 else 20
    else:
        per_document = 100 if size % 100 == 0 else 20
    if size % per_document != 0:
        per_document = 10
    if size % per_document != 0:
        raise ValueError(
            f"size {size} is not divisible by 10; cannot build synthetic docs"
        )
    return size // per_document, per_document


def _unique_token(global_index: int) -> str:
    return f"bench{global_index:07d}"


def _synthetic_chunk(
    *,
    size: int,
    doc_index: int,
    local_index: int,
    chunks_per_document: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one deterministic chunk and its synthetic document."""
    global_index = doc_index * chunks_per_document + local_index
    topic_en, topic_zh, detail_en = _TOPICS[
        (doc_index + local_index) % len(_TOPICS)
    ]
    unique = _unique_token(global_index)
    heading_path = [
        "分布式系统",
        f"第{doc_index:04d}章 {topic_zh}",
        f"小节 {local_index:02d}",
        unique,
    ]
    text = (
        f"Distributed note {global_index}: {topic_en} uses {detail_en}. "
        f"Marker {unique}. "
        f"中文摘要：本节讨论分布式{topic_zh}、共识协议与日志复制，"
        f"说明一致性与吞吐的权衡。"
    )
    chunk = {
        "chunk_id": f"bench-chunk-{global_index:07d}",
        "document_id": f"bench-doc-{doc_index:05d}",
        "ordinal": local_index,
        "text": text,
        "heading_path": heading_path,
        "start_char": 0,
        "end_char": len(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "character_count": len(text),
        "provenance": {"synthetic": True, "benchmark": CORPUS_SPEC},
    }
    document = {
        "document_id": f"bench-doc-{doc_index:05d}",
        "source": f"synthetic://task04/{size}/doc-{doc_index:05d}.md",
        "sha256": hashlib.sha256(
            f"{CORPUS_SPEC}:doc:{doc_index}".encode("utf-8")
        ).hexdigest(),
        "mime_type": "text/markdown",
        "title": f"Synthetic {topic_zh} notes {doc_index:05d}",
        "char_count": 0,  # filled by the caller after all chunks exist
        "chunk_count": chunks_per_document,
        "created_at": "2026-01-01T00:00:00+00:00",
        "metadata": {
            "synthetic": True,
            "benchmark": CORPUS_SPEC,
            "size": size,
            "doc_index": doc_index,
        },
    }
    return document, chunk


def generate_corpus(corpus_path: str | Path, size: int) -> dict[str, Any]:
    """Stream the deterministic synthetic corpus to JSONL and hash it."""
    path = Path(corpus_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    documents, chunks_per_document = _corpus_shape(size)
    digest = hashlib.sha256()
    started = perf_counter()
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for doc_index in range(documents):
            chunks: list[dict[str, Any]] = []
            for local_index in range(chunks_per_document):
                document, chunk = _synthetic_chunk(
                    size=size,
                    doc_index=doc_index,
                    local_index=local_index,
                    chunks_per_document=chunks_per_document,
                )
                chunks.append(chunk)
            document["char_count"] = sum(
                len(chunk["text"]) for chunk in chunks
            )
            line = (
                json.dumps(
                    {"document": document, "chunks": chunks},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
            handle.write(line)
            digest.update(line.encode("utf-8"))
    generation_seconds = perf_counter() - started
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
        "documents": documents,
        "chunks": size,
        "chunks_per_document": chunks_per_document,
        "generation_seconds": round(generation_seconds, 4),
        "generated": True,
    }


def ensure_corpus(
    runtime_root: Path,
    size: int,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Reuse a verified cached corpus or generate it, timing generation."""
    runtime_root = runtime_root.resolve()
    runtime_root.mkdir(parents=True, exist_ok=True)
    corpus_path = runtime_root / f"corpus-{size}.jsonl"
    meta_path = runtime_root / f"corpus-{size}.meta.json"
    existing = None
    if not force and corpus_path.exists() and meta_path.exists():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
    if (
        existing is not None
        and existing.get("spec") == CORPUS_SPEC
        and int(existing.get("chunks", -1)) == size
        and int(existing.get("bytes", -1)) == corpus_path.stat().st_size
        and existing.get("sha256") == _file_sha256(corpus_path)
    ):
        return {
            **existing,
            "path": str(corpus_path),
            "cache": "hit",
            "generation_seconds": 0.0,
            "generated": False,
        }
    info = generate_corpus(corpus_path, size)
    info["spec"] = CORPUS_SPEC
    info["seed"] = SEED
    info["generated_at"] = _utc_now_iso()
    info["cache"] = "miss"
    _write_json(meta_path, info)
    return {
        **info,
        "path": str(corpus_path),
        "cache": "miss",
    }


def _iter_corpus(corpus_path: str | Path) -> Iterator[dict[str, Any]]:
    with open(corpus_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _query_targets(size: int, count: int) -> list[int]:
    if count < 1:
        raise ValueError("query count must be positive")
    if count > size:
        raise ValueError("query count must not exceed chunk count")
    targets = sorted({(index * size) // count for index in range(count)})
    if len(targets) != count:
        raise ValueError("could not choose distinct synthetic query targets")
    return targets


def _queries_for_size(size: int, count: int) -> list[dict[str, Any]]:
    """Return deterministic, distinct synthetic queries with known targets."""
    documents, chunks_per_document = _corpus_shape(size)
    queries: list[dict[str, Any]] = []
    for index, target in enumerate(_query_targets(size, count)):
        doc_index = target // chunks_per_document
        local_index = target % chunks_per_document
        topic_en, topic_zh, _detail = _TOPICS[
            (doc_index + local_index) % len(_TOPICS)
        ]
        unique = _unique_token(target)
        queries.append(
            {
                "query_id": f"synth-q{index:02d}",
                "text": (
                    f"分布式 {topic_zh} {topic_en} {unique} "
                    f"日志复制 一致性"
                ),
                "target_global_index": target,
                "target_chunk_id": f"bench-chunk-{target:07d}",
                "target_unique_token": unique,
                "target_document_id": f"bench-doc-{doc_index:05d}",
            }
        )
    return queries


# ---------------------------------------------------------------------------
# Deterministic fake embeddings (no model, no API, no network)
# ---------------------------------------------------------------------------


def _normalize_vector(values: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0.0:
        return [1.0] + [0.0] * (len(values) - 1)
    return [value / norm for value in values]


def _fake_embedding(chunk_id: str, text: str, dimension: int) -> list[float]:
    """Deterministic hash-based unit vector; no model is loaded."""
    digest = hashlib.sha256(
        f"{CORPUS_SPEC}|embedding|{chunk_id}|{text}".encode("utf-8")
    ).digest()
    if dimension <= 16:
        raw = digest
        values = [
            ((raw[2 * index] << 8) | raw[2 * index + 1]) / 32767.5 - 1.0
            for index in range(dimension)
        ]
    else:
        values = []
        for index in range(dimension):
            extra = hashlib.sha256(
                f"{CORPUS_SPEC}|embedding|{chunk_id}|{index}".encode("utf-8")
            ).digest()
            values.append(
                int.from_bytes(extra[:4], "big") / 0xFFFFFFFF * 2.0 - 1.0
            )
    return _normalize_vector(values)


def _fixed_query_embedding(dimension: int) -> list[float]:
    """The fixed query vector returned by FakeEmbedder for every query."""
    digest = hashlib.sha256(
        f"{CORPUS_SPEC}|fixed-query-vector".encode("utf-8")
    ).digest()
    if dimension <= 16:
        values = [
            ((digest[2 * index] << 8) | digest[2 * index + 1]) / 32767.5
            - 1.0
            for index in range(dimension)
        ]
    else:
        values = []
        for index in range(dimension):
            extra = hashlib.sha256(
                f"{CORPUS_SPEC}|fixed-query-vector|{index}".encode("utf-8")
            ).digest()
            values.append(
                int.from_bytes(extra[:4], "big") / 0xFFFFFFFF * 2.0 - 1.0
            )
    return _normalize_vector(values)


class FakeEmbedder:
    """Drop-in embedder for the benchmark: fixed query vector, no model."""

    def __init__(self, dimension: int = DEFAULT_DIMENSION) -> None:
        self.dimension = int(dimension)
        self.query_vector = _fixed_query_embedding(self.dimension)

    def embed_query(self, query: str) -> list[float]:
        del query
        return list(self.query_vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [
            _fake_embedding(f"embed-doc-{index}", text, self.dimension)
            for index, text in enumerate(texts)
        ]


# ---------------------------------------------------------------------------
# Benchmark settings, counting stores (instrumentation only, no app edits)
# ---------------------------------------------------------------------------


def benchmark_settings(
    runtime_dir: Path,
    *,
    backend: str,
    collection: str,
    dimension: int,
) -> Settings:
    """Force every retrieval knob explicitly for a benchmark arm."""
    runtime_dir = runtime_dir.resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=runtime_dir,
        sqlite_path=runtime_dir / "evidence_lab.db",
        chroma_path=runtime_dir / "chroma",
        corpus_path=runtime_dir / "corpus",
        embedding_model=FAKE_EMBEDDING_MODEL,
        embedding_local_files_only=True,
        retrieval_index_mode=backend,
        fts_ranking_mode=FTS_RANKING_MODE,
        fts_shortlist_size=FTS_SHORTLIST_SIZE,
        rerank_mode=RERANK_MODE,
        candidate_pool_size=CANDIDATE_POOL_SIZE,
        top_k=TOP_K,
        context_k=CONTEXT_K,
        lexical_recall_enabled=True,
        lexical_heading_weight=LEXICAL_HEADING_WEIGHT,
        rerank_vector_weight=RERANK_VECTOR_WEIGHT,
        rerank_lexical_weight=RERANK_LEXICAL_WEIGHT,
        source_diversity_penalty=SOURCE_DIVERSITY_PENALTY,
        context_dedup_enabled=True,
        rrf_k=RRF_K,
        evidence_gate_enabled=False,
        rerank_device="cpu",
        rerank_fallback="linear",
    )


def _settings_snapshot(settings: Settings) -> dict[str, Any]:
    return {
        "retrieval_index_mode": settings.retrieval_index_mode,
        "fts_ranking_mode": settings.fts_ranking_mode,
        "fts_shortlist_size": settings.fts_shortlist_size,
        "rerank_mode": settings.rerank_mode,
        "rerank_fallback": settings.rerank_fallback,
        "rerank_device": settings.rerank_device,
        "rerank_vector_weight": settings.rerank_vector_weight,
        "rerank_lexical_weight": settings.rerank_lexical_weight,
        "lexical_recall_enabled": settings.lexical_recall_enabled,
        "lexical_heading_weight": settings.lexical_heading_weight,
        "candidate_pool_size": settings.candidate_pool_size,
        "top_k": settings.top_k,
        "context_k": settings.context_k,
        "source_diversity_penalty": settings.source_diversity_penalty,
        "context_dedup_enabled": settings.context_dedup_enabled,
        "rrf_k": settings.rrf_k,
        "evidence_gate_enabled": settings.evidence_gate_enabled,
        "embedding_model": settings.embedding_model,
        "collection": None,  # filled by caller via vector_store.collection_name
        "sqlite_path": str(settings.sqlite_path),
        "chroma_path": str(settings.chroma_path),
    }


class CountingMetadataStore(MetadataStore):
    """Instrumentation wrapper; counts calls that the FTS path must avoid."""

    def __init__(self, database_path: str | Path) -> None:
        super().__init__(database_path)
        self.counters: Counter[str] = Counter()

    def snapshot(self) -> dict[str, int]:
        return {
            f"metadata.{name}": int(self.counters.get(name, 0))
            for name in METADATA_COUNTERS
        }

    def list_chunks_with_documents(  # type: ignore[override]
        self,
    ) -> list[tuple[Chunk, Document]]:
        self.counters["list_chunks_with_documents"] += 1
        return super().list_chunks_with_documents()

    def get_chunks_with_documents_by_ids(  # type: ignore[override]
        self,
        chunk_ids: Iterable[str],
        *,
        collection: str | None = None,
        active_only: bool = False,
    ) -> dict[str, tuple[Chunk, Document]]:
        self.counters["get_chunks_with_documents_by_ids"] += 1
        return super().get_chunks_with_documents_by_ids(
            chunk_ids,
            collection=collection,
            active_only=active_only,
        )

    def fts_search(  # type: ignore[override]
        self,
        collection: str,
        query_text: str,
        *,
        limit: int,
        heading_weight: float = 0.2,
    ) -> list[Any]:
        self.counters["fts_search"] += 1
        return super().fts_search(
            collection,
            query_text,
            limit=limit,
            heading_weight=heading_weight,
        )

    def count_active_chunks(self, collection: str) -> int:  # type: ignore[override]
        self.counters["count_active_chunks"] += 1
        return super().count_active_chunks(collection)

    def rebuild_fts(self, collection: str) -> int:  # type: ignore[override]
        self.counters["rebuild_fts"] += 1
        return super().rebuild_fts(collection)


class CountingVectorStore(VectorStore):
    """Instrumentation wrapper around Chroma; counts ID listings / searches."""

    def __init__(
        self,
        chroma_path: str | Path,
        collection_name: str = "default",
    ) -> None:
        super().__init__(chroma_path, collection_name=collection_name)
        self.counters: Counter[str] = Counter()

    def snapshot(self) -> dict[str, int]:
        return {
            f"vector.{name}": int(self.counters.get(name, 0))
            for name in VECTOR_COUNTERS
        }

    def search(  # type: ignore[override]
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        where: dict[str, object] | None = None,
    ) -> list[Any]:
        self.counters["search"] += 1
        return super().search(
            query_embedding,
            top_k=top_k,
            where=where,
        )

    def list_chunk_ids(self) -> set[str]:  # type: ignore[override]
        self.counters["list_chunk_ids"] += 1
        return super().list_chunk_ids()

    def count(self) -> int:  # type: ignore[override]
        self.counters["count"] += 1
        return super().count()


def _combined_counters(
    metadata_store: CountingMetadataStore,
    vector_store: CountingVectorStore,
) -> dict[str, int]:
    return {
        **metadata_store.snapshot(),
        **vector_store.snapshot(),
    }


def _counter_delta(
    before: dict[str, int],
    after: dict[str, int],
) -> dict[str, int]:
    keys = sorted(set(before) | set(after))
    return {key: int(after.get(key, 0) - before.get(key, 0)) for key in keys}


def _sum_counter_rows(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    keys = [
        *(f"metadata.{name}" for name in METADATA_COUNTERS),
        *(f"vector.{name}" for name in VECTOR_COUNTERS),
    ]
    totals = {key: 0 for key in keys}
    for row in rows:
        for key, value in (row.get("counters") or {}).items():
            totals[key] = totals.get(key, 0) + int(value)
    return dict(sorted(totals.items()))


# ---------------------------------------------------------------------------
# Corpus record conversion
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _MappingChunk:
    """Lightweight chunk view accepted by replace_collection_mapping.

    ``replace_collection_mapping`` and ``_insert_fts_chunks`` only read
    ``chunk_id`` / ``document_id`` / ``text`` / ``heading_path``; using this
    view avoids materialising ~100k validated pydantic Chunk objects for the
    mapping/FTS phase, keeping the 100k build memory-bounded.
    """

    chunk_id: str
    document_id: str
    text: str
    heading_path: list[str]


def _document_from_record(payload: dict[str, Any]) -> Document:
    return Document(
        document_id=payload["document_id"],
        source=payload["source"],
        sha256=payload["sha256"],
        mime_type=payload["mime_type"],
        title=payload.get("title"),
        char_count=int(payload["char_count"]),
        chunk_count=int(payload["chunk_count"]),
        created_at=datetime.fromisoformat(payload["created_at"]),
        metadata=payload.get("metadata") or {},
    )


def _chunk_from_record(payload: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=payload["chunk_id"],
        document_id=payload["document_id"],
        ordinal=int(payload["ordinal"]),
        text=payload["text"],
        heading_path=list(payload["heading_path"]),
        start_char=int(payload["start_char"]),
        end_char=int(payload["end_char"]),
        sha256=payload["sha256"],
        character_count=int(payload["character_count"]),
        provenance=payload.get("provenance") or {},
    )


def _mapping_records(corpus_path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for record in _iter_corpus(corpus_path):
        document = record["document"]
        records.append(
            {
                "document_id": document["document_id"],
                "logical_path": (
                    f"synthetic/{document['document_id']}.md"
                ),
                "version": 1,
                "is_active": True,
                "chunks": [
                    _MappingChunk(
                        chunk_id=chunk["chunk_id"],
                        document_id=document["document_id"],
                        text=chunk["text"],
                        heading_path=list(chunk["heading_path"]),
                    )
                    for chunk in record["chunks"]
                ],
            }
        )
    return records


# ---------------------------------------------------------------------------
# Build worker
# ---------------------------------------------------------------------------


def _checkpoint_sqlite(db_path: Path) -> None:
    """Fold WAL back into the main DB so disk numbers are comparable."""
    try:
        connection = sqlite3.connect(db_path, timeout=30.0)
        try:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            connection.commit()
        finally:
            connection.close()
    except sqlite3.Error:
        pass


def _sqlite_storage(db_path: Path) -> dict[str, Any]:
    files: dict[str, int] = {}
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(db_path) + suffix)
        if candidate.exists():
            files[candidate.name] = candidate.stat().st_size
    stats: dict[str, Any] = {}
    try:
        connection = sqlite3.connect(db_path, timeout=30.0)
        try:
            for pragma in (
                "page_size",
                "page_count",
                "freelist_count",
                "journal_mode",
            ):
                row = connection.execute(f"PRAGMA {pragma}").fetchone()
                stats[pragma] = row[0] if row is not None else None
            shadow = [
                str(row[0])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name LIKE 'chunks_fts_%' "
                    "ORDER BY name"
                ).fetchall()
            ]
            fts_row_count = 0
            if shadow:
                table = next(
                    (
                        name
                        for name in shadow
                        if not name.endswith(
                            ("_data", "_idx", "_content", "_docsize", "_config")
                        )
                    ),
                    None,
                )
                if table is not None:
                    fts_row_count = int(
                        connection.execute(
                            f'SELECT COUNT(*) FROM "{table}"'
                        ).fetchone()[0]
                    )
        finally:
            connection.close()
    except sqlite3.Error:
        shadow = []
        fts_row_count = 0
    return {
        "database_path": str(db_path),
        "files": files,
        "database_bytes": files.get(db_path.name, 0),
        "wal_bytes": files.get(f"{db_path.name}-wal", 0),
        "shm_bytes": files.get(f"{db_path.name}-shm", 0),
        "total_bytes": sum(files.values()),
        "page_size": stats.get("page_size"),
        "page_count": stats.get("page_count"),
        "freelist_count": stats.get("freelist_count"),
        "journal_mode": stats.get("journal_mode"),
        "fts_shadow_tables": shadow,
        "fts_row_count": fts_row_count,
    }


def _runtime_storage(
    runtime_dir: Path,
    sqlite_storage: dict[str, Any],
    *,
    chunks: int,
) -> dict[str, Any]:
    chroma_dir = runtime_dir / "chroma"
    chroma_bytes = _dir_size_bytes(chroma_dir)
    total_bytes = _dir_size_bytes(runtime_dir)
    sqlite_total = int(sqlite_storage["total_bytes"])
    other_bytes = max(0, total_bytes - sqlite_total - chroma_bytes)
    return {
        "runtime_dir": str(runtime_dir),
        "sqlite": sqlite_storage,
        "sqlite_total_bytes": sqlite_total,
        "chroma_dir": str(chroma_dir),
        "chroma_files": _count_files(chroma_dir),
        "chroma_bytes": chroma_bytes,
        "other_bytes": other_bytes,
        "total_bytes": total_bytes,
        "chunks": chunks,
        "bytes_per_chunk": (
            round(total_bytes / chunks, 2) if chunks else None
        ),
        "sqlite_bytes_per_chunk": (
            round(sqlite_total / chunks, 2) if chunks else None
        ),
        "chroma_bytes_per_chunk": (
            round(chroma_bytes / chunks, 2) if chunks else None
        ),
    }


def _chroma_metadata(
    document: Document,
    chunk: Chunk,
    *,
    active: bool,
) -> dict[str, Any]:
    """Exact metadata payload written by VectorStore.upsert_chunks."""
    return {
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


def _flush_chroma_batch(
    vector_store: VectorStore,
    batch: Sequence[tuple[Document, Chunk, list[float]]],
    *,
    active: bool = True,
) -> None:
    """Write one batch with the same payload as VectorStore.upsert_chunks.

    Calling ``collection.upsert`` directly lets the benchmark harness group
    several documents into one Chroma write while keeping ids, embeddings,
    documents and metadata byte-for-byte equivalent to the app's per-document
    writer.  ``_verify_chroma_payload`` samples the stored payload afterwards.
    """
    if not batch:
        return
    vector_store.collection.upsert(
        ids=[chunk.chunk_id for _document, chunk, _embedding in batch],
        embeddings=[embedding for _doc, _chunk, embedding in batch],
        documents=[chunk.text for _doc, chunk, _embedding in batch],
        metadatas=[
            _chroma_metadata(document, chunk, active=active)
            for document, chunk, _embedding in batch
        ],
    )


def _verify_chroma_payload(
    vector_store: VectorStore,
    corpus_path: Path,
    *,
    size: int,
    dimension: int,
) -> dict[str, Any]:
    """Sample first/middle/last chunks back from Chroma and compare payloads."""
    targets = sorted({0, size // 2, size - 1})
    found: dict[int, tuple[Document, Chunk]] = {}
    offset = 0
    for record in _iter_corpus(corpus_path):
        document = _document_from_record(record["document"])
        for item in record["chunks"]:
            if offset in targets:
                found[offset] = (document, _chunk_from_record(item))
            offset += 1
        if len(found) == len(targets):
            break
    if len(found) != len(targets):
        return {
            "ok": False,
            "error": "could not locate sample chunks in corpus",
            "checked": 0,
        }
    ids = [found[index][1].chunk_id for index in targets]
    result = vector_store.collection.get(
        ids=ids,
        include=["documents", "metadatas", "embeddings"],
    )
    returned_ids = [str(item) for item in (result.get("ids") or [])]
    returned_documents = list(result.get("documents") or [])
    returned_metadatas = list(result.get("metadatas") or [])
    returned_embeddings = result.get("embeddings")
    if returned_embeddings is None:
        returned_embeddings = []
    returned_embeddings = list(returned_embeddings)
    by_id = {
        chunk_id: (
            returned_documents[index] if index < len(returned_documents) else None,
            returned_metadatas[index] if index < len(returned_metadatas) else None,
            returned_embeddings[index]
            if index < len(returned_embeddings)
            else None,
        )
        for index, chunk_id in enumerate(returned_ids)
    }
    documents_ok = True
    metadata_ok = True
    embeddings_ok = True
    max_diff = 0.0
    missing: list[str] = []
    for index in targets:
        document, chunk = found[index]
        payload = by_id.get(chunk.chunk_id)
        if payload is None:
            missing.append(chunk.chunk_id)
            continue
        stored_text, stored_metadata, stored_embedding = payload
        expected_metadata = _chroma_metadata(document, chunk, active=True)
        if stored_text != chunk.text:
            documents_ok = False
        if dict(stored_metadata or {}) != expected_metadata:
            metadata_ok = False
        expected_vector = _fake_embedding(
            chunk.chunk_id,
            chunk.text,
            dimension,
        )
        try:
            actual_vector = [float(value) for value in stored_embedding]
        except (TypeError, ValueError):
            actual_vector = []
        if len(actual_vector) != len(expected_vector):
            embeddings_ok = False
            continue
        diff = max(
            abs(left - right)
            for left, right in zip(expected_vector, actual_vector)
        )
        max_diff = max(max_diff, diff)
        if diff > 1e-4:
            embeddings_ok = False
    return {
        "ok": bool(
            not missing and documents_ok and metadata_ok and embeddings_ok
        ),
        "checked": len(targets),
        "sample_chunk_ids": ids,
        "missing": missing,
        "documents_ok": documents_ok,
        "metadata_ok": metadata_ok,
        "embeddings_ok": embeddings_ok,
        "max_abs_embedding_diff": round(max_diff, 8),
        "payload": (
            "ids/embeddings/documents/metadatas identical to "
            "VectorStore.upsert_chunks; sampled first/middle/last chunks"
        ),
    }


def _index_corpus(
    *,
    corpus_path: Path,
    store: MetadataStore,
    vector_store: VectorStore,
    backend: str,
    collection: str,
    dimension: int,
    chroma_batch_size: int,
) -> dict[str, Any]:
    """Write documents/chunks, batched vectors and (fts) mapping + FTS rows."""
    sqlite_seconds = 0.0
    chroma_seconds = 0.0
    mapping_seconds = 0.0
    documents = 0
    chunk_count = 0
    chroma_batches = 0
    pending: list[tuple[Document, Chunk, list[float]]] = []
    started = perf_counter()
    for record in _iter_corpus(corpus_path):
        document = _document_from_record(record["document"])
        chunks = [_chunk_from_record(item) for item in record["chunks"]]
        step = perf_counter()
        store.save_document_and_chunks(document, chunks)
        sqlite_seconds += perf_counter() - step
        step = perf_counter()
        pending.extend(
            (
                document,
                chunk,
                _fake_embedding(chunk.chunk_id, chunk.text, dimension),
            )
            for chunk in chunks
        )
        while len(pending) >= chroma_batch_size:
            batch = pending[:chroma_batch_size]
            del pending[:chroma_batch_size]
            _flush_chroma_batch(vector_store, batch, active=True)
            chroma_batches += 1
        chroma_seconds += perf_counter() - step
        documents += 1
        chunk_count += len(chunks)
    if pending:
        step = perf_counter()
        _flush_chroma_batch(vector_store, pending, active=True)
        chroma_batches += 1
        chroma_seconds += perf_counter() - step
        pending.clear()
    mapping_result: dict[str, int] | None = None
    if backend == "fts":
        step = perf_counter()
        records = _mapping_records(corpus_path)
        mapping_result = store.replace_collection_mapping(
            collection,
            records,
        )
        mapping_seconds = perf_counter() - step
        del records
    return {
        "documents_written": documents,
        "chunks_written": chunk_count,
        "chroma_batches": chroma_batches,
        "index_write_seconds": round(perf_counter() - started, 4),
        "sqlite_write_seconds": round(sqlite_seconds, 4),
        "chroma_upsert_seconds": round(chroma_seconds, 4),
        "mapping_fts_seconds": round(mapping_seconds, 4),
        "mapping_result": mapping_result,
    }


def _reset_runtime_dir(
    runtime_dir: Path,
    runtime_root: Path,
    *,
    size: int,
    backend: str,
) -> None:
    runtime_root = runtime_root.resolve()
    runtime_dir = runtime_dir.resolve()
    expected_name = f"{size}-{backend}"
    if runtime_dir.parent != runtime_root or runtime_dir.name != expected_name:
        raise RuntimeError(
            "refusing to clean unexpected runtime path: "
            f"{runtime_dir} (expected {runtime_root / expected_name})"
        )
    if runtime_dir.exists():
        shutil.rmtree(runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)


def _runtime_dir(runtime_root: Path, size: int, backend: str) -> Path:
    return runtime_root.resolve() / f"{size}-{backend}"


def _assert_safe_runtime_root(runtime_root: Path) -> None:
    resolved = runtime_root.resolve()
    forbidden = {
        PROJECT_ROOT.resolve(),
        (PROJECT_ROOT / ".runtime").resolve(),
        (PROJECT_ROOT / ".runtime" / "week5-v1").resolve(),
        (PROJECT_ROOT / "data").resolve(),
        (PROJECT_ROOT / "data" / "chroma").resolve(),
        QUALITY_DIR.resolve(),
    }
    if resolved in forbidden:
        raise RuntimeError(
            f"refusing unsafe --runtime-root: {resolved}"
        )


def _benchmark_config(
    *,
    collection: str,
    dimension: int,
    queries_by_size: dict[int, int],
    warmup: int,
    sizes: Sequence[int],
    chroma_batch_size: int,
) -> dict[str, Any]:
    return {
        "synthetic_performance_corpus": {
            "corpus_spec": CORPUS_SPEC,
            "seed": SEED,
            "deterministic": True,
            "synthetic": True,
            "collection": collection,
            "sizes": list(sizes),
            "documents_and_chunks": {
                str(size): {
                    "documents": _corpus_shape(size)[0],
                    "chunks_per_document": _corpus_shape(size)[1],
                    "chunks": size,
                }
                for size in sizes
            },
            "text": (
                "deterministic bilingual (Chinese/English) technical text; "
                "every chunk has a unique marker token and a known query"
            ),
            "queries_per_size": {
                str(size): int(queries_by_size[size]) for size in sizes
            },
            "queries_per_size_note": (
                "1k and 10k use 10 distinct measured queries; 100k uses 5 "
                "(minimum allowed) because each legacy query is a full scan "
                "of 100k chunks; every size also runs 1 distinct warmup query"
            ),
            "warmup_queries": warmup,
            "warmup_query": _WARMUP_QUERY,
            "query_construction": (
                "one distinct query per target chunk; includes shared "
                "bilingual technical terms, the target topic and the target's "
                "unique marker token"
            ),
            "embeddings": {
                "kind": "deterministic-fake-hash",
                "dimension": dimension,
                "normalized": True,
                "model_loaded": False,
                "api_calls": 0,
                "chunk_embedding": (
                    "sha256(corpus_spec|embedding|chunk_id|text) -> "
                    "normalized vector; one hash per chunk"
                ),
                "query_embedding": (
                    "fixed normalized vector derived once from a constant; "
                    "FakeEmbedder.embed_query always returns it"
                ),
                "note": (
                    "Synthetic vectors exercise Chroma HNSW + cosine only; "
                    "they carry no semantic meaning and are not a quality claim"
                ),
            },
            "retrieval": {
                "backend_forced_per_arm": ["legacy", "fts"],
                "retrieval_index_mode": "legacy|fts (explicit, never auto)",
                "fts_ranking_mode": FTS_RANKING_MODE,
                "fts_shortlist_size": FTS_SHORTLIST_SIZE,
                "rerank_mode": RERANK_MODE,
                "rerank_vector_weight": RERANK_VECTOR_WEIGHT,
                "rerank_lexical_weight": RERANK_LEXICAL_WEIGHT,
                "lexical_recall_enabled": True,
                "lexical_heading_weight": LEXICAL_HEADING_WEIGHT,
                "candidate_pool_size": CANDIDATE_POOL_SIZE,
                "top_k": TOP_K,
                "context_k": CONTEXT_K,
                "source_diversity_penalty": SOURCE_DIVERSITY_PENALTY,
                "context_dedup_enabled": True,
                "rrf_k": RRF_K,
                "evidence_gate_enabled": False,
                "persist": False,
                "persist_note": (
                    "RetrievalService.retrieve(persist=False): no trace rows "
                    "are written; workers assert the trace count is unchanged"
                ),
            },
            "build": {
                "legacy": (
                    "save_document_and_chunks (documents + chunks, SQLite) + "
                    "Chroma HNSW vectors (cosine), written as batched "
                    "collection.upsert; no collection mapping, no FTS"
                ),
                "fts": (
                    "identical documents/chunks + vectors, then "
                    "MetadataStore.replace_collection_mapping(collection, "
                    "records) which writes collection_documents/"
                    "collection_chunks and the per-collection FTS5 table "
                    "(BM25 body weight 1.0, heading weight 0.2)"
                ),
                "chroma_writer": {
                    "method": (
                        "direct Chroma collection.upsert in batches; "
                        "ids/embeddings/documents/metadatas are identical to "
                        "VectorStore.upsert_chunks"
                    ),
                    "batch_size_chunks": chroma_batch_size,
                    "rationale": (
                        "task 04 asks for batched 100k builds.  Production "
                        "ingestion calls VectorStore.upsert_chunks per "
                        "document; this benchmark harness batches the same "
                        "payload to keep the Chroma write cost bounded and "
                        "uses the same writer for both backends, so the "
                        "legacy-vs-FTS build delta is attributable to the "
                        "mapping + FTS phase.  Build times are index-write "
                        "throughput, not end-to-end production import time."
                    ),
                    "payload_verified": (
                        "build verification samples documents, metadata and "
                        "embeddings back from Chroma and compares them with "
                        "the synthetic corpus / FakeEmbedder values"
                    ),
                },
                "timing": (
                    "index_write_seconds excludes synthetic corpus generation "
                    "and store startup; both backends read the same cached "
                    "corpus file. generation_seconds is reported separately. "
                    "chroma_upsert_seconds includes deterministic fake "
                    "embedding generation and batched collection.upsert"
                ),
            },
            "disk": {
                "sqlite": (
                    "evidence_lab.db (+ -wal/-shm) after "
                    "PRAGMA wal_checkpoint(TRUNCATE)"
                ),
                "chroma": "recursive size of <runtime>/chroma",
                "total": "recursive size of <runtime>",
                "fts_mapping_delta": (
                    "computed as fts sqlite total minus legacy sqlite total; "
                    "the two runtimes hold identical documents/chunks and "
                    "vectors, so the delta is the mapping + FTS5 + collection "
                    "row overhead"
                ),
            },
        },
        "real_dev_quality_corpus": {
            "separate_from_synthetic": True,
            "quality_dir": str(QUALITY_DIR),
            "quality_arms": [arm["arm"] for arm in QUALITY_ARMS],
            "dataset": "evals/datasets/questions.jsonl (50 questions)",
            "dataset_split_run": "dev (35 questions, 36 expected evidence)",
            "test_split": "not run by the quality arms",
            "corpus": (
                "Week 5 dev snapshot: 6 documents / 68 chunks in "
                ".runtime/week5-v1 (collection week5-v1); not modified by "
                "this benchmark"
            ),
            "metrics": "Recall@5 / MRR@5 / nDCG@5 via evaluate_retrieval",
            "note": (
                "Synthetic benchmark numbers are never mixed into quality "
                "claims; quality latency is retrieval-only (no answer LLM)"
            ),
        },
    }


def worker_build(args: argparse.Namespace) -> int:
    """Worker mode: reset runtime, build one (size, backend), write raw JSON."""
    output_dir = Path(args.output_dir).resolve()
    runtime_root = Path(args.runtime_root).resolve()
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{args.size}-{args.backend}-build.json"
    result: dict[str, Any] = {
        "kind": "build",
        "schema": BENCHMARK_SCHEMA,
        "status": "failed",
        "size": args.size,
        "backend": args.backend,
        "collection": args.collection,
        "started_at": _utc_now_iso(),
        "errors": [],
    }
    worker_started = perf_counter()
    try:
        _assert_safe_runtime_root(runtime_root)
        corpus = ensure_corpus(runtime_root, args.size)
        result["corpus"] = corpus
        runtime_dir = _runtime_dir(runtime_root, args.size, args.backend)
        setup_started = perf_counter()
        _reset_runtime_dir(
            runtime_dir,
            runtime_root,
            size=args.size,
            backend=args.backend,
        )
        settings = benchmark_settings(
            runtime_dir,
            backend=args.backend,
            collection=args.collection,
            dimension=args.dimension,
        )
        store = MetadataStore(settings.sqlite_path)
        vector_store = VectorStore(
            settings.chroma_path,
            collection_name=args.collection,
        )
        setup_seconds = perf_counter() - setup_started
        peak_before = read_peak_working_set_bytes()
        work, peak = measure_peak_memory(
            lambda: _index_corpus(
                corpus_path=Path(corpus["path"]),
                store=store,
                vector_store=vector_store,
                backend=args.backend,
                collection=args.collection,
                dimension=args.dimension,
                chroma_batch_size=args.chroma_batch_size,
            )
        )
        peak_after = read_peak_working_set_bytes()
        verification_started = perf_counter()
        collection_row = store.get_collection(args.collection)
        fts_status = store.fts_status(args.collection)
        chroma_payload = _verify_chroma_payload(
            vector_store,
            Path(corpus["path"]),
            size=args.size,
            dimension=args.dimension,
        )
        verification = {
            "documents_expected": corpus["documents"],
            "documents_actual": store.count_documents(),
            "chunks_expected": args.size,
            "chunks_actual": store.count_chunks(),
            "vectors_actual": vector_store.count(),
            "has_collection_mapping": store.has_collection(args.collection),
            "mapping_document_count": (
                collection_row["document_count"] if collection_row else 0
            ),
            "mapping_chunk_count": (
                collection_row["chunk_count"] if collection_row else 0
            ),
            "fts_table_exists": fts_status["fts_exists"],
            "fts_table": fts_status["fts_table"],
            "fts_rows": fts_status["fts_rows"],
            "fts_active_chunks": fts_status["active_chunks"],
            "fts_consistent": fts_status["consistent"],
            "chroma_payload": chroma_payload,
        }
        expected_mapping = args.backend == "fts"
        verification["ok"] = bool(
            verification["documents_actual"] == corpus["documents"]
            and verification["chunks_actual"] == args.size
            and verification["vectors_actual"] == args.size
            and chroma_payload["ok"]
            and verification["has_collection_mapping"] is expected_mapping
            and verification["mapping_document_count"]
            == (corpus["documents"] if expected_mapping else 0)
            and verification["mapping_chunk_count"]
            == (args.size if expected_mapping else 0)
            and (
                (
                    verification["fts_table_exists"]
                    and verification["fts_consistent"]
                    and verification["fts_rows"] == args.size
                )
                if expected_mapping
                else (
                    not verification["fts_table_exists"]
                    and verification["fts_rows"] == 0
                )
            )
        )
        verification_seconds = perf_counter() - verification_started
        storage_started = perf_counter()
        _checkpoint_sqlite(settings.sqlite_path)
        sqlite_storage = _sqlite_storage(settings.sqlite_path)
        storage = _runtime_storage(
            runtime_dir,
            sqlite_storage,
            chunks=args.size,
        )
        storage_seconds = perf_counter() - storage_started
        result.update(
            {
                "status": "ok" if verification["ok"] else "verification_failed",
                "finished_at": _utc_now_iso(),
                "worker_seconds": round(perf_counter() - worker_started, 4),
                "runtime_dir": str(runtime_dir),
                "timings": {
                    "setup_seconds": round(setup_seconds, 4),
                    "generation_seconds": corpus["generation_seconds"],
                    "generation_included_in_index_write": False,
                    "index_write_seconds": work["index_write_seconds"],
                    "sqlite_write_seconds": work["sqlite_write_seconds"],
                    "chroma_upsert_seconds": work["chroma_upsert_seconds"],
                    "mapping_fts_seconds": work["mapping_fts_seconds"],
                    "verification_seconds": round(verification_seconds, 4),
                    "storage_measurement_seconds": round(storage_seconds, 4),
                    "total_worker_seconds": round(
                        perf_counter() - worker_started,
                        4,
                    ),
                },
                "counts": {
                    "documents_written": work["documents_written"],
                    "chunks_written": work["chunks_written"],
                    "chroma_batches": work["chroma_batches"],
                    "mapping_result": work["mapping_result"],
                },
                "chroma_write": {
                    "method": "batched_collection_upsert",
                    "batch_size_chunks": args.chroma_batch_size,
                    "batches": work["chroma_batches"],
                    "payload": (
                        "same ids/embeddings/documents/metadatas as "
                        "VectorStore.upsert_chunks"
                    ),
                },
                "verification": verification,
                "storage": storage,
                "peak": peak.to_dict(),
                "peak_before_bytes": peak_before,
                "peak_after_bytes": peak_after,
                "peak_scope_note": (
                    "psapi PeakWorkingSetSize is process-lifetime peak in the "
                    "isolated build worker; it includes imports, store "
                    "startup and the build phase"
                ),
                "settings": _settings_snapshot(settings),
            }
        )
        result["settings"]["collection"] = args.collection
        if not verification["ok"]:
            result["errors"].append(
                "verification failed: " + json.dumps(verification)
            )
    except Exception as exc:  # noqa: BLE001 - worker must preserve raw failure
        result["status"] = "failed"
        result["finished_at"] = _utc_now_iso()
        result["worker_seconds"] = round(perf_counter() - worker_started, 4)
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["traceback"] = traceback.format_exc()
    _write_json(raw_path, result)
    print(
        f"[build] size={args.size} backend={args.backend} "
        f"status={result['status']} "
        f"index_write={result.get('timings', {}).get('index_write_seconds')}s "
        f"raw={raw_path}",
        flush=True,
    )
    return 0 if result["status"] == "ok" else 1


# ---------------------------------------------------------------------------
# Query worker
# ---------------------------------------------------------------------------


def _expected_query_verification(
    backend: str,
    config: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    expected_backend = (
        "legacy_coverage" if backend == "legacy" else "fts5_bm25+coverage"
    )
    expected_mapping = backend == "fts"
    expected_fallback = "forced_legacy" if backend == "legacy" else None
    checks = {
        "retrieval_index_mode": (
            config.get("retrieval_index_mode") == backend
        ),
        "lexical_backend": config.get("lexical_backend") == expected_backend,
        "collection_mapping_used": (
            config.get("collection_mapping_used") is expected_mapping
        ),
        "backend_fallback_reason": (
            config.get("backend_fallback_reason") == expected_fallback
        ),
        "fts_ranking_mode": (
            config.get("fts_ranking_mode")
            == (FTS_RANKING_MODE if expected_mapping else None)
        ),
        "fts_shortlist_size": (
            config.get("fts_shortlist_size")
            == (FTS_SHORTLIST_SIZE if expected_mapping else None)
        ),
        "fts_table_present": (
            (config.get("fts_table") is not None) is expected_mapping
        ),
    }
    observed = {
        "retrieval_index_mode": config.get("retrieval_index_mode"),
        "lexical_backend": config.get("lexical_backend"),
        "collection_mapping_used": config.get("collection_mapping_used"),
        "backend_fallback_reason": config.get("backend_fallback_reason"),
        "fts_ranking_mode": config.get("fts_ranking_mode"),
        "fts_shortlist_size": config.get("fts_shortlist_size"),
        "fts_table": config.get("fts_table"),
    }
    return checks, observed


def _query_row(
    *,
    size: int,
    backend: str,
    collection: str,
    phase: str,
    index: int,
    spec: dict[str, Any],
    trace: Any,
    wall_latency_ms: float,
    counters: dict[str, int],
) -> dict[str, Any]:
    trace_config = dict(trace.config or {})
    checks, observed = _expected_query_verification(
        backend,
        trace_config,
    )
    candidate_ids = [hit.chunk.chunk_id for hit in trace.candidate_hits]
    target_chunk_id = spec.get("target_chunk_id")
    target_rank = None
    if target_chunk_id is not None:
        for rank, chunk_id in enumerate(candidate_ids, start=1):
            if chunk_id == target_chunk_id:
                target_rank = rank
                break
    row: dict[str, Any] = {
        "kind": "query",
        "schema": BENCHMARK_SCHEMA,
        "size": size,
        "backend": backend,
        "collection": collection,
        "phase": phase,
        "query_index": index,
        "query_id": spec.get("query_id"),
        "query": spec.get("text"),
        "target_global_index": spec.get("target_global_index"),
        "target_chunk_id": target_chunk_id,
        "target_unique_token": spec.get("target_unique_token"),
        "timestamp_utc": _utc_now_iso(),
        "wall_latency_ms": round(wall_latency_ms, 4),
        "trace_latency_ms": round(float(trace.latency_ms), 4),
        "candidate_hit_count": len(candidate_ids),
        "candidate_hit_ids": candidate_ids,
        "selected_hit_count": len(trace.selected_hits),
        "target_rank": target_rank,
        "target_in_top5": bool(target_rank is not None and target_rank <= 5),
        "errors": list(trace.errors or []),
        "counters": counters,
        "trace_config": observed,
        "config_checks": checks,
        "verification_ok": bool(all(checks.values())),
        "candidate_pool_size": trace_config.get("candidate_pool_size"),
        "vector_candidates": trace_config.get("vector_candidates"),
        "lexical_candidates": trace_config.get("lexical_candidates"),
        "merged_candidates": trace_config.get("merged_candidates"),
        "collection_active_chunks": trace_config.get(
            "collection_active_chunks"
        ),
        "vector_active_filter": trace_config.get("vector_active_filter"),
        "vector_overfetch_count": trace_config.get(
            "vector_overfetch_count"
        ),
        "vector_store_count": trace_config.get("vector_store_count"),
        "effective_rerank_mode": trace_config.get("effective_rerank_mode"),
        "rerank_fallback": trace_config.get("rerank_fallback"),
    }
    return row


def worker_query(args: argparse.Namespace) -> int:
    """Worker mode: warmup + measured queries for one (size, backend)."""
    output_dir = Path(args.output_dir).resolve()
    runtime_root = Path(args.runtime_root).resolve()
    query_count = (
        int(args.queries[0])
        if args.queries
        else (10 if args.size <= 10000 else 5)
    )
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{args.size}-{args.backend}-query.json"
    raw_jsonl_path = raw_dir / f"{args.size}-{args.backend}-query.jsonl"
    result: dict[str, Any] = {
        "kind": "query",
        "schema": BENCHMARK_SCHEMA,
        "status": "failed",
        "size": args.size,
        "backend": args.backend,
        "collection": args.collection,
        "queries_requested": query_count,
        "warmup_requested": args.warmup,
        "started_at": _utc_now_iso(),
        "errors": [],
        "raw_query_jsonl": str(raw_jsonl_path),
    }
    worker_started = perf_counter()
    handle = None
    try:
        _assert_safe_runtime_root(runtime_root)
        runtime_dir = _runtime_dir(runtime_root, args.size, args.backend)
        if not (runtime_dir / "evidence_lab.db").exists():
            raise RuntimeError(
                f"runtime database missing: {runtime_dir}; run --build first"
            )
        settings = benchmark_settings(
            runtime_dir,
            backend=args.backend,
            collection=args.collection,
            dimension=args.dimension,
        )
        started = _utc_now_iso()
        setup_started = perf_counter()
        metadata_store = CountingMetadataStore(settings.sqlite_path)
        vector_store = CountingVectorStore(
            settings.chroma_path,
            collection_name=args.collection,
        )
        embedder = FakeEmbedder(args.dimension)
        service = RetrievalService(
            settings=settings,
            embedder=embedder,
            metadata_store=metadata_store,
            vector_store=vector_store,
        )
        setup_seconds = perf_counter() - setup_started
        queries = _queries_for_size(args.size, query_count)
        handle = open(raw_jsonl_path, "w", encoding="utf-8", newline="\n")

        def emit(row: dict[str, Any]) -> None:
            assert handle is not None
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()

        warmup_row: dict[str, Any] | None = None
        warmup_error: str | None = None
        if args.warmup > 0:
            for warm_index in range(args.warmup):
                before = _combined_counters(metadata_store, vector_store)
                step = perf_counter()
                try:
                    trace = service.retrieve(_WARMUP_QUERY, persist=False)
                except Exception as exc:  # noqa: BLE001
                    warmup_error = f"{type(exc).__name__}: {exc}"
                    result["errors"].append(f"warmup_error: {warmup_error}")
                    break
                wall_ms = (perf_counter() - step) * 1000.0
                after = _combined_counters(metadata_store, vector_store)
                row = _query_row(
                    size=args.size,
                    backend=args.backend,
                    collection=args.collection,
                    phase="warmup",
                    index=warm_index,
                    spec={
                        "query_id": "warmup",
                        "text": _WARMUP_QUERY,
                    },
                    trace=trace,
                    wall_latency_ms=wall_ms,
                    counters=_counter_delta(before, after),
                )
                emit(row)
                warmup_row = row
        warmup_latency_ms = (
            warmup_row["wall_latency_ms"] if warmup_row is not None else None
        )
        traces_before = metadata_store.count_traces()
        measured_rows: list[dict[str, Any]] = []
        measured_latencies: list[float] = []
        peak_before = read_peak_working_set_bytes()

        def run_measured() -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for index, spec in enumerate(queries):
                before = _combined_counters(metadata_store, vector_store)
                step = perf_counter()
                trace = service.retrieve(spec["text"], persist=False)
                wall_ms = (perf_counter() - step) * 1000.0
                after = _combined_counters(metadata_store, vector_store)
                row = _query_row(
                    size=args.size,
                    backend=args.backend,
                    collection=args.collection,
                    phase="measured",
                    index=index,
                    spec=spec,
                    trace=trace,
                    wall_latency_ms=wall_ms,
                    counters=_counter_delta(before, after),
                )
                emit(row)
                rows.append(row)
                measured_latencies.append(wall_ms)
            return rows

        measured_rows, peak = measure_peak_memory(run_measured)
        peak_after = read_peak_working_set_bytes()
        traces_after = metadata_store.count_traces()
        latency_stats = _latency_stats(measured_latencies)
        trace_latencies = [
            float(row["trace_latency_ms"]) for row in measured_rows
        ]
        verification_failures = [
            {
                "query_id": row["query_id"],
                "checks": row["config_checks"],
                "observed": row["trace_config"],
            }
            for row in measured_rows
            if not row["verification_ok"]
        ]
        error_rows = [
            {"query_id": row["query_id"], "errors": row["errors"]}
            for row in measured_rows
            if row["errors"]
        ]
        measured_sum = sum(measured_latencies)
        result.update(
            {
                "status": "ok",
                "finished_at": _utc_now_iso(),
                "worker_seconds": round(perf_counter() - worker_started, 4),
                "runtime_dir": str(runtime_dir),
                "timings": {
                    "setup_seconds": round(setup_seconds, 4),
                    "total_worker_seconds": round(
                        perf_counter() - worker_started,
                        4,
                    ),
                },
                "warmup": {
                    "count": args.warmup,
                    "ok": warmup_error is None
                    and (args.warmup == 0 or warmup_row is not None),
                    "latency_ms": warmup_latency_ms,
                    "error": warmup_error,
                },
                "queries": {
                    "requested": query_count,
                    "measured": len(measured_rows),
                    "distinct_queries": len(
                        {row["query"] for row in measured_rows}
                    ),
                    "targets": [
                        {
                            "query_id": spec["query_id"],
                            "target_global_index": spec[
                                "target_global_index"
                            ],
                            "target_chunk_id": spec["target_chunk_id"],
                        }
                        for spec in queries
                    ],
                    "examples": [
                        {
                            "query_id": spec["query_id"],
                            "query": spec["text"],
                            "target_chunk_id": spec["target_chunk_id"],
                        }
                        for spec in queries[:3]
                    ],
                },
                "summary": {
                    "count": latency_stats["count"],
                    "mean_ms": latency_stats["mean_ms"],
                    "p50_ms": latency_stats["p50_ms"],
                    "p95_ms": latency_stats["p95_ms"],
                    "min_ms": latency_stats["min_ms"],
                    "max_ms": latency_stats["max_ms"],
                    "sum_ms": latency_stats["sum_ms"],
                    "throughput_qps": (
                        round(len(measured_rows) / (measured_sum / 1000.0), 4)
                        if measured_sum > 0
                        else None
                    ),
                    "wall_seconds_measured": round(measured_sum / 1000.0, 4),
                    "trace_latency_mean_ms": (
                        round(sum(trace_latencies) / len(trace_latencies), 4)
                        if trace_latencies
                        else None
                    ),
                    "trace_latency_p95_ms": (
                        round(
                            _percentile_nearest_rank(trace_latencies, 0.95),
                            4,
                        )
                        if trace_latencies
                        else None
                    ),
                    "target_retrieved_count": sum(
                        1
                        for row in measured_rows
                        if row["target_rank"] is not None
                    ),
                    "target_top5_count": sum(
                        1 for row in measured_rows if row["target_in_top5"]
                    ),
                    "candidate_hit_count_min": min(
                        (row["candidate_hit_count"] for row in measured_rows),
                        default=0,
                    ),
                    "candidate_hit_count_max": max(
                        (row["candidate_hit_count"] for row in measured_rows),
                        default=0,
                    ),
                    "error_count": sum(
                        len(row["errors"]) for row in measured_rows
                    ),
                    "verification_failure_count": len(
                        verification_failures
                    ),
                    "verification_ok": not verification_failures,
                    "counters_total": _sum_counter_rows(measured_rows),
                    "counters_per_query": {
                        row["query_id"]: row["counters"]
                        for row in measured_rows
                    },
                },
                "verification": {
                    "ok": not verification_failures,
                    "failures": verification_failures,
                    "expected": {
                        "retrieval_index_mode": args.backend,
                        "lexical_backend": (
                            "legacy_coverage"
                            if args.backend == "legacy"
                            else "fts5_bm25+coverage"
                        ),
                        "collection_mapping_used": args.backend == "fts",
                        "backend_fallback_reason": (
                            "forced_legacy"
                            if args.backend == "legacy"
                            else None
                        ),
                        "fts_ranking_mode": (
                            FTS_RANKING_MODE
                            if args.backend == "fts"
                            else None
                        ),
                        "fts_shortlist_size": (
                            FTS_SHORTLIST_SIZE
                            if args.backend == "fts"
                            else None
                        ),
                    },
                },
                "error_rows": error_rows,
                "persist": False,
                "traces": {
                    "before": traces_before,
                    "after": traces_after,
                    "written": traces_after - traces_before,
                },
                "peak": peak.to_dict(),
                "peak_before_bytes": peak_before,
                "peak_after_bytes": peak_after,
                "peak_scope_note": (
                    "psapi PeakWorkingSetSize is process-lifetime peak in the "
                    "isolated query worker; it includes imports, Chroma "
                    "client startup, HNSW load, warmup and measured queries"
                ),
                "settings": _settings_snapshot(settings),
                "raw_query_jsonl": str(raw_jsonl_path),
                "raw_query_jsonl_rows": len(measured_rows)
                + (1 if warmup_row is not None else 0),
                "started_measurements_at": started,
            }
        )
        result["settings"]["collection"] = args.collection
        if verification_failures:
            result["errors"].append(
                f"verification failed for {len(verification_failures)} query"
                "(ies)"
            )
        if error_rows:
            result["errors"].append(
                f"retrieval errors on {len(error_rows)} query(ies)"
            )
        if warmup_error is not None:
            result["errors"].append(f"warmup failed: {warmup_error}")
    except Exception as exc:  # noqa: BLE001 - worker must preserve partial raw
        result["status"] = "failed"
        result["finished_at"] = _utc_now_iso()
        result["worker_seconds"] = round(perf_counter() - worker_started, 4)
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["traceback"] = traceback.format_exc()
    finally:
        if handle is not None:
            handle.close()
    _write_json(raw_path, result)
    summary = result.get("summary") or {}
    print(
        f"[query] size={args.size} backend={args.backend} "
        f"status={result['status']} p50={summary.get('p50_ms')}ms "
        f"p95={summary.get('p95_ms')}ms qps={summary.get('throughput_qps')} "
        f"raw={raw_path}",
        flush=True,
    )
    return 0 if result["status"] == "ok" else 1


# ---------------------------------------------------------------------------
# EXPLAIN QUERY PLAN capture (actual SQLite plans on the built runtime DBs)
# ---------------------------------------------------------------------------


def _rows_to_dicts(rows: Iterable[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        payload = dict(row)
        result.append(
            {
                "id": int(payload.get("id", 0)),
                "parent": int(payload.get("parent", 0)),
                "notused": int(payload.get("notused", 0)),
                "detail": str(payload.get("detail", "")),
            }
        )
    return result


def _explain(
    connection: sqlite3.Connection,
    sql: str,
    params: Sequence[Any],
) -> dict[str, Any]:
    rows = connection.execute(
        "EXPLAIN QUERY PLAN " + sql,
        list(params),
    ).fetchall()
    return {
        "sql": sql.strip(),
        "params": [str(param)[:120] for param in params],
        "plan": _rows_to_dicts(rows),
    }


def _plan_details(plan: dict[str, Any]) -> list[str]:
    return [entry["detail"] for entry in plan["plan"]]


def capture_query_plans(
    *,
    size: int,
    runtime_root: Path,
    collection: str,
    queries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Capture actual EXPLAIN QUERY PLAN output on both runtime databases."""
    legacy_db = _runtime_dir(runtime_root, size, "legacy") / "evidence_lab.db"
    fts_db = _runtime_dir(runtime_root, size, "fts") / "evidence_lab.db"
    query_text = queries[0]["text"] if queries else _WARMUP_QUERY
    match_expression = fts_match_query(query_text) or '"bench"'
    table = fts_table_name(collection)
    fts_match_sql = (
        f'SELECT chunk_id, -bm25("{table}", 1.0, '
        f"{LEXICAL_HEADING_WEIGHT:.6f}) AS score "
        f'FROM "{table}" WHERE "{table}" MATCH ? '
        "ORDER BY score DESC, chunk_id ASC LIMIT ?"
    )
    legacy_scan_sql = """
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
    plans: dict[str, Any] = {
        "size": size,
        "collection": collection,
        "captured_at": _utc_now_iso(),
        "fts_table": table,
        "example_query": query_text,
        "fts_match_expression": match_expression,
        "available": {},
    }
    if fts_db.exists():
        connection = sqlite3.connect(fts_db)
        connection.row_factory = sqlite3.Row
        try:
            batch_ids = [
                str(row[0])
                for row in connection.execute(
                    "SELECT chunk_id FROM collection_chunks "
                    "WHERE collection = ? AND is_active = 1 "
                    "ORDER BY chunk_id LIMIT ?",
                    (collection, CANDIDATE_POOL_SIZE),
                ).fetchall()
            ]
            placeholders = ",".join("?" for _ in batch_ids)
            batch_fetch_sql = (
                _CHUNK_DOCUMENT_SELECT
                + " JOIN collection_chunks AS cc"
                " ON cc.chunk_id = c.chunk_id"
                " AND cc.document_id = c.document_id"
                " WHERE cc.collection = ? AND cc.is_active = 1"
                f" AND c.chunk_id IN ({placeholders})"
            )
            count_active_sql = (
                "SELECT COUNT(*) FROM collection_chunks "
                "WHERE collection = ? AND is_active = 1"
            )
            fts_plan = _explain(
                connection,
                fts_match_sql,
                (match_expression, FTS_SHORTLIST_SIZE),
            )
            batch_plan = _explain(
                connection,
                batch_fetch_sql,
                [collection, *batch_ids],
            )
            count_plan = _explain(
                connection,
                count_active_sql,
                [collection],
            )
            fts_details = _plan_details(fts_plan)
            batch_details = _plan_details(batch_plan)
            full_scan_re = re.compile(r"\bSCAN\s+(c|chunks)\b")
            plans["fts_match"] = fts_plan
            plans["batch_fetch_by_ids"] = batch_plan
            plans["batch_fetch_ids_parameter_count"] = len(batch_ids)
            plans["count_active_chunks"] = count_plan
            plans["derived"] = {
                "fts_match_uses_virtual_table_index": any(
                    "VIRTUAL TABLE INDEX" in detail.upper()
                    for detail in fts_details
                ),
                "fts_match_scans_chunks_table": any(
                    full_scan_re.search(detail) for detail in fts_details
                ),
                "batch_fetch_uses_index_search": any(
                    "SEARCH" in detail.upper() for detail in batch_details
                ),
                "batch_fetch_scans_chunks_table": any(
                    full_scan_re.search(detail) for detail in batch_details
                ),
            }
            plans["available"]["fts"] = True
        finally:
            connection.close()
    else:
        plans["available"]["fts"] = False
    if legacy_db.exists():
        connection = sqlite3.connect(legacy_db)
        connection.row_factory = sqlite3.Row
        try:
            legacy_plan = _explain(connection, legacy_scan_sql, ())
            legacy_details = _plan_details(legacy_plan)
            plans["legacy_full_scan"] = legacy_plan
            plans["derived"] = {
                **plans.get("derived", {}),
                "legacy_full_scan_scans_chunks_table": any(
                    re.search(r"\bSCAN\s+(c|chunks)\b", detail)
                    for detail in legacy_details
                ),
                "legacy_full_scan_uses_temp_btree": any(
                    "TEMP B-TREE" in detail.upper()
                    for detail in legacy_details
                ),
            }
            plans["available"]["legacy"] = True
        finally:
            connection.close()
    else:
        plans["available"]["legacy"] = False
    return plans


# ---------------------------------------------------------------------------
# Real dev quality evaluation
# ---------------------------------------------------------------------------


def _load_questions() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    questions = load_jsonl(DATASET_PATH)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    dev_ids = [str(item) for item in splits["dev"]]
    test_ids = [str(item) for item in splits["test"]]
    info = {
        "dataset_path": str(DATASET_PATH),
        "dataset_sha256": _file_sha256(DATASET_PATH),
        "splits_path": str(SPLITS_PATH),
        "question_count": len(questions),
        "split_version": splits.get("version"),
        "dev_question_ids": dev_ids,
        "test_question_ids": test_ids,
        "dev_question_count": len(dev_ids),
        "test_question_count": len(test_ids),
    }
    return questions, info


def _arm_config_subset(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "experiment_name",
        "collection",
        "dataset_split",
        "evaluation_mode",
        "retrieval_index_mode",
        "fts_ranking_mode",
        "fts_shortlist_size",
        "rerank_mode",
        "rerank_model",
        "rerank_model_revision",
        "rerank_device",
        "rerank_fallback",
        "lexical_recall_enabled",
        "lexical_heading_weight",
        "rerank_vector_weight",
        "rerank_lexical_weight",
        "candidate_pool_size",
        "top_k",
        "context_k",
        "source_diversity_penalty",
        "context_dedup_enabled",
        "rrf_k",
        "evidence_gate_enabled",
        "evidence_gate_threshold_version",
        "embedding_model",
        "code_revision",
        "repeat_index",
    )
    return {key: config.get(key) for key in keys if key in config}


def _arm_fallback_report(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    effective_modes = Counter(
        str(row.get("effective_rerank_mode")) for row in rows
    )
    requested_modes = Counter(
        str((row.get("experiment_config") or {}).get("rerank_mode"))
        for row in rows
    )
    fallback_flags = sum(1 for row in rows if bool(row.get("rerank_fallback")))
    rerank_fallback_flags = sum(
        1 for row in rows if bool((row.get("rerank") or {}).get("fallback"))
    )
    fallback_reasons = Counter(
        str((row.get("rerank") or {}).get("fallback_reason"))
        for row in rows
        if (row.get("rerank") or {}).get("fallback_reason")
    )
    scorer_loaded = Counter(
        str(((row.get("rerank") or {}).get("scorer") or {}).get("loaded"))
        for row in rows
    )
    effective_ne_requested = [
        str(row.get("id"))
        for row in rows
        if str(row.get("effective_rerank_mode"))
        != str((row.get("experiment_config") or {}).get("rerank_mode"))
    ]
    return {
        "rerank_fallback_flag_count": fallback_flags,
        "rerank_fallback_dict_flag_count": rerank_fallback_flags,
        "effective_ne_requested_count": len(effective_ne_requested),
        "effective_ne_requested_question_ids": effective_ne_requested,
        "fallback_total": max(
            fallback_flags,
            rerank_fallback_flags,
            len(effective_ne_requested),
        ),
        "effective_modes": dict(sorted(effective_modes.items())),
        "requested_modes": dict(sorted(requested_modes.items())),
        "fallback_reasons": dict(sorted(fallback_reasons.items())),
        "scorer_loaded": dict(sorted(scorer_loaded.items())),
    }


def evaluate_quality(quality_dir: Path) -> dict[str, Any]:
    """Evaluate the nine real dev quality arms from their saved JSONL traces."""
    questions, dataset_info = _load_questions()
    question_by_id = {str(q["id"]): q for q in questions}
    dev_ids = set(dataset_info["dev_question_ids"])
    test_ids = set(dataset_info["test_question_ids"])
    arms: list[dict[str, Any]] = []
    missing_arms: list[str] = []
    arm_hit_lists: dict[str, dict[str, list[str]]] = {}
    for arm in QUALITY_ARMS:
        path = quality_dir / arm["file"]
        entry: dict[str, Any] = {
            "arm": arm["arm"],
            "file": str(path),
            "label": arm["label"],
            "backend": arm["backend"],
            "rerank": arm["rerank"],
            "status": "missing",
            "errors": [],
        }
        if not path.exists():
            missing_arms.append(arm["arm"])
            entry["errors"].append("quality JSONL file is missing")
            arms.append(entry)
            continue
        try:
            rows = load_jsonl(path)
            result_ids = {str(row["id"]) for row in rows}
            unknown = sorted(result_ids - set(question_by_id))
            if unknown:
                raise ValueError(
                    "result ids not present in questions dataset: "
                    + ", ".join(unknown)
                )
            # evaluate_retrieval requires question and result IDs to match
            # exactly.  The quality runs cover the frozen dev split (35 of the
            # 50 questions); the 15 test questions were not run.  We pass the
            # dev subset (all question IDs that have results) and record the
            # full-dataset context explicitly.
            eval_questions = [
                question
                for question in questions
                if str(question["id"]) in result_ids
            ]
            if len(eval_questions) != len(rows):
                raise ValueError(
                    "duplicate or unmatched question ids in results"
                )
            metrics = evaluate_retrieval(
                eval_questions,
                rows,
                k=5,
                hits_field="candidate_hits",
            )
            latencies = [float(row["latency_ms"]) for row in rows]
            latency_stats = _latency_stats(latencies)
            config_list = [
                row.get("experiment_config") or {} for row in rows
            ]
            configs = {
                json.dumps(config, ensure_ascii=False, sort_keys=True)
                for config in config_list
            }
            first_config = config_list[0] if config_list else {}
            per_question: list[dict[str, Any]] = []
            hit_lists: dict[str, list[str]] = {}
            for score in metrics.per_question:
                result = next(
                    row for row in rows if str(row["id"]) == score.id
                )
                hit_ids = [
                    str(hit.get("chunk_id"))
                    for hit in (result.get("candidate_hits") or [])
                ]
                hit_lists[score.id] = hit_ids
                per_question.append(
                    {
                        **score.to_dict(),
                        "query": question_by_id[score.id]["query"],
                        "latency_ms": round(
                            float(result["latency_ms"]),
                            4,
                        ),
                        "candidate_hit_ids": hit_ids,
                    }
                )
            arm_hit_lists[arm["arm"]] = hit_lists
            entry.update(
                {
                    "status": "ok",
                    "row_count": len(rows),
                    "result_ids_sha256": hashlib.sha256(
                        ",".join(sorted(result_ids)).encode("utf-8")
                    ).hexdigest(),
                    "config_consistent": len(configs) == 1,
                    "config": _arm_config_subset(first_config),
                    "raw_experiment_config_keys": sorted(first_config),
                    "metrics": {
                        "k": 5,
                        "hits_field": "candidate_hits",
                        "question_count": metrics.question_count,
                        "evaluated_question_count": (
                            metrics.evaluated_question_count
                        ),
                        "skipped_question_ids": list(
                            metrics.skipped_question_ids
                        ),
                        "expected_evidence_count": (
                            metrics.expected_evidence_count
                        ),
                        "covered_evidence_count": (
                            metrics.covered_evidence_count
                        ),
                        "recall_at_5": round(metrics.recall_at_k, 6),
                        "mrr_at_5": round(metrics.mrr_at_k, 6),
                        "ndcg_at_5": round(metrics.ndcg_at_k, 6),
                    },
                    "latency": {
                        "source": (
                            "result.latency_ms (retrieval-only runs; "
                            "includes embedding + Chroma + lexical + rerank; "
                            "excludes answer LLM)"
                        ),
                        "mean_ms": latency_stats["mean_ms"],
                        "p50_ms": latency_stats["p50_ms"],
                        "p95_ms": latency_stats["p95_ms"],
                        "min_ms": latency_stats["min_ms"],
                        "max_ms": latency_stats["max_ms"],
                    },
                    "fallback": _arm_fallback_report(rows),
                    "error_count": sum(
                        len(row.get("errors") or []) for row in rows
                    ),
                    "zero_candidate_count": sum(
                        1
                        for row in rows
                        if not (row.get("candidate_hits") or [])
                    ),
                    "candidate_hit_count_min": min(
                        (len(row.get("candidate_hits") or []) for row in rows),
                        default=0,
                    ),
                    "candidate_hit_count_max": max(
                        (len(row.get("candidate_hits") or []) for row in rows),
                        default=0,
                    ),
                    "per_question": per_question,
                    "file_sha256": _file_sha256(path),
                    "file_bytes": path.stat().st_size,
                    "file_mtime_utc": datetime.fromtimestamp(
                        path.stat().st_mtime,
                        tz=UTC,
                    ).isoformat(),
                }
            )
            # Traceability gap: fts-bm25-linear was produced before the FTS
            # config fields were recorded.  Flag it rather than inventing them.
            if "fts_ranking_mode" not in first_config and arm["backend"] == "fts":
                entry["config_gaps"] = [
                    "experiment_config has no fts_ranking_mode / "
                    "fts_shortlist_size field; arm identity comes from the "
                    "file name and from raw_candidates lexical_score values "
                    "> 1 (BM25 raw scores), not from recorded config"
                ]
        except Exception as exc:  # noqa: BLE001 - report honest arm failure
            entry["status"] = "failed"
            entry["errors"].append(f"{type(exc).__name__}: {exc}")
        arms.append(entry)
    # Pairwise contrasts vs the legacy linear reference and CE vs coverage.
    arm_by_name = {arm["arm"]: arm for arm in arms}
    reference = arm_by_name.get("legacy-linear")
    reference_metrics = (
        reference.get("metrics") if reference and reference["status"] == "ok"
        else None
    )
    contrasts: list[dict[str, Any]] = []
    if reference_metrics and "legacy-linear" in arm_hit_lists:
        ref_hits = arm_hit_lists["legacy-linear"]
        for arm in arms:
            if arm["arm"] == "legacy-linear" or arm["status"] != "ok":
                continue
            metrics = arm["metrics"]
            hits = arm_hit_lists.get(arm["arm"], {})
            identical = sum(
                1
                for question_id, ids in ref_hits.items()
                if hits.get(question_id) == ids
            )
            lost: list[str] = []
            gained: list[str] = []
            ref_q = {
                item["id"]: item for item in reference.get("per_question", [])
            }
            arm_q = {item["id"]: item for item in arm.get("per_question", [])}
            for question_id, ref_score in ref_q.items():
                other = arm_q.get(question_id)
                if other is None:
                    continue
                if other["covered_count"] < ref_score["covered_count"]:
                    lost.append(question_id)
                elif other["covered_count"] > ref_score["covered_count"]:
                    gained.append(question_id)
            contrasts.append(
                {
                    "reference": "legacy-linear",
                    "arm": arm["arm"],
                    "recall_delta": round(
                        metrics["recall_at_5"]
                        - reference_metrics["recall_at_5"],
                        6,
                    ),
                    "mrr_delta": round(
                        metrics["mrr_at_5"] - reference_metrics["mrr_at_5"],
                        6,
                    ),
                    "ndcg_delta": round(
                        metrics["ndcg_at_5"]
                        - reference_metrics["ndcg_at_5"],
                        6,
                    ),
                    "covered_delta": (
                        metrics["covered_evidence_count"]
                        - reference_metrics["covered_evidence_count"]
                    ),
                    "lost_questions": lost,
                    "lost_queries": [
                        {
                            "id": question_id,
                            "query": question_by_id[question_id]["query"],
                        }
                        for question_id in lost
                    ],
                    "gained_questions": gained,
                    "identical_top5_hit_lists": identical,
                    "evaluated_questions": metrics[
                        "evaluated_question_count"
                    ],
                    "mean_latency_delta_ms": round(
                        arm["latency"]["mean_ms"]
                        - reference["latency"]["mean_ms"],
                        2,
                    ),
                    "fallback_total": arm["fallback"]["fallback_total"],
                }
            )
    result = {
        "schema": BENCHMARK_SCHEMA,
        "generated_at": _utc_now_iso(),
        "quality_dir": str(quality_dir),
        "dataset": {
            **dataset_info,
            "split_run": "dev",
            "evaluated_question_ids": sorted(
                {
                    str(row["id"])
                    for arm in arms
                    if arm["status"] == "ok"
                    for row in load_jsonl(Path(arm["file"]))
                }
            ),
            "note": (
                "The nine quality runs cover the frozen dev split: 35 of 50 "
                "questions, 36 expected evidence items. evaluate_retrieval "
                "requires exact ID matching, so it is called with the 35 dev "
                "questions that have results; the 15 test questions were not "
                "run. The synthetic performance corpus is NOT used here."
            ),
        },
        "arms": arms,
        "missing_arms": missing_arms,
        "contrasts_vs_legacy_linear": contrasts,
        "metric_definitions": {
            "recall_at_5": (
                "covered expected evidence items / total expected evidence "
                "items over the evaluated questions, hits_field=candidate_hits"
            ),
            "mrr_at_5": (
                "mean reciprocal rank of the first hit covering any expected "
                "evidence item in top 5"
            ),
            "ndcg_at_5": (
                "mean nDCG@5 with binary first-cover relevance labels"
            ),
            "latency": (
                "result.latency_ms from retrieval-only runs; p50/p95 use "
                "nearest-rank percentile"
            ),
            "fallback_total": (
                "rows with rerank_fallback=true, rerank.fallback=true or "
                "effective_rerank_mode != requested rerank_mode"
            ),
        },
    }
    return result


def worker_quality_only(args: argparse.Namespace) -> int:
    result = evaluate_quality(Path(args.quality_dir).resolve())
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "quality-metrics.json"
    _write_json(target, result)
    ok = [
        arm
        for arm in result["arms"]
        if arm["status"] == "ok"
    ]
    print(
        f"[quality] arms_ok={len(ok)}/{len(QUALITY_ARMS)} "
        f"missing={result['missing_arms']} written={target}",
        flush=True,
    )
    for arm in result["arms"]:
        if arm["status"] != "ok":
            print(
                f"  {arm['arm']}: {arm['status']} {arm['errors']}",
                flush=True,
            )
            continue
        metrics = arm["metrics"]
        print(
            f"  {arm['arm']}: recall={metrics['covered_evidence_count']}/"
            f"{metrics['expected_evidence_count']} "
            f"mrr={metrics['mrr_at_5']} ndcg={metrics['ndcg_at_5']} "
            f"avg_ms={arm['latency']['mean_ms']} "
            f"p95_ms={arm['latency']['p95_ms']} "
            f"fallback={arm['fallback']['fallback_total']}",
            flush=True,
        )
    return 0 if not result["missing_arms"] else 1


# ---------------------------------------------------------------------------
# Environment reporting
# ---------------------------------------------------------------------------


def collect_environment() -> dict[str, Any]:
    disk = None
    try:
        usage = shutil.disk_usage(PROJECT_ROOT)
        gib = 1024.0**3
        disk = {
            "path": str(PROJECT_ROOT),
            "total_gib": round(usage.total / gib, 2),
            "used_gib": round(usage.used / gib, 2),
            "free_gib": round(usage.free / gib, 2),
        }
    except OSError:
        pass
    env_keys = (
        "EVIDENCELAB_ENVIRONMENT",
        "EVIDENCELAB_DATA_DIR",
        "EVIDENCELAB_SQLITE_PATH",
        "EVIDENCELAB_CHROMA_PATH",
        "EVIDENCELAB_RETRIEVAL_INDEX_MODE",
        "EVIDENCELAB_FTS_RANKING_MODE",
        "EVIDENCELAB_FTS_SHORTLIST_SIZE",
        "EVIDENCELAB_RERANK_MODE",
        "EVIDENCELAB_CANDIDATE_POOL_SIZE",
        "EVIDENCELAB_TOP_K",
        "EVIDENCELAB_CONTEXT_K",
        "EVIDENCELAB_EMBEDDING_MODEL",
        "HF_HOME",
        "HF_HUB_OFFLINE",
        "ANONYMIZED_TELEMETRY",
    )
    return {
        "captured_at_utc": _utc_now_iso(),
        "captured_at_local": _local_now_iso(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "windows_version": list(platform.win32_ver()),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram": _read_ram_gb(),
        "disk": disk,
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "sqlite_version": sqlite3.sqlite_version,
        "fts5_available": fts5_available(),
        "chromadb_version": _package_version("chromadb"),
        "numpy_version": _package_version("numpy"),
        "pydantic_version": _package_version("pydantic"),
        "pydantic_settings_version": _package_version("pydantic-settings"),
        "sentence_transformers_version": _package_version(
            "sentence-transformers"
        ),
        "pytest_version": _package_version("pytest"),
        "git_revision": _git_revision(),
        "cwd": os.getcwd(),
        "project_root": str(PROJECT_ROOT),
        "selected_env": {
            key: os.environ.get(key) for key in env_keys
        },
        "synthetic_benchmark_uses": {
            "gpu": False,
            "embedding_model": False,
            "llm_api": False,
            "hf_cache_required": False,
        },
    }


def _git_revision() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        return completed.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Orchestration (--run)
# ---------------------------------------------------------------------------


def _wait_for_quality_stability(
    quality_dir: Path,
    *,
    stability_seconds: float,
    timeout_seconds: float,
) -> dict[str, Any]:
    """Wait until all nine quality JSONLs exist and stop changing."""
    expected = [quality_dir / arm["file"] for arm in QUALITY_ARMS]
    started = perf_counter()
    info: dict[str, Any] = {
        "quality_dir": str(quality_dir),
        "expected_files": [str(path) for path in expected],
        "stability_seconds_required": stability_seconds,
        "timeout_seconds": timeout_seconds,
        "waited_seconds": 0.0,
        "missing_files": [],
        "stability_confirmed": False,
        "files": {},
    }
    while True:
        missing = [path for path in expected if not path.exists()]
        if not missing:
            break
        if perf_counter() - started >= timeout_seconds:
            info["missing_files"] = [str(path) for path in missing]
            info["waited_seconds"] = round(perf_counter() - started, 2)
            return info
        time.sleep(min(2.0, max(0.1, timeout_seconds - (perf_counter() - started))))
    if stability_seconds <= 0:
        info["stability_confirmed"] = True
        info["waited_seconds"] = round(perf_counter() - started, 2)
        info["files"] = {
            path.name: {
                "bytes": path.stat().st_size,
                "mtime_utc": datetime.fromtimestamp(
                    path.stat().st_mtime,
                    tz=UTC,
                ).isoformat(),
            }
            for path in expected
        }
        return info
    deadline = started + timeout_seconds
    previous: dict[str, tuple[int, float]] | None = None
    stable_since: float | None = None
    while True:
        current = {
            path.name: (path.stat().st_size, path.stat().st_mtime)
            for path in expected
        }
        now = perf_counter()
        if current == previous:
            if stable_since is None:
                stable_since = now
            elif now - stable_since >= stability_seconds:
                info["stability_confirmed"] = True
                break
        else:
            previous = current
            stable_since = None
        if now >= deadline:
            break
        time.sleep(min(2.0, max(0.1, deadline - now)))
    info["waited_seconds"] = round(perf_counter() - started, 2)
    info["files"] = {
        path.name: {
            "bytes": path.stat().st_size,
            "mtime_utc": datetime.fromtimestamp(
                path.stat().st_mtime,
                tz=UTC,
            ).isoformat(),
        }
        for path in expected
    }
    return info


def _prepare_output_dir(
    output_dir: Path,
    *,
    quality_dir: Path,
) -> None:
    output_dir = output_dir.resolve()
    quality_dir = quality_dir.resolve()
    forbidden = {
        PROJECT_ROOT.resolve(),
        (PROJECT_ROOT / "data").resolve(),
        (PROJECT_ROOT / "data" / "chroma").resolve(),
        (PROJECT_ROOT / ".runtime" / "week5-v1").resolve(),
        quality_dir,
    }
    if output_dir in forbidden:
        raise RuntimeError(
            f"refusing unsafe --output-dir: {output_dir}"
        )
    if quality_dir in output_dir.parents or output_dir in quality_dir.parents:
        raise RuntimeError(
            "refusing --output-dir inside or above the quality results dir: "
            f"{output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("raw", "logs"):
        shutil.rmtree(output_dir / name, ignore_errors=True)
        (output_dir / name).mkdir(parents=True, exist_ok=True)
    for name in (
        "summary.json",
        "environment.json",
        "quality-metrics.json",
        "query-plans.json",
        "build.jsonl",
        "query.jsonl",
        "queries.json",
    ):
        candidate = output_dir / name
        if candidate.exists():
            candidate.unlink()


def _worker_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            # Keep Chroma from attempting telemetry network calls while the
            # benchmark measures local index/retrieval cost.
            "ANONYMIZED_TELEMETRY": "False",
        }
    )
    return env


def _worker_command(
    mode: str,
    *,
    args: argparse.Namespace,
    size: int,
    backend: str,
    queries_count: int,
) -> list[str]:
    return [
        sys.executable,
        str(SCRIPT_PATH),
        f"--{mode}",
        "--size",
        str(size),
        "--backend",
        backend,
        "--runtime-root",
        str(Path(args.runtime_root).resolve()),
        "--output-dir",
        str(Path(args.output_dir).resolve()),
        "--collection",
        args.collection,
        "--dimension",
        str(args.dimension),
        "--queries",
        str(queries_count),
        "--warmup",
        str(args.warmup),
        "--chroma-batch-size",
        str(args.chroma_batch_size),
    ]


def _run_worker(
    *,
    mode: str,
    size: int,
    backend: str,
    args: argparse.Namespace,
    output_dir: Path,
    queries_count: int,
) -> dict[str, Any]:
    command = _worker_command(
        mode,
        args=args,
        size=size,
        backend=backend,
        queries_count=queries_count,
    )
    log_path = output_dir / "logs" / f"{size}-{backend}-{mode}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now_iso()
    started = perf_counter()
    timed_out = False
    returncode: int | None = None
    stdout = ""
    stderr = ""
    try:
        completed = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            env=_worker_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(args.timeout_seconds),
        )
        returncode = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = (
            exc.stdout.decode("utf-8", "replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode("utf-8", "replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        stderr = (
            stderr
            + f"\n[benchmark] worker timed out after "
            f"{args.timeout_seconds}s\n"
        )
    except Exception as exc:  # noqa: BLE001
        stderr = f"[benchmark] failed to launch worker: {type(exc).__name__}: {exc}\n"
    elapsed = perf_counter() - started
    completed_at = _utc_now_iso()
    log_text = (
        f"$ {' '.join(command)}\n"
        f"cwd: {PROJECT_ROOT}\n"
        f"started_at: {started_at}\n"
        f"finished_at: {completed_at}\n"
        f"elapsed_seconds: {elapsed:.4f}\n"
        f"returncode: {returncode}\n"
        f"timed_out: {timed_out}\n"
        f"--- stdout ---\n{stdout}\n"
        f"--- stderr ---\n{stderr}\n"
    )
    log_path.write_text(log_text, encoding="utf-8")
    return {
        "mode": mode,
        "size": size,
        "backend": backend,
        "command": command,
        "cwd": str(PROJECT_ROOT),
        "log_path": str(log_path),
        "started_at": started_at,
        "finished_at": completed_at,
        "elapsed_seconds": round(elapsed, 4),
        "returncode": returncode,
        "timed_out": timed_out,
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
    }


def _read_worker_raw(
    raw_path: Path,
    *,
    fallback: dict[str, Any],
) -> dict[str, Any]:
    if raw_path.exists():
        try:
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
        except (OSError, ValueError) as exc:
            fallback = {
                **fallback,
                "errors": [
                    *fallback.get("errors", []),
                    f"could not parse raw worker output: {exc}",
                ],
            }
    return fallback


def _combine_worker(
    worker: dict[str, Any],
    raw: dict[str, Any],
    *,
    expected_kind: str,
    size: int,
    backend: str,
    raw_path: Path,
) -> dict[str, Any]:
    combined = {
        "size": size,
        "backend": backend,
        "raw_path": str(raw_path),
        "worker": {
            key: worker[key]
            for key in (
                "command",
                "cwd",
                "log_path",
                "started_at",
                "finished_at",
                "elapsed_seconds",
                "returncode",
                "timed_out",
            )
            if key in worker
        },
    }
    if raw.get("kind") != expected_kind:
        combined["status"] = "failed"
        combined["errors"] = [
            f"missing or wrong raw worker output (kind={raw.get('kind')!r}); "
            f"worker timed_out={worker.get('timed_out')} "
            f"returncode={worker.get('returncode')}"
        ]
        return combined
    combined.update(raw)
    combined["worker"] = {
        **combined.get("worker", {}),
        "returncode": worker.get("returncode"),
        "timed_out": worker.get("timed_out"),
        "elapsed_seconds": worker.get("elapsed_seconds"),
    }
    if worker.get("timed_out"):
        combined["status"] = "timeout"
        combined["errors"] = [
            *combined.get("errors", []),
            f"worker timed out after {worker.get('elapsed_seconds')}s",
        ]
    return combined


def _comparisons(
    *,
    sizes: Sequence[int],
    builds: list[dict[str, Any]],
    query_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    build_by_key = {
        (item.get("size"), item.get("backend")): item
        for item in builds
    }
    query_by_key = {
        (item.get("size"), item.get("backend")): item
        for item in query_summaries
    }
    disk_rows: list[dict[str, Any]] = []
    build_rows: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    for size in sizes:
        legacy_build = build_by_key.get((size, "legacy"), {})
        fts_build = build_by_key.get((size, "fts"), {})
        legacy_storage = legacy_build.get("storage") or {}
        fts_storage = fts_build.get("storage") or {}
        if legacy_storage and fts_storage:
            legacy_sqlite = int(legacy_storage.get("sqlite_total_bytes", 0))
            fts_sqlite = int(fts_storage.get("sqlite_total_bytes", 0))
            legacy_chroma = int(legacy_storage.get("chroma_bytes", 0))
            fts_chroma = int(fts_storage.get("chroma_bytes", 0))
            legacy_total = int(legacy_storage.get("total_bytes", 0))
            fts_total = int(fts_storage.get("total_bytes", 0))
            disk_rows.append(
                {
                    "size": size,
                    "legacy": {
                        "sqlite_bytes": legacy_sqlite,
                        "chroma_bytes": legacy_chroma,
                        "total_bytes": legacy_total,
                        "bytes_per_chunk": legacy_storage.get(
                            "bytes_per_chunk"
                        ),
                        "sqlite_bytes_per_chunk": legacy_storage.get(
                            "sqlite_bytes_per_chunk"
                        ),
                        "chroma_bytes_per_chunk": legacy_storage.get(
                            "chroma_bytes_per_chunk"
                        ),
                    },
                    "fts": {
                        "sqlite_bytes": fts_sqlite,
                        "chroma_bytes": fts_chroma,
                        "total_bytes": fts_total,
                        "bytes_per_chunk": fts_storage.get(
                            "bytes_per_chunk"
                        ),
                        "sqlite_bytes_per_chunk": fts_storage.get(
                            "sqlite_bytes_per_chunk"
                        ),
                        "chroma_bytes_per_chunk": fts_storage.get(
                            "chroma_bytes_per_chunk"
                        ),
                    },
                    "fts_minus_legacy": {
                        "sqlite_bytes": fts_sqlite - legacy_sqlite,
                        "sqlite_pct_of_legacy": (
                            round(
                                (fts_sqlite - legacy_sqlite)
                                / legacy_sqlite
                                * 100.0,
                                2,
                            )
                            if legacy_sqlite
                            else None
                        ),
                        "chroma_bytes": fts_chroma - legacy_chroma,
                        "total_bytes": fts_total - legacy_total,
                        "total_pct_of_legacy": (
                            round(
                                (fts_total - legacy_total)
                                / legacy_total
                                * 100.0,
                                2,
                            )
                            if legacy_total
                            else None
                        ),
                        "sqlite_bytes_per_chunk": round(
                            (fts_sqlite - legacy_sqlite) / size,
                            2,
                        ),
                    },
                    "attribution": (
                        "legacy and fts runtimes hold identical documents, "
                        "chunks and vectors; the SQLite delta is the mapping "
                        "(collection_documents + collection_chunks) + FTS5 "
                        "shadow tables + collection row overhead"
                    ),
                }
            )
        if legacy_build.get("status") == "ok" and fts_build.get("status") == "ok":
            legacy_timing = legacy_build.get("timings") or {}
            fts_timing = fts_build.get("timings") or {}
            legacy_index = legacy_timing.get("index_write_seconds")
            fts_index = fts_timing.get("index_write_seconds")
            build_rows.append(
                {
                    "size": size,
                    "legacy_index_write_seconds": legacy_index,
                    "fts_index_write_seconds": fts_index,
                    "fts_minus_legacy_index_write_seconds": (
                        round(fts_index - legacy_index, 4)
                        if fts_index is not None and legacy_index is not None
                        else None
                    ),
                    "fts_index_write_pct_of_legacy": (
                        round(fts_index / legacy_index * 100.0, 2)
                        if fts_index and legacy_index
                        else None
                    ),
                    "legacy_sqlite_write_seconds": legacy_timing.get(
                        "sqlite_write_seconds"
                    ),
                    "fts_sqlite_write_seconds": fts_timing.get(
                        "sqlite_write_seconds"
                    ),
                    "legacy_chroma_upsert_seconds": legacy_timing.get(
                        "chroma_upsert_seconds"
                    ),
                    "fts_chroma_upsert_seconds": fts_timing.get(
                        "chroma_upsert_seconds"
                    ),
                    "fts_mapping_fts_seconds": fts_timing.get(
                        "mapping_fts_seconds"
                    ),
                    "legacy_peak_megabytes": (
                        legacy_build.get("peak") or {}
                    ).get("peak_megabytes"),
                    "fts_peak_megabytes": (
                        fts_build.get("peak") or {}
                    ).get("peak_megabytes"),
                    "note": (
                        "index_write_seconds excludes synthetic corpus "
                        "generation and store startup; both backends read the "
                        "same cached corpus file and write identical documents/"
                        "chunks/vectors"
                    ),
                }
            )
        legacy_query = query_by_key.get((size, "legacy"), {})
        fts_query = query_by_key.get((size, "fts"), {})
        if (
            legacy_query.get("status") == "ok"
            and fts_query.get("status") == "ok"
        ):
            legacy_summary = legacy_query.get("summary") or {}
            fts_summary = fts_query.get("summary") or {}
            legacy_p50 = legacy_summary.get("p50_ms")
            fts_p50 = fts_summary.get("p50_ms")
            legacy_p95 = legacy_summary.get("p95_ms")
            fts_p95 = fts_summary.get("p95_ms")
            legacy_qps = legacy_summary.get("throughput_qps")
            fts_qps = fts_summary.get("throughput_qps")
            legacy_counters = legacy_summary.get("counters_total") or {}
            fts_counters = fts_summary.get("counters_total") or {}
            query_rows.append(
                {
                    "size": size,
                    "legacy_p50_ms": legacy_p50,
                    "fts_p50_ms": fts_p50,
                    "p50_speedup_x": (
                        round(legacy_p50 / fts_p50, 2)
                        if fts_p50
                        else None
                    ),
                    "legacy_p95_ms": legacy_p95,
                    "fts_p95_ms": fts_p95,
                    "p95_speedup_x": (
                        round(legacy_p95 / fts_p95, 2)
                        if fts_p95
                        else None
                    ),
                    "legacy_mean_ms": legacy_summary.get("mean_ms"),
                    "fts_mean_ms": fts_summary.get("mean_ms"),
                    "legacy_throughput_qps": legacy_qps,
                    "fts_throughput_qps": fts_qps,
                    "throughput_ratio_x": (
                        round(fts_qps / legacy_qps, 2)
                        if fts_qps and legacy_qps
                        else None
                    ),
                    "legacy_peak_megabytes": (
                        legacy_query.get("peak") or {}
                    ).get("peak_megabytes"),
                    "fts_peak_megabytes": (
                        fts_query.get("peak") or {}
                    ).get("peak_megabytes"),
                    "legacy_list_chunks_with_documents_calls": int(
                        legacy_counters.get(
                            "metadata.list_chunks_with_documents", 0
                        )
                    ),
                    "fts_list_chunks_with_documents_calls": int(
                        fts_counters.get(
                            "metadata.list_chunks_with_documents", 0
                        )
                    ),
                    "legacy_list_chunk_ids_calls": int(
                        legacy_counters.get("vector.list_chunk_ids", 0)
                    ),
                    "fts_list_chunk_ids_calls": int(
                        fts_counters.get("vector.list_chunk_ids", 0)
                    ),
                    "legacy_fts_search_calls": int(
                        legacy_counters.get("metadata.fts_search", 0)
                    ),
                    "fts_fts_search_calls": int(
                        fts_counters.get("metadata.fts_search", 0)
                    ),
                    "legacy_batch_fetch_calls": int(
                        legacy_counters.get(
                            "metadata.get_chunks_with_documents_by_ids", 0
                        )
                    ),
                    "fts_batch_fetch_calls": int(
                        fts_counters.get(
                            "metadata.get_chunks_with_documents_by_ids", 0
                        )
                    ),
                    "measured_queries": legacy_summary.get("count"),
                }
            )
    return {
        "disk": disk_rows,
        "build": build_rows,
        "query": query_rows,
    }


def _resolve_query_counts(
    sizes: Sequence[int],
    values: Sequence[int] | None,
) -> dict[int, int]:
    """Resolve query counts: explicit per-size, one for all, or auto."""
    if values is None:
        return {
            size: (10 if size <= 10000 else 5)
            for size in sizes
        }
    if len(values) == 1:
        return {size: int(values[0]) for size in sizes}
    if len(values) != len(sizes):
        raise ValueError(
            "--queries must be one value for all sizes or one value per "
            f"--sizes entry ({len(sizes)} values), got {len(values)}"
        )
    return {
        size: int(value)
        for size, value in zip(sizes, values, strict=True)
    }


def run_all(args: argparse.Namespace) -> int:
    started_at = _utc_now_iso()
    started = perf_counter()
    output_dir = Path(args.output_dir).resolve()
    runtime_root = Path(args.runtime_root).resolve()
    quality_dir = Path(args.quality_dir).resolve()
    sizes = [int(size) for size in args.sizes]
    queries_per_size = _resolve_query_counts(sizes, args.queries)
    _assert_safe_runtime_root(runtime_root)
    _prepare_output_dir(output_dir, quality_dir=quality_dir)
    environment = collect_environment()
    _write_json(output_dir / "environment.json", environment)
    config = _benchmark_config(
        collection=args.collection,
        dimension=args.dimension,
        queries_by_size=queries_per_size,
        warmup=args.warmup,
        sizes=sizes,
        chroma_batch_size=args.chroma_batch_size,
    )
    summary: dict[str, Any] = {
        "schema": BENCHMARK_SCHEMA,
        "status": "running",
        "generated_at": _utc_now_iso(),
        "started_at": started_at,
        "command": [sys.executable, str(SCRIPT_PATH), *sys.argv[1:]],
        "cwd": os.getcwd(),
        "project_root": str(PROJECT_ROOT),
        "output_dir": str(output_dir),
        "runtime_root": str(runtime_root),
        "config": config,
        "environment": environment,
        "quality": None,
        "corpora": [],
        "builds": [],
        "queries": [],
        "query_plans": [],
        "comparisons": {"disk": [], "build": [], "query": []},
        "failures": [],
        "artifacts": {},
        "notes": [
            "Synthetic performance corpus and real dev quality corpus are "
            "kept strictly separate; never compare synthetic latency/recall "
            "with real quality numbers.",
            "Synthetic embeddings are deterministic fake hash vectors (no "
            "model, no API); Chroma HNSW is not tuned.",
            "Query latency is measured with RetrievalService.retrieve("
            "persist=False); trace rows are not written.",
            "Build index_write_seconds excludes synthetic corpus generation; "
            "both backends read the same cached corpus file.",
            "LEGACY: every query runs list_chunks_with_documents (full chunk "
            "table + document join) and VectorStore.list_chunk_ids (all "
            "Chroma IDs). FTS: neither call is made; BM25 shortlist 200 then "
            "equal-weight body/heading coverage rerank.",
        ],
    }
    quality_wait: dict[str, Any] | None = None
    try:
        # 1. Wait for stable quality files (never run heavy work while
        #    quality/CE runs are still being written).
        if not args.skip_quality:
            quality_wait = _wait_for_quality_stability(
                quality_dir,
                stability_seconds=args.quality_stability_seconds,
                timeout_seconds=args.quality_wait_timeout,
            )
            summary["quality_wait"] = quality_wait
            quality = evaluate_quality(quality_dir)
            summary["quality"] = {
                "quality_dir": quality["quality_dir"],
                "dataset": quality["dataset"],
                "arm_summaries": [
                    {
                        "arm": arm["arm"],
                        "status": arm["status"],
                        "errors": arm["errors"],
                        "metrics": arm.get("metrics"),
                        "latency": arm.get("latency"),
                        "fallback": arm.get("fallback"),
                        "config": arm.get("config"),
                        "config_gaps": arm.get("config_gaps"),
                    }
                    for arm in quality["arms"]
                ],
                "missing_arms": quality["missing_arms"],
                "contrasts_vs_legacy_linear": quality[
                    "contrasts_vs_legacy_linear"
                ],
                "metrics_file": str(output_dir / "quality-metrics.json"),
            }
            _write_json(output_dir / "quality-metrics.json", quality)
            if quality["missing_arms"]:
                summary["failures"].append(
                    {
                        "stage": "quality",
                        "error": (
                            "missing quality arms: "
                            + ", ".join(quality["missing_arms"])
                        ),
                    }
                )
        else:
            summary["quality"] = {"skipped": True}
        # 2. Generate/reuse synthetic corpora once, outside build timing.
        for size in sizes:
            corpus = ensure_corpus(runtime_root, size)
            summary["corpora"].append(corpus)
            print(
                f"[corpus] size={size} chunks={corpus['chunks']} "
                f"docs={corpus['documents']} "
                f"cache={corpus.get('cache')} "
                f"gen={corpus['generation_seconds']}s",
                flush=True,
            )
        query_specs_by_size = {
            size: _queries_for_size(size, queries_per_size[size])
            for size in sizes
        }
        _write_json(
            output_dir / "queries.json",
            {
                "spec": CORPUS_SPEC,
                "seed": SEED,
                "warmup_query": _WARMUP_QUERY,
                "queries_per_size": {
                    str(size): queries_per_size[size] for size in sizes
                },
                "sizes": {
                    str(size): {
                        "queries": query_specs_by_size[size],
                    }
                    for size in sizes
                },
            },
        )
        # 3. Serial benchmark: build both backends, capture plans, query both.
        build_rows: list[dict[str, Any]] = []
        query_summaries: list[dict[str, Any]] = []
        query_all_rows: list[dict[str, Any]] = []
        plans_by_size: dict[str, Any] = {}
        for size in sizes:
            for backend in ("legacy", "fts"):
                print(
                    f"[run] build size={size} backend={backend} ...",
                    flush=True,
                )
                worker = _run_worker(
                    mode="build",
                    size=size,
                    backend=backend,
                    args=args,
                    output_dir=output_dir,
                    queries_count=queries_per_size[size],
                )
                raw_path = (
                    output_dir / "raw" / f"{size}-{backend}-build.json"
                )
                fallback = {
                    "kind": "build",
                    "status": "failed",
                    "size": size,
                    "backend": backend,
                    "errors": [
                        "worker produced no raw build output; "
                        f"timed_out={worker['timed_out']} "
                        f"returncode={worker['returncode']}"
                    ],
                }
                raw = _read_worker_raw(raw_path, fallback=fallback)
                build = _combine_worker(
                    worker,
                    raw,
                    expected_kind="build",
                    size=size,
                    backend=backend,
                    raw_path=raw_path,
                )
                build_rows.append(build)
                if build.get("status") != "ok":
                    summary["failures"].append(
                        {
                            "stage": "build",
                            "size": size,
                            "backend": backend,
                            "status": build.get("status"),
                            "errors": build.get("errors"),
                            "timed_out": worker.get("timed_out"),
                            "log_path": worker.get("log_path"),
                        }
                    )
                print(
                    f"[run] build size={size} backend={backend} "
                    f"status={build.get('status')} "
                    f"index_write={((build.get('timings') or {}).get('index_write_seconds'))}s",
                    flush=True,
                )
            plans = capture_query_plans(
                size=size,
                runtime_root=runtime_root,
                collection=args.collection,
                queries=query_specs_by_size[size],
            )
            plans_by_size[str(size)] = plans
            _write_json(output_dir / "query-plans.json", plans_by_size)
            for backend in ("legacy", "fts"):
                print(
                    f"[run] query size={size} backend={backend} ...",
                    flush=True,
                )
                worker = _run_worker(
                    mode="query",
                    size=size,
                    backend=backend,
                    args=args,
                    output_dir=output_dir,
                    queries_count=queries_per_size[size],
                )
                raw_path = (
                    output_dir / "raw" / f"{size}-{backend}-query.json"
                )
                jsonl_path = (
                    output_dir
                    / "raw"
                    / f"{size}-{backend}-query.jsonl"
                )
                fallback = {
                    "kind": "query",
                    "status": "failed",
                    "size": size,
                    "backend": backend,
                    "errors": [
                        "worker produced no raw query output; "
                        f"timed_out={worker['timed_out']} "
                        f"returncode={worker['returncode']}"
                    ],
                }
                raw = _read_worker_raw(raw_path, fallback=fallback)
                query = _combine_worker(
                    worker,
                    raw,
                    expected_kind="query",
                    size=size,
                    backend=backend,
                    raw_path=raw_path,
                )
                if query.get("status") != "ok":
                    summary["failures"].append(
                        {
                            "stage": "query",
                            "size": size,
                            "backend": backend,
                            "status": query.get("status"),
                            "errors": query.get("errors"),
                            "timed_out": worker.get("timed_out"),
                            "log_path": worker.get("log_path"),
                        }
                    )
                if jsonl_path.exists():
                    for line in jsonl_path.read_text(
                        encoding="utf-8"
                    ).splitlines():
                        if line.strip():
                            row = json.loads(line)
                            row["source_jsonl"] = str(jsonl_path)
                            query_all_rows.append(row)
                query_summaries.append(query)
                print(
                    f"[run] query size={size} backend={backend} "
                    f"status={query.get('status')} "
                    f"p50={((query.get('summary') or {}).get('p50_ms'))}ms "
                    f"p95={((query.get('summary') or {}).get('p95_ms'))}ms "
                    f"qps={((query.get('summary') or {}).get('throughput_qps'))}",
                    flush=True,
                )
            # Incremental writes so an interrupted run keeps partial evidence.
            summary["builds"] = build_rows
            summary["queries"] = query_summaries
            summary["query_plans"] = list(plans_by_size.values())
            summary["comparisons"] = _comparisons(
                sizes=sizes,
                builds=build_rows,
                query_summaries=query_summaries,
            )
            _write_json(output_dir / "summary.json", summary)
        # 4. Aggregate raw rows and finalize.
        summary["builds"] = build_rows
        summary["queries"] = query_summaries
        summary["query_plans"] = list(plans_by_size.values())
        summary["comparisons"] = _comparisons(
            sizes=sizes,
            builds=build_rows,
            query_summaries=query_summaries,
        )
        _write_jsonl(output_dir / "build.jsonl", build_rows)
        _write_jsonl(output_dir / "query.jsonl", query_all_rows)
        summary["artifacts"] = {
            "summary": str(output_dir / "summary.json"),
            "environment": str(output_dir / "environment.json"),
            "quality_metrics": str(output_dir / "quality-metrics.json"),
            "query_plans": str(output_dir / "query-plans.json"),
            "build_jsonl": str(output_dir / "build.jsonl"),
            "query_jsonl": str(output_dir / "query.jsonl"),
            "queries": str(output_dir / "queries.json"),
            "raw_dir": str(output_dir / "raw"),
            "logs_dir": str(output_dir / "logs"),
        }
        failed_builds = [
            item for item in build_rows if item.get("status") != "ok"
        ]
        failed_queries = [
            item
            for item in query_summaries
            if item.get("status") != "ok"
        ]
        summary["status"] = (
            "ok"
            if not failed_builds
            and not failed_queries
            and not summary["failures"]
            else "partial"
        )
    except Exception as exc:  # noqa: BLE001 - keep partial raw evidence
        summary["status"] = "failed"
        summary["failures"].append(
            {
                "stage": "orchestrator",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        print(f"[run] orchestrator failed: {type(exc).__name__}: {exc}", flush=True)
    summary["finished_at"] = _utc_now_iso()
    summary["duration_seconds"] = round(perf_counter() - started, 4)
    _write_json(output_dir / "summary.json", summary)
    print(
        f"[run] done status={summary['status']} "
        f"duration={summary['duration_seconds']}s "
        f"failures={len(summary['failures'])} "
        f"summary={output_dir / 'summary.json'}",
        flush=True,
    )
    return 0 if summary["status"] == "ok" else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_EPILOG = """\
Modes:
  --run           Generate/reuse synthetic corpora, build legacy and FTS
                  runtimes for 1k/10k/100k chunks, capture EXPLAIN QUERY PLAN,
                  run warmup + measured queries in subprocess workers, evaluate
                  the nine real dev quality arms, and write summary/raw files.
  --build         Worker: build one (--size, --backend) runtime.
  --query         Worker: warmup + measured queries for one (--size, --backend).
  --quality-only  Re-evaluate the nine quality JSONLs only (no heavy work).

Reproduction from projects/evidence-lab:
  ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task04_benchmark.py --help
  ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task04_benchmark.py --quality-only
  ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task04_benchmark.py --run
  ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task04_benchmark.py --run --queries 10 10 5
  ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task04_benchmark.py --build --size 1000 --backend legacy
  ..\\..\\venv\\Scripts\\python.exe evals\\scripts\\task04_benchmark.py --query --size 1000 --backend fts --queries 10

The full run waits until all nine evals/results/task04/quality/*.jsonl files
exist and their sizes have been stable for --quality-stability-seconds
(default 30) before any CPU-heavy benchmark starts.  It refuses to write to
data/, .runtime/week5-v1, the quality directory, or the project root.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Task 04 benchmark: legacy full-scan vs FTS5/BM25 on a synthetic "
            "performance corpus, plus real dev quality aggregation."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EPILOG,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--run",
        action="store_true",
        help="Orchestrate corpora, builds, query plans, workers and quality.",
    )
    mode.add_argument(
        "--build",
        action="store_true",
        help="Worker mode: build one (--size, --backend) runtime.",
    )
    mode.add_argument(
        "--query",
        action="store_true",
        help="Worker mode: query one (--size, --backend) runtime.",
    )
    mode.add_argument(
        "--quality-only",
        action="store_true",
        help="Only re-evaluate the nine real quality JSONLs.",
    )
    parser.add_argument("--size", type=int, help="Chunk count (--build/--query).")
    parser.add_argument(
        "--backend",
        choices=("legacy", "fts"),
        help="Index backend (--build/--query).",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help="Chunk counts for --run (default: 1000 10000 100000).",
    )
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=DEFAULT_RUNTIME_ROOT,
        help=(
            "Ignored runtime root for benchmark data "
            f"(default: {DEFAULT_RUNTIME_ROOT})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Summary/raw output directory "
            f"(default: {DEFAULT_OUTPUT_DIR})."
        ),
    )
    parser.add_argument(
        "--quality-dir",
        type=Path,
        default=QUALITY_DIR,
        help=f"Quality JSONL directory (default: {QUALITY_DIR}).",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help=f"Benchmark collection name (default: {DEFAULT_COLLECTION}).",
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=DEFAULT_DIMENSION,
        help=(
            "Fake embedding dimension for Chroma HNSW "
            f"(default: {DEFAULT_DIMENSION})."
        ),
    )
    parser.add_argument(
        "--queries",
        type=int,
        nargs="+",
        default=DEFAULT_QUERIES,
        help=(
            "Measured distinct synthetic queries (minimum 5).  With --run: "
            "one value for all sizes or one per --sizes entry; default "
            "auto = 10 for 1k/10k and 5 for 100k.  Workers receive one value."
        ),
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Warmup queries before measurement (default: {DEFAULT_WARMUP}).",
    )
    parser.add_argument(
        "--chroma-batch-size",
        type=int,
        default=DEFAULT_CHROMA_BATCH_SIZE,
        help=(
            "Chunks per batched Chroma collection.upsert call in the build "
            f"worker (default: {DEFAULT_CHROMA_BATCH_SIZE})."
        ),
    )
    parser.add_argument(
        "--quality-stability-seconds",
        type=float,
        default=30.0,
        help=(
            "Seconds the quality JSONL sizes must stay unchanged before the "
            "heavy benchmark starts (default: 30; 0 disables the wait)."
        ),
    )
    parser.add_argument(
        "--quality-wait-timeout",
        type=float,
        default=900.0,
        help="Max seconds to wait for missing/unstable quality files.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=1800.0,
        help="Per-worker subprocess timeout (default: 1800).",
    )
    parser.add_argument(
        "--skip-quality",
        action="store_true",
        help=(
            "With --run: skip waiting for / evaluating the real quality arms "
            "(synthetic benchmark only)."
        ),
    )
    return parser


def _validate_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    if args.dimension < 2:
        parser.error("--dimension must be at least 2")
    if args.chroma_batch_size < 1:
        parser.error("--chroma-batch-size must be at least 1")
    if args.queries is not None and any(
        count < 5 for count in args.queries
    ):
        parser.error("--queries values must be at least 5 (measured distinct)")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.quality_stability_seconds < 0:
        parser.error("--quality-stability-seconds must be non-negative")
    if args.quality_wait_timeout < 0:
        parser.error("--quality-wait-timeout must be non-negative")
    if args.timeout_seconds < 1:
        parser.error("--timeout-seconds must be at least 1")
    if args.build or args.query:
        if args.size is None or args.backend is None:
            parser.error("--build/--query require --size and --backend")
        if args.size < 10:
            parser.error("--size must be at least 10 chunks")
        if args.queries is not None and len(args.queries) != 1:
            parser.error("worker modes accept exactly one --queries value")
        count = (
            args.queries[0]
            if args.queries is not None
            else (10 if args.size <= 10000 else 5)
        )
        if count > args.size:
            parser.error("--queries must not exceed --size")
    elif args.run:
        if args.size is not None or args.backend is not None:
            parser.error("--size/--backend are only valid with --build/--query")
        try:
            counts = _resolve_query_counts(args.sizes, args.queries)
        except ValueError as exc:
            parser.error(str(exc))
        for size in args.sizes:
            if size < 10:
                parser.error("--sizes values must be at least 10 chunks")
            _corpus_shape(size)
            if counts[size] > size:
                parser.error(
                    f"--queries ({counts[size]}) must not exceed size {size}"
                )
    else:
        if args.size is not None or args.backend is not None:
            parser.error("--size/--backend are only valid with --build/--query")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    if args.build:
        return worker_build(args)
    if args.query:
        return worker_query(args)
    if args.quality_only:
        return worker_quality_only(args)
    return run_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
