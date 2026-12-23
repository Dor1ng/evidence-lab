"""Fast tests for the task 04 benchmark harness.

The end-to-end test runs the real CLI at a tiny synthetic size (100 chunks,
5 measured queries) in a pytest temp directory.  It asserts the summary /
raw shape, the legacy-vs-FTS call counters, the EXPLAIN QUERY PLAN facts and
that no real data (data/, quality JSONLs, .runtime/week5-v1) is modified.
No embedding model and no API call are used.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "evals" / "scripts" / "task04_benchmark.py"
DATA_DIR = PROJECT_ROOT / "data"
QUALITY_DIR = PROJECT_ROOT / "evals" / "results" / "task04" / "quality"
REAL_RUNTIME = PROJECT_ROOT / ".runtime" / "week5-v1"


def _tree_hash(path: Path) -> str:
    """Hash names, sizes and contents of every file under ``path``."""
    digest = hashlib.sha256()
    if not path.exists():
        return "missing"
    for file_path in sorted(
        item for item in path.rglob("*") if item.is_file()
    ):
        digest.update(file_path.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _load_script_module():
    from evals.scripts import task04_benchmark

    return task04_benchmark


def test_synthetic_corpus_and_query_specs_are_deterministic() -> None:
    module = _load_script_module()
    assert module._corpus_shape(200) == (20, 10)
    assert module._corpus_shape(1000) == (100, 10)
    assert module._corpus_shape(10000) == (200, 50)
    assert module._corpus_shape(100000) == (1000, 100)

    queries = module._queries_for_size(1000, 10)
    assert len(queries) == 10
    assert len({q["query_id"] for q in queries}) == 10
    assert len({q["text"] for q in queries}) == 10
    assert len({q["target_chunk_id"] for q in queries}) == 10
    for query in queries:
        assert query["target_unique_token"] in query["text"]
        assert query["target_chunk_id"].endswith(
            f"{query['target_global_index']:07d}"
        )

    # Same spec, same output (deterministic; no RNG state).
    assert module._queries_for_size(1000, 10) == queries
    assert module._resolve_query_counts(
        [1000, 10000, 100000], None
    ) == {1000: 10, 10000: 10, 100000: 5}
    assert module._resolve_query_counts([1000, 10000], [7]) == {
        1000: 7,
        10000: 7,
    }
    assert module._resolve_query_counts([1000, 10000], [5, 6]) == {
        1000: 5,
        10000: 6,
    }
    with pytest.raises(ValueError):
        module._resolve_query_counts([1000, 10000], [5, 6, 7])

    first = module._fake_embedding("bench-chunk-0000000", "text", 16)
    second = module._fake_embedding("bench-chunk-0000000", "text", 16)
    assert first == second
    assert len(first) == 16
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9
    assert module._fake_embedding("bench-chunk-0000001", "text", 16) != first
    fixed = module._fixed_query_embedding(16)
    assert fixed == module._fixed_query_embedding(16)
    assert abs(sum(value * value for value in fixed) - 1.0) < 1e-9


@pytest.mark.slow
def test_run_small_synthetic_isolated(tmp_path: Path) -> None:
    before = {
        "data": _tree_hash(DATA_DIR),
        "quality": _tree_hash(QUALITY_DIR),
        "week5": _tree_hash(REAL_RUNTIME),
    }
    runtime_root = tmp_path / "runtime"
    output_dir = tmp_path / "out"
    command = [
        sys.executable,
        str(SCRIPT),
        "--run",
        "--sizes",
        "100",
        "--queries",
        "5",
        "--skip-quality",
        "--quality-stability-seconds",
        "0",
        "--timeout-seconds",
        "300",
        "--runtime-root",
        str(runtime_root),
        "--output-dir",
        str(output_dir),
    ]
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert completed.returncode == 0, (
        completed.stdout + "\n" + completed.stderr
    )
    summary = json.loads(
        (output_dir / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "ok"
    assert summary["failures"] == []
    assert summary["schema"] == "task04-benchmark-v1"
    assert summary["config"]["synthetic_performance_corpus"]["sizes"] == [100]
    assert summary["quality"] == {"skipped": True}
    assert (output_dir / "environment.json").exists()
    assert (output_dir / "queries.json").exists()
    assert (output_dir / "query-plans.json").exists()
    assert (output_dir / "build.jsonl").exists()
    assert (output_dir / "query.jsonl").exists()

    corpora = summary["corpora"]
    assert len(corpora) == 1
    assert corpora[0]["chunks"] == 100
    assert corpora[0]["documents"] == 10

    builds = {item["backend"]: item for item in summary["builds"]}
    assert set(builds) == {"legacy", "fts"}
    for backend, build in builds.items():
        assert build["status"] == "ok", build.get("errors")
        assert build["size"] == 100
        verification = build["verification"]
        assert verification["ok"] is True
        assert verification["chunks_actual"] == 100
        assert verification["vectors_actual"] == 100
        assert verification["chroma_payload"]["ok"] is True
        assert verification["chroma_payload"]["checked"] == 3
        assert verification["has_collection_mapping"] is (
            backend == "fts"
        )
        assert verification["mapping_chunk_count"] == (
            100 if backend == "fts" else 0
        )
        assert verification["fts_rows"] == (100 if backend == "fts" else 0)
        assert verification["fts_consistent"] is (backend == "fts")
        assert build["storage"]["sqlite_total_bytes"] > 0
        assert build["storage"]["chroma_bytes"] > 0
        assert build["timings"]["generation_included_in_index_write"] is False
        assert build["peak"]["method"] in {"psapi", "tracemalloc"}
        assert build["chroma_write"]["method"] == "batched_collection_upsert"
    assert (
        builds["fts"]["storage"]["sqlite_total_bytes"]
        > builds["legacy"]["storage"]["sqlite_total_bytes"]
    )

    queries = {item["backend"]: item for item in summary["queries"]}
    assert set(queries) == {"legacy", "fts"}
    expected_backends = {
        "legacy": "legacy_coverage",
        "fts": "fts5_bm25+coverage",
    }
    for backend, query in queries.items():
        assert query["status"] == "ok", query.get("errors")
        assert query["size"] == 100
        summary_q = query["summary"]
        assert summary_q["count"] == 5
        assert query["queries"]["distinct_queries"] == 5
        assert summary_q["verification_ok"] is True
        assert summary_q["verification_failure_count"] == 0
        assert summary_q["error_count"] == 0
        # Target-in-top-5 is a smoke check, not a quality metric: at 100
        # chunks the hash-vector + linear rerank order puts some known
        # targets below rank 5.  Require at least one hit and (below) the
        # exact same target ranks for legacy and FTS.
        assert 1 <= summary_q["target_top5_count"] <= 5
        assert summary_q["p50_ms"] > 0
        assert summary_q["throughput_qps"] > 0
        assert query["persist"] is False
        assert query["traces"] == {"before": 0, "after": 0, "written": 0}
        counters = summary_q["counters_total"]
        assert counters["metadata.list_chunks_with_documents"] == (
            0 if backend == "fts" else 10
        )
        assert counters["vector.list_chunk_ids"] == (
            0 if backend == "fts" else 5
        )
        assert counters["metadata.fts_search"] == (
            5 if backend == "fts" else 0
        )
        assert counters["metadata.get_chunks_with_documents_by_ids"] == (
            10 if backend == "fts" else 0
        )
        assert counters["metadata.count_active_chunks"] == (
            5 if backend == "fts" else 0
        )
        assert counters["vector.search"] == 5
        assert query["verification"]["expected"]["lexical_backend"] == (
            expected_backends[backend]
        )
        assert query["settings"]["fts_ranking_mode"] == "coverage"
        assert query["settings"]["fts_shortlist_size"] == 200
        assert query["settings"]["rerank_mode"] == "linear"
        assert query["settings"]["candidate_pool_size"] == 20
        assert query["settings"]["top_k"] == 5
        assert query["settings"]["context_k"] == 5

    # Raw per-query JSONL: 2 backends * (5 measured + 1 warmup).
    raw_rows = [
        json.loads(line)
        for line in (output_dir / "query.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(raw_rows) == 12
    assert sum(1 for row in raw_rows if row["phase"] == "warmup") == 2
    assert sum(1 for row in raw_rows if row["phase"] == "measured") == 10
    target_ranks = {
        backend: [
            row["target_rank"]
            for row in raw_rows
            if row["phase"] == "measured" and row["backend"] == backend
        ]
        for backend in ("legacy", "fts")
    }
    # Both lexical paths should rank the known synthetic targets the same
    # way on this tiny corpus (same vector pool + equivalent lexical order).
    assert target_ranks["legacy"] == target_ranks["fts"]
    for backend in ("legacy", "fts"):
        raw_file = output_dir / "raw" / f"100-{backend}-query.jsonl"
        assert raw_file.exists()
        assert len(
            [
                line
                for line in raw_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        ) == 6

    plans = summary["query_plans"][0]
    assert plans["available"] == {"fts": True, "legacy": True}
    assert plans["derived"]["fts_match_uses_virtual_table_index"] is True
    assert plans["derived"]["fts_match_scans_chunks_table"] is False
    assert plans["derived"]["batch_fetch_uses_index_search"] is True
    assert plans["derived"]["batch_fetch_scans_chunks_table"] is False
    assert plans["derived"]["legacy_full_scan_scans_chunks_table"] is True
    assert plans["derived"]["legacy_full_scan_uses_temp_btree"] is True
    fts_details = " ".join(
        row["detail"] for row in plans["fts_match"]["plan"]
    )
    assert "VIRTUAL TABLE INDEX" in fts_details
    batch_details = " ".join(
        row["detail"] for row in plans["batch_fetch_by_ids"]["plan"]
    )
    assert "SEARCH" in batch_details

    # Everything was written under the pytest temp directory, and none of the
    # real project data/runtime/quality files changed.
    assert Path(summary["runtime_root"]) == runtime_root.resolve()
    assert Path(summary["output_dir"]) == output_dir.resolve()
    assert runtime_root.resolve().is_relative_to(tmp_path.resolve())
    assert output_dir.resolve().is_relative_to(tmp_path.resolve())
    after = {
        "data": _tree_hash(DATA_DIR),
        "quality": _tree_hash(QUALITY_DIR),
        "week5": _tree_hash(REAL_RUNTIME),
    }
    assert after == before
