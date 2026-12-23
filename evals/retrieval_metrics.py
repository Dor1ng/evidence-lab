"""Retrieval IR metrics for EvidenceLab evaluation (task 01).

Relevance labels follow the existing retrieval recall definition in
``evals/scripts/build_v1_report.py``: an expected evidence item is covered when a hit
matches both its ``source`` and its ``heading`` path.  ``source_matches`` and
``heading_matches`` below intentionally mirror the helpers in
``build_v1_report.py``; the test suite checks that the two implementations
agree on the same inputs.

Metric definitions (over the top-k hits, in returned list order):

- Recall@k: covered expected evidence entries / total expected evidence
  entries.
- MRR@k: a hit is relevant when it covers any expected evidence entry.  The
  reciprocal rank is ``1 / rank`` of the first relevant hit, otherwise 0.
- nDCG@k: binary relevance per hit.  A hit has gain 1 when it covers at least
  one expected evidence entry that no earlier hit in the top-k already
  covered; otherwise gain 0.  This "first coverage" rule keeps
  ``DCG <= IDCG`` (and therefore ``0 <= nDCG <= 1``) when several hits match
  the same expected entry, while the ideal ``IDCG`` still uses
  ``min(expected_evidence_count, k)`` relevant positions.  The first relevant
  rank used by MRR is identical to the first gain-1 position under this rule.

``DCG`` is ``sum(rel_i / log2(i + 1))`` over the top-k hits.

Questions without ``expected_sources`` are excluded from all three metrics and
reported in ``skipped_question_ids``.  Questions and results are joined by ID;
missing, extra, or duplicate IDs raise ``ValueError`` so a partially aligned
dataset can never silently produce a metric.

Result records are expected to follow the ``evals/run_eval.py`` shape.  Hits
are read from ``result[hits_field]`` (``candidate_hits`` by default, or
``selected_hits`` / any other list field) and each hit provides ``source`` and
``heading_path``.  Ties keep the returned list order; the numeric ``score`` and
``rank`` fields are never used to re-sort hits.
"""

from __future__ import annotations

import json
import math
import sys
import tracemalloc
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

RELEVANCE_LABEL_DEFINITION = (
    "A hit matches an expected_sources entry using the same source+heading "
    "rules as build_v1_report.retrieval_evidence_is_covered: source equals or "
    "shares a basename, and the expected heading parts appear in order inside "
    "heading_path after whitespace/case/backtick normalization. MRR marks the "
    "first hit that matches any expected entry as relevant. nDCG uses binary "
    "first-coverage relevance: a hit has gain 1 when it matches at least one "
    "expected entry not already matched by an earlier hit in the top-k; this "
    "keeps nDCG in [0, 1] with ideal DCG = min(expected_evidence_count, k) "
    "relevant positions. Hits are ranked in returned list order; ties keep "
    "that order."
)


# ---------------------------------------------------------------------------
# Relevance labels (mirrors build_v1_report.py)
# ---------------------------------------------------------------------------


def normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def normalize_heading(value: str) -> str:
    return normalize_whitespace(value).strip("`").casefold()


def source_matches(expected: str, actual: str) -> bool:
    normalized_expected = expected.replace("\\", "/")
    normalized_actual = actual.replace("\\", "/")
    return (
        normalized_expected == normalized_actual
        or Path(normalized_expected).name == Path(normalized_actual).name
    )


def heading_matches(expected: Iterable[str], actual: Iterable[str]) -> bool:
    expected_parts = [normalize_heading(str(part)) for part in expected]
    actual_parts = [normalize_heading(str(part)) for part in actual]
    return _heading_parts_match(expected_parts, actual_parts)


def _heading_parts_match(
    expected_parts: list[str],
    actual_parts: list[str],
) -> bool:
    if not expected_parts:
        return True

    expected_index = 0
    for actual_part in actual_parts:
        if actual_part == expected_parts[expected_index]:
            expected_index += 1
            if expected_index == len(expected_parts):
                return True
    return False


def _as_list(value: Any, label: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(
            f"{label} must be a list, got {type(value).__name__}"
        )
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(
            f"{label} must be a list, got {type(value).__name__}"
        ) from exc


def _normalize_heading_parts(value: Any, label: str) -> tuple[str, ...]:
    return tuple(str(part) for part in _as_list(value, label))


def _normalize_evidence(
    evidence: Any,
    label: str = "evidence",
) -> dict[str, Any]:
    if not isinstance(evidence, Mapping):
        raise ValueError(f"{label} must be a mapping")
    if "source" not in evidence or evidence["source"] is None:
        raise ValueError(f"{label} is missing 'source'")
    return {
        "source": str(evidence["source"]),
        "heading": _normalize_heading_parts(
            evidence.get("heading", []),
            f"{label}.heading",
        ),
    }


def _normalize_hit(hit: Any, label: str = "hit") -> dict[str, Any]:
    if not isinstance(hit, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return {
        "source": str(hit.get("source", "")),
        "heading_path": _normalize_heading_parts(
            hit.get("heading_path", []),
            f"{label}.heading_path",
        ),
    }


def _normalize_expected_sources(value: Any) -> tuple[dict[str, Any], ...]:
    raw = _as_list(value, "expected_sources")
    return tuple(
        _normalize_evidence(item, f"expected_sources[{index}]")
        for index, item in enumerate(raw)
    )


def _normalize_hits(value: Any, label: str = "hits") -> tuple[dict[str, Any], ...]:
    raw = _as_list(value, label)
    return tuple(
        _normalize_hit(hit, f"{label}[{index}]")
        for index, hit in enumerate(raw)
    )


def _normalize_heading_parts_for_match(
    parts: Iterable[str],
) -> list[str]:
    return [normalize_heading(part) for part in parts]


def _evidence_matches_hit(
    evidence: Mapping[str, Any],
    hit: Mapping[str, Any],
) -> bool:
    if not source_matches(str(evidence["source"]), str(hit["source"])):
        return False
    return _heading_parts_match(
        _normalize_heading_parts_for_match(evidence["heading"]),
        _normalize_heading_parts_for_match(hit["heading_path"]),
    )


def _hit_covers_any(
    hit: Mapping[str, Any],
    normalized_expected: tuple[dict[str, Any], ...],
) -> bool:
    return any(
        _evidence_matches_hit(evidence, hit)
        for evidence in normalized_expected
    )


def evidence_matches_hit(evidence: Any, hit: Any) -> bool:
    """Return whether one hit covers one expected evidence entry."""
    return _evidence_matches_hit(
        _normalize_evidence(evidence),
        _normalize_hit(hit),
    )


def evidence_is_covered(evidence: Any, hits: Iterable[Any]) -> bool:
    """Return whether any hit covers one expected evidence entry."""
    normalized_evidence = _normalize_evidence(evidence)
    normalized_hits = _normalize_hits(hits)
    return any(
        _evidence_matches_hit(normalized_evidence, hit)
        for hit in normalized_hits
    )


def hit_is_relevant(hit: Any, expected_sources: Any) -> bool:
    """Return whether a hit covers at least one expected evidence entry."""
    normalized_hit = _normalize_hit(hit)
    normalized_expected = _normalize_expected_sources(expected_sources)
    return _hit_covers_any(normalized_hit, normalized_expected)


def covered_expected_indices(
    expected_sources: Any,
    hits: Iterable[Any],
) -> tuple[int, ...]:
    """Return the indices of expected evidence entries covered by ``hits``."""
    normalized_expected = _normalize_expected_sources(expected_sources)
    normalized_hits = _normalize_hits(hits)
    return tuple(
        index
        for index, evidence in enumerate(normalized_expected)
        if any(
            _evidence_matches_hit(evidence, hit)
            for hit in normalized_hits
        )
    )


def _validate_k(k: Any) -> int:
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return k


def _first_cover_labels(
    normalized_expected: tuple[dict[str, Any], ...],
    top_hits: tuple[dict[str, Any], ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return (binary first-coverage labels, covered expected indices)."""
    covered: set[int] = set()
    labels: list[int] = []
    for hit in top_hits:
        newly_covered = [
            index
            for index, evidence in enumerate(normalized_expected)
            if index not in covered
            and _evidence_matches_hit(evidence, hit)
        ]
        if newly_covered:
            labels.append(1)
            covered.update(newly_covered)
        else:
            labels.append(0)
    return tuple(labels), tuple(sorted(covered))


def relevance_labels(
    expected_sources: Any,
    hits: Iterable[Any],
    *,
    k: int = 5,
) -> tuple[int, ...]:
    """Return nDCG binary first-coverage labels for the top-k hits.

    The first gain-1 position is also the first hit covering any expected
    evidence entry, which is the rank MRR uses.
    """
    k = _validate_k(k)
    normalized_expected = _normalize_expected_sources(expected_sources)
    normalized_hits = _normalize_hits(hits)[:k]
    labels, _ = _first_cover_labels(normalized_expected, normalized_hits)
    return labels


# ---------------------------------------------------------------------------
# Per-question and aggregate metrics
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Recursively convert tuples to lists so ``to_dict`` is JSON-native."""
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


@dataclass(frozen=True)
class QuestionRetrievalScore:
    """Retrieval IR metrics for one question with expected evidence."""

    id: str
    expected_count: int
    covered_count: int
    covered_expected_indices: tuple[int, ...]
    recall: float
    relevance: tuple[int, ...]
    first_relevant_rank: int | None
    reciprocal_rank: float
    dcg: float
    idcg: float
    ndcg: float

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class RetrievalMetrics:
    """Aggregate retrieval IR metrics for a question/result pair of lists."""

    k: int
    hits_field: str
    question_count: int
    evaluated_question_count: int
    skipped_question_ids: tuple[str, ...]
    expected_evidence_count: int
    covered_evidence_count: int
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    per_question: tuple[QuestionRetrievalScore, ...]
    relevance_label_definition: str = RELEVANCE_LABEL_DEFINITION

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def _score_normalized(
    question_id: str,
    normalized_expected: tuple[dict[str, Any], ...],
    normalized_hits: tuple[dict[str, Any], ...],
    k: int,
) -> QuestionRetrievalScore:
    top_hits = normalized_hits[:k]
    expected_count = len(normalized_expected)
    relevance, covered_indices = _first_cover_labels(
        normalized_expected,
        top_hits,
    )
    covered_count = len(covered_indices)
    recall = covered_count / expected_count if expected_count else 0.0

    first_relevant_rank: int | None = None
    for position, label in enumerate(relevance, start=1):
        if label:
            first_relevant_rank = position
            break
    reciprocal_rank = (
        1.0 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    dcg = sum(
        label / math.log2(position + 1)
        for position, label in enumerate(relevance, start=1)
    )
    ideal_positions = min(expected_count, k)
    idcg = sum(
        1.0 / math.log2(position + 1)
        for position in range(1, ideal_positions + 1)
    )
    ndcg = dcg / idcg if idcg > 0.0 else 0.0

    return QuestionRetrievalScore(
        id=question_id,
        expected_count=expected_count,
        covered_count=covered_count,
        covered_expected_indices=covered_indices,
        recall=recall,
        relevance=relevance,
        first_relevant_rank=first_relevant_rank,
        reciprocal_rank=reciprocal_rank,
        dcg=dcg,
        idcg=idcg,
        ndcg=ndcg,
    )


def score_question(
    question_id: str,
    expected_sources: Any,
    hits: Iterable[Any],
    *,
    k: int = 5,
) -> QuestionRetrievalScore:
    """Score one question's ranked hits against its expected evidence.

    A question with no expected evidence scores zero and reports
    ``expected_count == 0``; ``evaluate_retrieval`` skips such questions
    instead of averaging them in.
    """
    k = _validate_k(k)
    normalized_expected = _normalize_expected_sources(expected_sources)
    normalized_hits = _normalize_hits(hits)
    return _score_normalized(
        str(question_id),
        normalized_expected,
        normalized_hits,
        k,
    )


def _index_by_id(
    items: Iterable[Mapping[str, Any]],
    label: str,
) -> dict[str, Mapping[str, Any]]:
    if items is None or isinstance(items, (str, bytes, Mapping)):
        raise ValueError(f"{label}s must be a sequence of mappings")
    try:
        iterator = iter(items)
    except TypeError as exc:
        raise ValueError(
            f"{label}s must be a sequence of mappings"
        ) from exc

    index: dict[str, Mapping[str, Any]] = {}
    for position, item in enumerate(iterator):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"{label} at index {position} must be a mapping"
            )
        if "id" not in item or item["id"] is None:
            raise ValueError(
                f"{label} at index {position} is missing 'id'"
            )
        item_id = str(item["id"])
        if not item_id.strip():
            raise ValueError(
                f"{label} at index {position} has an empty 'id'"
            )
        if item_id in index:
            raise ValueError(f"duplicate {label} id: {item_id!r}")
        index[item_id] = item
    return index


def evaluate_retrieval(
    questions: Iterable[Mapping[str, Any]],
    results: Iterable[Mapping[str, Any]],
    *,
    k: int = 5,
    hits_field: str = "candidate_hits",
) -> RetrievalMetrics:
    """Evaluate retrieval metrics for ``run_eval``-shaped questions/results.

    Parameters
    ----------
    questions:
        Question records with ``id`` and ``expected_sources`` (an entry has
        ``source`` and ``heading``).  Questions whose ``expected_sources`` is
        empty are skipped from every metric.
    results:
        Result records with ``id`` and a ``hits_field`` list of hits.  Hits
        provide ``source`` and ``heading_path`` as serialized by
        ``evals/run_eval.py``.  Results are joined to questions by ID, so list
        order does not matter; IDs must match exactly (no missing, extra, or
        duplicate IDs).
    k:
        Number of top hits to consider; must be a positive integer.
    hits_field:
        Result field holding the ranked hit list, for example
        ``"candidate_hits"`` (default) or ``"selected_hits"``.
    """
    k = _validate_k(k)
    if not isinstance(hits_field, str) or not hits_field:
        raise ValueError("hits_field must be a non-empty string")

    question_index = _index_by_id(questions, "question")
    result_index = _index_by_id(results, "result")

    missing = [
        question_id
        for question_id in question_index
        if question_id not in result_index
    ]
    if missing:
        raise ValueError(
            "missing results for question ids: " + ", ".join(missing)
        )
    extra = [
        result_id
        for result_id in result_index
        if result_id not in question_index
    ]
    if extra:
        raise ValueError(
            "results contain ids not present in questions: " + ", ".join(extra)
        )

    per_question: list[QuestionRetrievalScore] = []
    skipped_question_ids: list[str] = []
    for question_id, question in question_index.items():
        expected = _normalize_expected_sources(
            question.get("expected_sources")
        )
        if not expected:
            skipped_question_ids.append(question_id)
            continue

        result = result_index[question_id]
        if hits_field not in result:
            raise ValueError(
                f"result {question_id!r} is missing hits field "
                f"{hits_field!r}"
            )
        raw_hits = _as_list(
            result[hits_field],
            f"result {question_id!r} field {hits_field!r}",
        )
        normalized_hits = tuple(
            _normalize_hit(
                hit,
                f"result {question_id!r} {hits_field}[{index}]",
            )
            for index, hit in enumerate(raw_hits)
        )
        per_question.append(
            _score_normalized(
                question_id,
                expected,
                normalized_hits,
                k,
            )
        )

    evaluated = len(per_question)
    expected_total = sum(item.expected_count for item in per_question)
    covered_total = sum(item.covered_count for item in per_question)
    recall_at_k = (
        covered_total / expected_total if expected_total else 0.0
    )
    mrr_at_k = (
        sum(item.reciprocal_rank for item in per_question) / evaluated
        if evaluated
        else 0.0
    )
    ndcg_at_k = (
        sum(item.ndcg for item in per_question) / evaluated
        if evaluated
        else 0.0
    )

    return RetrievalMetrics(
        k=k,
        hits_field=hits_field,
        question_count=len(question_index),
        evaluated_question_count=evaluated,
        skipped_question_ids=tuple(skipped_question_ids),
        expected_evidence_count=expected_total,
        covered_evidence_count=covered_total,
        recall_at_k=recall_at_k,
        mrr_at_k=mrr_at_k,
        ndcg_at_k=ndcg_at_k,
        per_question=tuple(per_question),
    )


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a UTF-8 JSONL file, skipping blank lines."""
    rows: list[dict[str, Any]] = []
    file_path = Path(path)
    for line_number, line in enumerate(
        file_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{file_path}:{line_number}: invalid JSON: {exc.msg}"
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError(
                f"{file_path}:{line_number}: expected a JSON object"
            )
        rows.append(payload)
    return rows


# ---------------------------------------------------------------------------
# Peak memory measurement (psapi on Windows, tracemalloc fallback)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeakMemory:
    """A peak memory measurement in bytes and how it was obtained."""

    peak_bytes: int
    method: str
    scope: str

    @property
    def peak_megabytes(self) -> float:
        return self.peak_bytes / (1024.0 * 1024.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_bytes": self.peak_bytes,
            "peak_megabytes": self.peak_megabytes,
            "method": self.method,
            "scope": self.scope,
        }


def read_peak_working_set_bytes() -> int | None:
    """Return this process's ``PeakWorkingSetSize`` in bytes.

    Uses ``ctypes`` + ``psapi.GetProcessMemoryInfo`` on Windows.  Returns
    ``None`` on non-Windows platforms or when the psapi call fails, so callers
    can fall back to ``tracemalloc``.  No third-party dependency is used.
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        process = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(
            process,
            ctypes.byref(counters),
            counters.cb,
        ):
            return None
        peak_bytes = int(counters.PeakWorkingSetSize)
        return peak_bytes if peak_bytes > 0 else None
    except Exception:  # noqa: BLE001 - any psapi/ctypes failure means fallback
        return None


def measure_peak_memory(
    func: Callable[[], T],
) -> tuple[T, PeakMemory]:
    """Run ``func`` and measure peak memory for it.

    On Windows the process ``PeakWorkingSetSize`` (lifetime peak) is used when
    psapi is available; otherwise ``tracemalloc`` measures the Python
    allocation peak during the call.  Returns ``(func_result, PeakMemory)``.
    """
    psapi_peak = read_peak_working_set_bytes()
    if psapi_peak is not None:
        result = func()
        after = read_peak_working_set_bytes()
        peak_bytes = after if after is not None else psapi_peak
        return result, PeakMemory(
            peak_bytes=int(peak_bytes),
            method="psapi",
            scope="process_lifetime",
        )

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        result = func()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return result, PeakMemory(
        peak_bytes=int(peak_bytes),
        method="tracemalloc",
        scope="call",
    )
