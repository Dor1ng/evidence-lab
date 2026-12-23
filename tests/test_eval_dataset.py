import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.answer import INSUFFICIENT_EVIDENCE_ANSWER
from app.chunker import chunk_document
from app.loader import load_document
from evals.corpus import CORPUS_PATHS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "evals" / "datasets" / "questions.jsonl"
SPLITS_PATH = PROJECT_ROOT / "evals" / "splits.json"
EXPECTED_CATEGORIES = Counter(
    {
        "single_fact": 11,
        "cross_chunk": 12,
        "constrained": 10,
        "conflict": 7,
        "unanswerable": 10,
    }
)


def load_questions() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def normalize_heading_part(value: str) -> str:
    return normalize_whitespace(value.replace("`", ""))


def load_corpus_snapshot() -> tuple[
    dict[str, str],
    dict[str, set[tuple[str, ...]]],
]:
    texts: dict[str, str] = {}
    headings: dict[str, set[tuple[str, ...]]] = {}

    for path in CORPUS_PATHS:
        loaded = load_document(path, source_root=PROJECT_ROOT)
        chunked = chunk_document(loaded.document, loaded.text)
        source = loaded.document.source
        texts[source] = normalize_whitespace(loaded.text)
        # Dataset headings are usually relative to the document H1, but a
        # question may point at the H1 itself. Inline-code formatting such as
        # API route backticks is dropped on both sides before comparison.
        headings[source] = set()
        for chunk in chunked.chunks:
            full_path = tuple(
                normalize_heading_part(part)
                for part in chunk.heading_path
            )
            headings[source].add(full_path)
            if full_path:
                headings[source].add(full_path[1:])

    return texts, headings


def assert_evidence_resolves(
    question_id: str,
    evidence: dict[str, Any],
    texts: dict[str, str],
    headings: dict[str, set[tuple[str, ...]]],
) -> None:
    source = str(evidence["source"])
    assert source in texts, f"{question_id}: unknown source {source}"

    heading = tuple(
        normalize_heading_part(part)
        for part in evidence["heading"]
    )
    assert heading in headings[source], (
        f"{question_id}: heading {heading} not found in {source}"
    )

    quote = normalize_whitespace(str(evidence["quote"]))
    assert quote in texts[source], (
        f"{question_id}: quote not found in {source}: {quote}"
    )


def test_eval_dataset_has_expected_shape() -> None:
    questions = load_questions()

    assert len(questions) == 50
    assert [question["id"] for question in questions] == [
        f"E{index:02d}" for index in range(1, 51)
    ]
    assert Counter(
        str(question["category"]) for question in questions
    ) == EXPECTED_CATEGORIES

    for question in questions:
        assert question["query"]
        assert question["expected_answer"]
        assert question["notes"]
        assert question["expected_behavior"] in {"answer", "refuse"}
        assert isinstance(question["expected_sources"], list)


def test_answerability_matches_expected_behavior() -> None:
    for question in load_questions():
        sources = question["expected_sources"]
        assert isinstance(sources, list)

        if question["answerable"]:
            assert question["expected_behavior"] == "answer"
            assert sources
        else:
            assert question["expected_behavior"] == "refuse"
            assert sources == []
            assert question["expected_answer"] == INSUFFICIENT_EVIDENCE_ANSWER


def test_expected_sources_quotes_and_headings_resolve_to_corpus() -> None:
    texts, headings = load_corpus_snapshot()

    for question in load_questions():
        sources = question["expected_sources"]
        assert isinstance(sources, list)

        for evidence in sources:
            assert isinstance(evidence, dict)
            assert evidence["heading"]
            assert_evidence_resolves(
                str(question["id"]),
                evidence,
                texts,
                headings,
            )


def test_conflict_questions_record_conflicting_evidence() -> None:
    texts, headings = load_corpus_snapshot()
    conflicts = [
        question
        for question in load_questions()
        if question["category"] == "conflict"
    ]

    assert len(conflicts) == EXPECTED_CATEGORIES["conflict"]

    for question in conflicts:
        evidence_items = question["conflict_sources"]
        assert isinstance(evidence_items, list)
        assert len(evidence_items) >= 2
        assert question["answerable"] is False
        assert question["expected_behavior"] == "refuse"
        assert question["expected_sources"] == []

        for evidence in evidence_items:
            assert isinstance(evidence, dict)
            assert evidence["heading"]
            assert_evidence_resolves(
                str(question["id"]),
                evidence,
                texts,
                headings,
            )


def test_locked_splits_are_disjoint_stratified_and_complete() -> None:
    questions = load_questions()
    payload = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    dev_ids = [str(question_id) for question_id in payload["dev"]]
    test_ids = [str(question_id) for question_id in payload["test"]]
    all_ids = {str(question["id"]) for question in questions}
    categories = {
        str(question["id"]): str(question["category"])
        for question in questions
    }

    assert len(dev_ids) == 35
    assert len(test_ids) == 15
    assert len(set(dev_ids)) == len(dev_ids)
    assert len(set(test_ids)) == len(test_ids)
    assert set(dev_ids).isdisjoint(test_ids)
    assert set(dev_ids) | set(test_ids) == all_ids
    assert Counter(categories[question_id] for question_id in test_ids) == {
        category: 3 for category in EXPECTED_CATEGORIES
    }
