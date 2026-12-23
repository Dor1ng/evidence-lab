import pytest

from evals.run_eval import load_questions
from evals.scripts.evidence_audit import coverage, index, splits


def test_archive_alignment_rejects_duplicate_missing_and_overlap():
    with pytest.raises(ValueError, match="duplicate"):
        index([{"id": "q"}, {"id": "q"}])
    with pytest.raises(ValueError, match="missing"):
        index([], ["q"])
    with pytest.raises(ValueError, match="partition"):
        splits(["a", "b"], {"dev": ["a"], "test": ["a"]})


def test_section_match_does_not_prove_text_match():
    question = {
        "expected_sources": [{"source": "a", "heading": ["h"], "quote": "target"}]
    }
    hits = [{"source": "a", "heading_path": ["h"], "text": "other text"}]
    assert coverage(question, hits) == 1
    assert coverage(question, hits, True) == 0


def test_blind_questions_are_separate():
    old = load_questions()
    new = load_questions("blind")
    for key in ("id", "query"):
        assert len({q[key] for q in new}) == 10
        assert {q[key] for q in new}.isdisjoint(q[key] for q in old)
