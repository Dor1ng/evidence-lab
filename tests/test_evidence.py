import pytest

from app.evidence import (
    ClaimEvidenceChecker,
    ParsedClaim,
    is_valid_citation_id,
    validate_evidence_span,
)
from app.models import Chunk, RetrievalHit


def make_chunk(
    *,
    text: str = "证据必须映射到真实 Chunk。",
    chunk_id: str = "chunk-1",
    start_char: int = 0,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        ordinal=0,
        text=text,
        heading_path=["证据"],
        start_char=start_char,
        end_char=start_char + len(text),
        sha256="a" * 64,
        character_count=len(text),
    )


def make_hit(chunk: Chunk | None = None) -> RetrievalHit:
    # Build from a valid Chunk first; ``model_copy`` lets tests inject a
    # deliberately inconsistent Chunk without triggering model validation.
    hit = RetrievalHit(chunk=make_chunk(), score=1.0, rank=1)
    if chunk is not None:
        hit = hit.model_copy(update={"chunk": chunk})
    return hit


def check_single_citation(
    *,
    citation_id: str,
    chunk: Chunk | None = None,
    chunk_lookup=None,
):
    chunk = chunk or make_chunk()
    return ClaimEvidenceChecker(chunk_lookup=chunk_lookup).check(
        answer=f"证据必须映射到真实 Chunk。[{citation_id}]",
        parsed_claims=[
            ParsedClaim(
                text="证据必须映射到真实 Chunk。",
                citation_ids=(citation_id,),
            )
        ],
        selected_hits=[make_hit(chunk)],
        is_refusal=False,
    )


def test_checker_maps_valid_claim() -> None:
    result = ClaimEvidenceChecker().check(
        answer="证据必须映射到真实 Chunk。[C1]",
        parsed_claims=[
            ParsedClaim(
                text="证据必须映射到真实 Chunk。",
                citation_ids=("C1",),
            )
        ],
        selected_hits=[make_hit()],
        is_refusal=False,
    )

    assert result.is_valid
    assert result.citation_ids == ["C1"]
    assert result.claims[0].evidence[0].chunk_id == "chunk-1"


def test_checker_rejects_marker_claim_mismatch() -> None:
    result = ClaimEvidenceChecker().check(
        answer="正文引用 C1。[C1]",
        parsed_claims=[
            ParsedClaim(
                text="正文引用 C2。",
                citation_ids=("C2",),
            )
        ],
        selected_hits=[make_hit()],
        is_refusal=False,
    )

    assert not result.is_valid
    assert "invalid_citations:C2" in result.errors
    assert any(
        error.startswith("citation_marker_mismatch:")
        for error in result.errors
    )


def test_checker_rejects_refusal_with_claims() -> None:
    result = ClaimEvidenceChecker().check(
        answer="现有资料不足以回答该问题。",
        parsed_claims=[
            ParsedClaim(text="额外断言", citation_ids=("C1",))
        ],
        selected_hits=[make_hit()],
        is_refusal=True,
    )

    assert not result.is_valid
    assert result.errors == ["refusal_with_claims"]


@pytest.mark.parametrize(
    "citation_id",
    ["C0", "C01", "c1", "C", "C-1", "1", "C1a"],
)
def test_is_valid_citation_id_rejects_malformed_ids(
    citation_id: str,
) -> None:
    assert not is_valid_citation_id(citation_id)


@pytest.mark.parametrize("citation_id", ["C1", "C2", "C10", "C123"])
def test_is_valid_citation_id_accepts_canonical_ids(
    citation_id: str,
) -> None:
    assert is_valid_citation_id(citation_id)


def test_checker_rejects_malformed_citation_id() -> None:
    result = check_single_citation(citation_id="C0")

    assert not result.is_valid
    assert "invalid_citation_id:C0" in result.errors
    assert "unsupported_claim:claim_1" in result.errors


def test_checker_rejects_unknown_chunk_id() -> None:
    result = check_single_citation(
        citation_id="C1",
        chunk_lookup=lambda chunk_id: None,
    )

    assert not result.is_valid
    assert "unknown_chunk:chunk-1" in result.errors
    assert "unsupported_claim:claim_1" in result.errors


def test_checker_rejects_tampered_chunk() -> None:
    stored = make_chunk()
    tampered = make_chunk(text="另一段被替换的 Chunk 文本。")
    result = check_single_citation(
        citation_id="C1",
        chunk=tampered,
        chunk_lookup=lambda chunk_id: stored,
    )

    assert not result.is_valid
    assert "chunk_mismatch:chunk-1" in result.errors


def test_checker_rejects_chunk_text_range_mismatch() -> None:
    broken = make_chunk().model_copy(
        update={"text": "被截断", "character_count": 999}
    )
    result = check_single_citation(citation_id="C1", chunk=broken)

    assert not result.is_valid
    assert "invalid_char_range:chunk-1:text_length_mismatch" in result.errors


def test_checker_rejects_chunk_range_quote_mismatch() -> None:
    broken = make_chunk(text="abcdefghij").model_copy(
        update={"end_char": 5}
    )
    result = check_single_citation(citation_id="C1", chunk=broken)

    assert not result.is_valid
    assert "invalid_char_range:chunk-1:quote_mismatch" in result.errors


def test_checker_allows_duplicate_answer_markers() -> None:
    result = ClaimEvidenceChecker().check(
        answer="证据必须映射到真实 Chunk。[C1][C1]",
        parsed_claims=[
            ParsedClaim(
                text="证据必须映射到真实 Chunk。",
                citation_ids=("C1",),
            )
        ],
        selected_hits=[make_hit()],
        is_refusal=False,
    )

    assert result.is_valid
    assert result.citation_ids == ["C1"]


def test_checker_accepts_chunk_resolved_from_store() -> None:
    chunk = make_chunk()
    result = check_single_citation(
        citation_id="C1",
        chunk=chunk,
        chunk_lookup=lambda chunk_id: chunk,
    )

    assert result.is_valid
    assert result.claims[0].evidence[0].chunk_id == "chunk-1"


def test_validate_evidence_span_accepts_exact_slice() -> None:
    chunk = make_chunk(text="abcdefghij")

    assert (
        validate_evidence_span(
            chunk=chunk,
            quote="cde",
            start_char=2,
            end_char=5,
        )
        is None
    )


@pytest.mark.parametrize(
    "quote,start,end,error",
    [
        ("abcdefghij", 0, 11, "out_of_bounds"),
        ("xyz", 2, 5, "quote_mismatch"),
        ("", 5, 2, "inverted_range"),
    ],
    ids=["out-of-bounds", "quote-mismatch", "inverted-range"],
)
def test_validate_evidence_span_rejects_invalid_span(
    quote: str, start: int, end: int, error: str,
) -> None:
    assert validate_evidence_span(
        chunk=make_chunk(text="abcdefghij"),
        quote=quote,
        start_char=start,
        end_char=end,
    ) == error
