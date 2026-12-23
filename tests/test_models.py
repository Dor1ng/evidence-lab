import pytest
from pydantic import ValidationError

from app.models import (
    AnswerResponse,
    Chunk,
    Citation,
    Claim,
    Document,
    EvidenceLink,
    RetrievalHit,
    RetrievalTrace,
    TokenUsage,
)


def make_chunk() -> Chunk:
    text = "EvidenceLab keeps citations traceable."
    return Chunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        ordinal=0,
        text=text,
        heading_path=["Overview"],
        start_char=0,
        end_char=len(text),
        sha256="a" * 64,
        character_count=len(text),
    )


def test_core_models_round_trip() -> None:
    chunk = make_chunk()
    document = Document(
        document_id="doc-1",
        source="README.md",
        sha256="b" * 64,
        mime_type="text/markdown",
        title="EvidenceLab",
        char_count=len(chunk.text),
        chunk_count=1,
    )
    hit = RetrievalHit(chunk=chunk, score=0.91, rank=1)
    trace = RetrievalTrace(
        trace_id="trace-1",
        query="What keeps citations traceable?",
        candidate_hits=[hit],
        selected_hits=[hit],
    )
    citation = Citation(
        citation_id="C1",
        chunk_id=chunk.chunk_id,
        source=document.source,
        heading_path=chunk.heading_path,
        quote=chunk.text,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
    )
    claim = Claim(
        claim_id="claim_1",
        text="EvidenceLab keeps citations traceable.",
        support_status="supported",
        evidence=[
            EvidenceLink(
                citation_id="C1",
                chunk_id=chunk.chunk_id,
                quote=chunk.text,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
            )
        ],
    )
    response = AnswerResponse(
        answer_id="answer-1",
        query=trace.query,
        answer="EvidenceLab keeps citations traceable. [C1]",
        citations=[citation],
        claims=[claim],
        trace_id=trace.trace_id,
        model="deepseek-chat",
        latency_ms=123.4,
        token_usage=TokenUsage(
            prompt_tokens=50,
            completion_tokens=10,
            total_tokens=60,
            estimated_cost=0.0001,
        ),
    )

    parsed = AnswerResponse.model_validate_json(response.model_dump_json())

    assert parsed == response


def test_supported_claim_requires_evidence() -> None:
    with pytest.raises(ValidationError, match="must include evidence"):
        Claim(
            claim_id="claim_1",
            text="No evidence.",
            support_status="supported",
        )


def test_unsupported_claim_rejects_evidence() -> None:
    with pytest.raises(ValidationError, match="must not include evidence"):
        Claim(
            claim_id="claim_1",
            text="Contradictory status.",
            support_status="unsupported",
            evidence=[
                EvidenceLink(
                    citation_id="C1",
                    chunk_id="chunk-1",
                    quote="Evidence",
                    start_char=0,
                    end_char=8,
                )
            ],
        )


def test_evidence_link_rejects_invalid_offset() -> None:
    with pytest.raises(
        ValidationError,
        match="end_char must be greater than start_char",
    ):
        EvidenceLink(
            citation_id="C1",
            chunk_id="chunk-1",
            quote="Evidence",
            start_char=8,
            end_char=8,
        )
