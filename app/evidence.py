"""Deterministic validation for claim-level evidence mappings."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Sequence

from app.models import Chunk, Claim, EvidenceLink, RetrievalHit


_CITATION_MARKER = re.compile(r"\[(C\d+)\]")
_CITATION_ID = re.compile(r"^C[1-9]\d*$")

ChunkLookup = Callable[[str], Chunk | None]


@dataclass(frozen=True, slots=True)
class ParsedClaim:
    """One model-proposed claim and its cited context identifiers."""

    text: str
    citation_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvidenceCheckResult:
    """Validated claims plus deterministic validation errors."""

    claims: list[Claim]
    citation_ids: list[str]
    errors: list[str]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def is_valid_citation_id(citation_id: str) -> bool:
    """Return whether an ID matches the C1, C2, ... context format."""
    return bool(_CITATION_ID.fullmatch(citation_id))


def validate_evidence_span(
    *,
    chunk: Chunk,
    quote: str,
    start_char: int,
    end_char: int,
) -> str | None:
    """Return an error code when a quote is not an exact slice of a chunk.

    The span is half-open and expressed in document coordinates, so it must
    stay inside ``[chunk.start_char, chunk.end_char)`` and reproduce the stored
    text exactly. A returned code means the citation cannot be trusted.
    """
    if end_char <= start_char:
        return "inverted_range"
    if start_char < chunk.start_char or end_char > chunk.end_char:
        return "out_of_bounds"
    offset_start = start_char - chunk.start_char
    offset_end = end_char - chunk.start_char
    if quote != chunk.text[offset_start:offset_end]:
        return "quote_mismatch"
    return None


class ClaimEvidenceChecker:
    """Map citation IDs to real chunks and validate the answer structure."""

    def __init__(self, *, chunk_lookup: ChunkLookup | None = None) -> None:
        # When supplied, every cited Chunk ID is re-resolved from the
        # authoritative store instead of trusting the retrieval hit.
        self._chunk_lookup = chunk_lookup

    def check(
        self,
        *,
        answer: str,
        parsed_claims: Sequence[ParsedClaim],
        selected_hits: Sequence[RetrievalHit],
        is_refusal: bool,
    ) -> EvidenceCheckResult:
        selected_by_id = {
            f"C{index}": hit
            for index, hit in enumerate(selected_hits, start=1)
        }
        errors: list[str] = []
        claims: list[Claim] = []
        citation_ids: list[str] = []

        for index, parsed_claim in enumerate(parsed_claims, start=1):
            claim_id = f"claim_{index}"
            links: list[EvidenceLink] = []
            for citation_id in parsed_claim.citation_ids:
                citation_errors, link = self._resolve_citation(
                    citation_id,
                    selected_by_id,
                )
                errors.extend(citation_errors)
                if link is None:
                    continue
                links.append(link)
                if citation_id not in citation_ids:
                    citation_ids.append(citation_id)

            if links:
                support_status = "supported"
            else:
                support_status = "unsupported"
                errors.append(f"unsupported_claim:{claim_id}")

            claims.append(
                Claim(
                    claim_id=claim_id,
                    text=parsed_claim.text,
                    support_status=support_status,
                    evidence=links,
                )
            )

        answer_ids = list(
            dict.fromkeys(_CITATION_MARKER.findall(answer))
        )
        if is_refusal:
            if parsed_claims:
                errors.append("refusal_with_claims")
        else:
            if not parsed_claims:
                errors.append("missing_claims")
            if not answer_ids:
                errors.append("missing_citations")
            if set(answer_ids) != set(citation_ids):
                errors.append(
                    "citation_marker_mismatch:"
                    f"answer={','.join(answer_ids) or 'none'};"
                    f"claims={','.join(citation_ids) or 'none'}"
                )

        return EvidenceCheckResult(
            claims=claims,
            citation_ids=citation_ids,
            errors=list(dict.fromkeys(errors)),
        )

    def _resolve_citation(
        self,
        citation_id: str,
        selected_by_id: dict[str, RetrievalHit],
    ) -> tuple[list[str], EvidenceLink | None]:
        """Validate one citation ID and build its EvidenceLink."""
        if not is_valid_citation_id(citation_id):
            return [f"invalid_citation_id:{citation_id}"], None

        hit = selected_by_id.get(citation_id)
        if hit is None:
            return [f"invalid_citations:{citation_id}"], None

        chunk = hit.chunk
        if self._chunk_lookup is not None:
            stored = self._chunk_lookup(chunk.chunk_id)
            if stored is None:
                return [f"unknown_chunk:{chunk.chunk_id}"], None
            if stored != chunk:
                return [f"chunk_mismatch:{chunk.chunk_id}"], None
            chunk = stored

        span_error = _validate_chunk_record(chunk)
        if span_error is not None:
            return [
                f"invalid_char_range:{chunk.chunk_id}:{span_error}"
            ], None

        return [], _build_evidence_link(citation_id, chunk)


def _build_evidence_link(
    citation_id: str,
    chunk: Chunk,
) -> EvidenceLink:
    return EvidenceLink(
        citation_id=citation_id,
        chunk_id=chunk.chunk_id,
        quote=chunk.text,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
    )


def _validate_chunk_record(chunk: Chunk) -> str | None:
    """Check that the stored Chunk text and its character range agree."""
    span_error = validate_evidence_span(
        chunk=chunk,
        quote=chunk.text,
        start_char=chunk.start_char,
        end_char=chunk.end_char,
    )
    if span_error is not None:
        return span_error
    if len(chunk.text) != chunk.character_count:
        return "text_length_mismatch"
    return None
