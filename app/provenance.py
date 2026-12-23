"""Resolve chunk-level source locations from document provenance segments."""

from __future__ import annotations

from typing import Any

from app.models import Document


def resolve_chunk_provenance(
    document: Document,
    start_char: int,
    end_char: int,
) -> dict[str, Any]:
    """Map a chunk's normalized character range to PDF pages / DOCX paragraphs.

    Loader metadata stores ``provenance_segments`` with offsets in the same
    normalized text used by the chunker.  A chunk may span multiple segments
    when the configured chunk size crosses a page or paragraph boundary; all
    overlapping segments are retained with their clipped overlap range.
    """
    segments = document.metadata.get("provenance_segments")
    kind = document.metadata.get("provenance_kind")
    if not isinstance(segments, list) or not kind:
        return {}

    overlaps: list[dict[str, Any]] = []
    for raw in segments:
        if not isinstance(raw, dict):
            continue
        try:
            seg_start = int(raw.get("start_char", 0))
            seg_end = int(raw.get("end_char", 0))
        except (TypeError, ValueError):
            continue
        overlap_start = max(start_char, seg_start)
        overlap_end = min(end_char, seg_end)
        if overlap_end <= overlap_start:
            continue
        entry: dict[str, Any] = {
            "kind": raw.get("kind", kind),
            "start_char": overlap_start,
            "end_char": overlap_end,
        }
        for key in ("page", "paragraph", "style"):
            if key in raw and raw[key] is not None:
                entry[key] = raw[key]
        overlaps.append(entry)

    if not overlaps:
        return {}

    result: dict[str, Any] = {"kind": kind, "segments": overlaps}
    if kind == "pdf_pages":
        result["pages"] = sorted(
            {
                int(entry["page"])
                for entry in overlaps
                if entry.get("page") is not None
            }
        )
    elif kind == "docx_paragraphs":
        result["paragraphs"] = sorted(
            {
                int(entry["paragraph"])
                for entry in overlaps
                if entry.get("paragraph") is not None
            }
        )
    if len(overlaps) == 1:
        result["primary"] = overlaps[0]
    return result
