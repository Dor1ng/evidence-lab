"""Shared safe relative-path helpers for uploads and import jobs."""

from __future__ import annotations

from pathlib import Path, PurePosixPath


def safe_relative_path(filename: str) -> Path:
    """Validate an uploaded relative path and return a native relative Path."""
    normalized = (filename or "").replace("\\", "/")
    parts = normalized.split("/")
    if (
        not normalized
        or normalized.startswith("/")
        or any(
            not part or part in {".", ".."} or ":" in part
            for part in parts
        )
    ):
        raise ValueError(
            "uploaded path must be relative and must not contain '.' or '..'"
        )
    relative_path = PurePosixPath(*parts)
    return Path(*relative_path.parts)


def normalize_logical_path(source: str) -> str:
    """Normalize a document source into the collection's logical path key."""
    normalized = source.replace("\\", "/").strip()
    if not normalized:
        raise ValueError("document source must not be empty")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"invalid logical document path: {source!r}")
    return "/".join(parts)
