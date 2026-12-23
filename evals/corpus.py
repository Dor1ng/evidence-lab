"""Canonical Week 5 evaluation corpus document list."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_PATHS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "docs" / "architecture.md",
    PROJECT_ROOT / "docs" / "product-requirements.md",
    PROJECT_ROOT / "docs" / "retrieval-design.md",
    PROJECT_ROOT / "docs" / "evaluation-guide.md",
    PROJECT_ROOT / "docs" / "operations-runbook.md",
]
