"""Ingest the fixed Week 5 corpus into an isolated Chroma collection."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings  # noqa: E402
from evals.corpus import CORPUS_PATHS  # noqa: E402
from app.embedder import Embedder  # noqa: E402
from app.ingestion import IngestService  # noqa: E402
from app.metadata_store import MetadataStore  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402


DEFAULT_COLLECTION = "week5-v1"
DEFAULT_DATA_DIR = PROJECT_ROOT / ".runtime" / "week5-v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest the six-document Week 5 evaluation corpus.",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = _with_data_dir(get_settings(), args.data_dir)
    settings.ensure_directories()

    service = IngestService(
        settings=settings,
        embedder=Embedder(
            settings.embedding_model,
            local_files_only=settings.embedding_local_files_only,
        ),
        metadata_store=MetadataStore(settings.sqlite_path),
        vector_store=VectorStore(
            settings.chroma_path,
            collection_name=args.collection,
        ),
    )

    for path in CORPUS_PATHS:
        response = service.ingest_path(
            path,
            source_root=PROJECT_ROOT,
        )
        print(
            f"{response.status}: {path.relative_to(PROJECT_ROOT)} "
            f"documents={response.documents} chunks={response.chunks} "
            f"skipped={response.skipped}",
            flush=True,
        )
    return 0


def _with_data_dir(settings: object, data_dir: Path) -> object:
    return settings.model_copy(
        update={
            "data_dir": data_dir,
            "sqlite_path": data_dir / "evidence_lab.db",
            "chroma_path": data_dir / "chroma",
            "corpus_path": data_dir / "corpus",
        }
    )


if __name__ == "__main__":
    raise SystemExit(main())
