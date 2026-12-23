"""Command-line entry point for EvidenceLab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
from typing import Sequence

from app.answer import AnswerService
from app.chunker import ChunkingError
from app.config import Settings, get_settings
from app.embedder import Embedder
from app.ingestion import IngestService
from app.llm import LLMConfigurationError, LLMError
from app.loader import DocumentLoadError
from app.metadata_store import MetadataStore
from app.models import RetrieveResponse
from app.retrieval import RetrievalService
from app.vector_store import VectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="ingest one Markdown or TXT file",
    )
    ingest_parser.add_argument("path", type=Path)
    ingest_parser.add_argument(
        "--collection",
        default="default",
        help="Chroma collection name (default: default)",
    )

    retrieve_parser = subparsers.add_parser(
        "retrieve",
        help="retrieve relevant chunks for a query",
    )
    retrieve_parser.add_argument("query")
    retrieve_parser.add_argument(
        "--collection",
        default="default",
    )
    retrieve_parser.add_argument("--top-k", type=int, default=None)

    answer_parser = subparsers.add_parser(
        "answer",
        help="retrieve evidence and answer with DeepSeek",
    )
    answer_parser.add_argument("query")
    answer_parser.add_argument(
        "--collection",
        default="default",
    )
    answer_parser.add_argument("--top-k", type=int, default=None)
    return parser


def build_metadata_store(settings: Settings) -> MetadataStore:
    return MetadataStore(settings.sqlite_path)


def build_vector_store(
    settings: Settings,
    *,
    collection_name: str = "default",
) -> VectorStore:
    return VectorStore(
        settings.chroma_path,
        collection_name=collection_name,
    )


def build_embedder(settings: Settings) -> Embedder:
    return Embedder(
        settings.embedding_model,
        local_files_only=settings.embedding_local_files_only,
    )


def build_ingest_service(
    settings: Settings,
    *,
    collection_name: str = "default",
) -> IngestService:
    return IngestService(
        settings=settings,
        embedder=build_embedder(settings),
        metadata_store=build_metadata_store(settings),
        vector_store=build_vector_store(
            settings,
            collection_name=collection_name,
        ),
    )


def build_retrieval_service(
    settings: Settings,
    *,
    collection_name: str = "default",
) -> RetrievalService:
    return RetrievalService(
        settings=settings,
        embedder=build_embedder(settings),
        metadata_store=build_metadata_store(settings),
        vector_store=build_vector_store(
            settings,
            collection_name=collection_name,
        ),
    )


def build_answer_service(
    settings: Settings,
    *,
    collection_name: str = "default",
) -> AnswerService:
    metadata_store = build_metadata_store(settings)
    return AnswerService(
        settings=settings,
        retrieval_service=RetrievalService(
            settings=settings,
            embedder=build_embedder(settings),
            metadata_store=metadata_store,
            vector_store=build_vector_store(
                settings,
                collection_name=collection_name,
            ),
        ),
        metadata_store=metadata_store,
        llm_client=None,
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    settings = settings or get_settings()
    settings.ensure_directories()

    try:
        if args.command == "ingest":
            response = build_ingest_service(
                settings,
                collection_name=args.collection,
            ).ingest_path(args.path)
            payload = response.model_dump(mode="json")
        elif args.command == "retrieve":
            trace = build_retrieval_service(
                settings,
                collection_name=args.collection,
            ).retrieve(
                args.query,
                top_k=args.top_k,
            )
            payload = RetrieveResponse(
                query=trace.query,
                hits=trace.candidate_hits,
                trace_id=trace.trace_id,
            ).model_dump(mode="json")
        else:
            response = build_answer_service(
                settings,
                collection_name=args.collection,
            ).answer(
                args.query,
                top_k=args.top_k,
            )
            payload = response.model_dump(mode="json")
    except (
        ChunkingError,
        DocumentLoadError,
        LLMConfigurationError,
        LLMError,
        OSError,
        RuntimeError,
        ValueError,
        sqlite3.Error,
    ) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
