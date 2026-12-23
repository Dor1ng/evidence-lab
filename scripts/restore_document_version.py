"""Restore a retained historical document version as the active one.

Task 05 keeps previous versions in ``collection_documents`` and global rows.
This operator script is the deliberate "restore old version" path; normal
ingestion only switches versions forward or rolls back automatically on
failure.  It is a dry run unless ``--apply`` is passed.

Example (from projects/evidence-lab)::

    ..\\..\\venv\\Scripts\\python.exe scripts\\restore_document_version.py `
        --collection default --document-id doc_xxx
    ..\\..\\venv\\Scripts\\python.exe scripts\\restore_document_version.py `
        --collection default --document-id doc_xxx --apply
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings  # noqa: E402
from app.knowledge_management import (  # noqa: E402
    DocumentNotFoundError,
    KnowledgeManagementService,
    RestoreError,
)
from app.metadata_store import MetadataStore  # noqa: E402
from app.vector_store import VectorStore  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Restore an inactive document version as active."
    )
    parser.add_argument("--collection", required=True)
    parser.add_argument(
        "--document-id",
        required=True,
        help="document_id of the retained version to activate",
    )
    parser.add_argument("--sqlite-path", type=Path, default=None)
    parser.add_argument("--chroma-path", type=Path, default=None)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="perform the switch; without it only print the plan",
    )
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    sqlite_path = args.sqlite_path or settings.sqlite_path
    chroma_path = args.chroma_path or settings.chroma_path
    store = MetadataStore(sqlite_path)
    vector_store = VectorStore(chroma_path, collection_name=args.collection)
    management = KnowledgeManagementService(
        settings=settings,
        metadata_store=store,
        vector_stores={args.collection: vector_store},
    )
    target = store.get_collection_document(
        args.collection,
        args.document_id,
    )
    if target is None:
        print(
            json.dumps(
                {
                    "error": (
                        f"document {args.document_id} is not part of "
                        f"{args.collection}"
                    )
                },
                ensure_ascii=False,
            )
            if args.json
            else f"document {args.document_id} is not part of {args.collection}",
            file=sys.stderr,
        )
        return 2
    active = store.get_active_document_by_path(
        args.collection,
        target["logical_path"],
    )
    active_id = active["document"].document_id if active else None
    versions = store.list_document_versions(
        args.collection,
        target["logical_path"],
    )
    plan = {
        "collection": args.collection,
        "logical_path": target["logical_path"],
        "document_id": args.document_id,
        "target_version": target["version"],
        "target_is_active": bool(target["is_active"]),
        "currently_active_document_id": active_id,
        "versions": [
            {
                "document_id": item["document"].document_id,
                "version": item["version"],
                "is_active": bool(item["is_active"]),
            }
            for item in versions
        ],
        "applied": False,
    }
    if not target["is_active"] and active_id == args.document_id:
        plan["message"] = "target is already active"
    if args.apply and not target["is_active"]:
        try:
            restored = management.restore_document_version(
                args.collection,
                args.document_id,
            )
        except (DocumentNotFoundError, ValueError, RestoreError) as exc:
            print(
                json.dumps(
                    {**plan, "error": str(exc)},
                    ensure_ascii=False,
                )
                if args.json
                else f"restore failed: {exc}",
                file=sys.stderr,
            )
            return 1
        plan.update(
            {
                "applied": True,
                "active_document_id": restored.document.document_id,
                "active_version": restored.document.version,
                "chunks": len(restored.chunks),
                "message": "previous version restored as active",
            }
        )
    output = plan
    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        for key, value in output.items():
            print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
