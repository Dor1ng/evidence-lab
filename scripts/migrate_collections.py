"""Inventory, backfill, verify or roll back the task-04 collection mapping.

Examples (from projects/evidence-lab):

    # read-only inventory; no schema or Chroma writes
    ..\\..\\venv\\Scripts\\python.exe scripts\\migrate_collections.py --inventory

    # backfill the live data directory (idempotent; SQLite backup first)
    ..\\..\\venv\\Scripts\\python.exe scripts\\migrate_collections.py --apply ^
        --backup-dir .runtime\\backups\\task04

    # integrity diff
    ..\\..\\venv\\Scripts\\python.exe scripts\\migrate_collections.py --verify

    # restore the pre-task-04 retrieval behavior (mapping/FTS dropped;
    # documents, chunks, content and traces retained)
    ..\\..\\venv\\Scripts\\python.exe scripts\\migrate_collections.py --rollback

Use ``--sqlite-path``/``--chroma-path`` for temporary copies.  Never point
``--rollback`` at the live data directory unless you intend to revert the
mapping: it is the documented rollback path, not a test tool.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.metadata_store import MetadataStore  # noqa: E402
from app.migration import (  # noqa: E402
    apply_plan,
    build_plan,
    rollback_mapping,
    verify_mapping,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EvidenceLab collection mapping migration tool",
    )
    parser.add_argument("--sqlite-path", type=Path, default=None)
    parser.add_argument("--chroma-path", type=Path, default=None)
    parser.add_argument(
        "--collection",
        action="append",
        default=None,
        help="Limit to one collection (repeatable).",
    )
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--backup-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not any((args.inventory, args.apply, args.verify, args.rollback)):
        args.inventory = True
    if args.apply and args.rollback:
        raise SystemExit("--apply and --rollback are mutually exclusive")
    settings = None
    if args.sqlite_path is None or args.chroma_path is None:
        from app.config import get_settings

        settings = get_settings()
        sqlite_path = args.sqlite_path or settings.sqlite_path
        chroma_path = args.chroma_path or settings.chroma_path
    else:
        sqlite_path = args.sqlite_path
        chroma_path = args.chroma_path

    if args.inventory:
        store = MetadataStore(sqlite_path, read_only=True)
        plans = build_plan(chroma_path, store, collections=args.collection)
        payload = {"plans": [plan.as_dict() for plan in plans]}
        _emit(payload, args.as_json)
    if args.apply:
        if args.backup_dir is not None:
            backup_dir = Path(args.backup_dir)
            backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            target = backup_dir / f"{sqlite_path.stem}-{stamp}.db"
            shutil.copy2(sqlite_path, target)
            payload_backup = str(target)
        else:
            payload_backup = None
        store = MetadataStore(sqlite_path)
        plans = build_plan(chroma_path, store, collections=args.collection)
        results = apply_plan(chroma_path, store, plans)
        verification = verify_mapping(
            chroma_path, store, collections=args.collection
        )
        _emit(
            {
                "backup": payload_backup,
                "applied": results,
                "verification": verification,
            },
            args.as_json,
        )
        if not verification["ok"]:
            return 1
    if args.verify:
        store = MetadataStore(sqlite_path, read_only=True)
        verification = verify_mapping(
            chroma_path, store, collections=args.collection
        )
        _emit({"verification": verification}, args.as_json)
        if not verification["ok"]:
            return 1
    if args.rollback:
        store = MetadataStore(sqlite_path)
        result = rollback_mapping(
            chroma_path, store, collections=args.collection
        )
        _emit(result, args.as_json)
    return 0


def _emit(payload: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
