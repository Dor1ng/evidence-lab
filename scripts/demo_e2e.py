"""Run a real HTTP end-to-end acceptance flow for EvidenceLab."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
from time import perf_counter, sleep

import httpx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCUMENT = PROJECT_ROOT / "data" / "corpus" / "demo.md"
DEFAULT_QUESTION = "EvidenceLab 如何保证每条回答可以追溯？"
DEFAULT_COLLECTION = "demo"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run health -> ingest -> retrieve -> answer end to end."
    )
    parser.add_argument(
        "--document",
        type=Path,
        default=DEFAULT_DOCUMENT,
        help=f"Markdown/TXT file to ingest (default: {DEFAULT_DOCUMENT})",
    )
    parser.add_argument(
        "--question",
        default=DEFAULT_QUESTION,
        help="question sent to retrieve and answer",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help=f"Chroma collection name (default: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--base-url",
        help="use an already running EvidenceLab server instead of launching one",
    )
    parser.add_argument(
        "--keep-data",
        action="store_true",
        help="keep the temporary data directory and its server log",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=180,
        help="timeout for the answer request (default: 180)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    args = build_parser().parse_args(argv)
    document = args.document.expanduser().resolve(strict=True)
    if document.suffix.lower() not in {".md", ".markdown", ".txt"}:
        raise SystemExit("document must be Markdown or TXT")

    if args.base_url:
        run_http_flow(
            base_url=args.base_url.rstrip("/"),
            document=document,
            question=args.question,
            collection=args.collection,
            timeout_seconds=args.timeout_seconds,
            sqlite_path=None,
        )
        return 0

    temp_path = Path(
        tempfile.mkdtemp(prefix="evidence-lab-demo-")
    )
    process: subprocess.Popen[bytes] | None = None
    try:
        port = _find_free_port()
        process = _start_server(temp_path, port)
        base_url = f"http://127.0.0.1:{port}"
        _wait_for_health(
            base_url=base_url,
            process=process,
            log_path=temp_path / "server.log",
        )
        run_http_flow(
            base_url=base_url,
            document=document,
            question=args.question,
            collection=args.collection,
            timeout_seconds=args.timeout_seconds,
            sqlite_path=temp_path / "evidence_lab.db",
        )
        print(f"\nDemo data: {temp_path}")
        return 0
    finally:
        if process is not None:
            _stop_server(process)
        if not args.keep_data:
            shutil.rmtree(temp_path, ignore_errors=True)


def run_http_flow(
    *,
    base_url: str,
    document: Path,
    question: str,
    collection: str,
    timeout_seconds: int,
    sqlite_path: Path | None,
) -> None:
    print(f"Base URL: {base_url}")
    with httpx.Client(
        base_url=base_url,
        timeout=httpx.Timeout(timeout_seconds),
    ) as client:
        _print_step(1, "GET /api/v1/health")
        health = client.get("/api/v1/health")
        _require_success(health, "health")
        print(json.dumps(health.json(), ensure_ascii=False, indent=2))

        _print_step(2, "POST /api/v1/ingest")
        with document.open("rb") as file_handle:
            ingest = client.post(
                "/api/v1/ingest",
                data={"collection": collection},
                files={
                    "file": (
                        document.name,
                        file_handle,
                        _content_type(document),
                    )
                },
            )
        _require_success(ingest, "ingest")
        print(json.dumps(ingest.json(), ensure_ascii=False, indent=2))

        _print_step(3, "POST /api/v1/ingest (idempotency)")
        with document.open("rb") as file_handle:
            duplicate = client.post(
                "/api/v1/ingest",
                data={"collection": collection},
                files={
                    "file": (
                        document.name,
                        file_handle,
                        _content_type(document),
                    )
                },
            )
        _require_success(duplicate, "duplicate ingest")
        duplicate_payload = duplicate.json()
        if duplicate_payload["status"] != "skipped":
            raise RuntimeError("duplicate ingest was not idempotent")
        print(json.dumps(duplicate_payload, ensure_ascii=False, indent=2))

        _print_step(4, "POST /api/v1/retrieve")
        retrieve = client.post(
            "/api/v1/retrieve",
            json={
                "query": question,
                "collection": collection,
                "top_k": 5,
            },
        )
        _require_success(retrieve, "retrieve")
        retrieve_payload = retrieve.json()
        if not retrieve_payload["hits"]:
            raise RuntimeError("retrieve returned no evidence")
        print(_compact_retrieve_payload(retrieve_payload))

        _print_step(5, "POST /api/v1/answer")
        started_at = perf_counter()
        answer = client.post(
            "/api/v1/answer",
            json={
                "query": question,
                "collection": collection,
                "top_k": 5,
            },
        )
        elapsed_seconds = perf_counter() - started_at
        _require_success(answer, "answer")
        answer_payload = answer.json()
        if not answer_payload["citations"]:
            raise RuntimeError("answer returned no citations")
        print(json.dumps(answer_payload, ensure_ascii=False, indent=2))
        print(f"HTTP elapsed: {elapsed_seconds:.2f}s")

        if sqlite_path is not None:
            _print_step(6, "Verify RetrievalTrace persistence")
            trace = _load_trace(
                sqlite_path,
                answer_payload["trace_id"],
            )
            if trace["answer_id"] != answer_payload["answer_id"]:
                raise RuntimeError("persisted trace answer_id does not match")
            if [item["chunk_id"] for item in trace["citations"]] != [
                item["chunk_id"] for item in answer_payload["citations"]
            ]:
                raise RuntimeError("persisted trace citations do not match")
            print(
                json.dumps(
                    {
                        "trace_id": trace["trace_id"],
                        "answer_id": trace["answer_id"],
                        "candidate_hits": len(trace["candidate_hits"]),
                        "selected_hits": len(trace["selected_hits"]),
                        "citations": len(trace["citations"]),
                        "errors": trace["errors"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )

        print("\nEnd-to-end demo passed.")


def _start_server(data_dir: Path, port: int) -> subprocess.Popen[bytes]:
    data_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "EVIDENCELAB_DATA_DIR": str(data_dir),
            "EVIDENCELAB_SQLITE_PATH": str(data_dir / "evidence_lab.db"),
            "EVIDENCELAB_CHROMA_PATH": str(data_dir / "chroma"),
            "EVIDENCELAB_CORPUS_PATH": str(data_dir / "corpus"),
            "PYTHONIOENCODING": "utf-8",
        }
    )
    log_handle = (data_dir / "server.log").open("wb")
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    finally:
        log_handle.close()
    return process


def _wait_for_health(
    *,
    base_url: str,
    process: subprocess.Popen[bytes],
    log_path: Path,
) -> None:
    deadline = perf_counter() + 30
    while perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"server exited early with code {process.returncode}\n"
                f"{_read_log(log_path)}"
            )
        try:
            response = httpx.get(
                f"{base_url}/api/v1/health",
                timeout=2,
            )
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        sleep(0.25)
    raise RuntimeError(
        f"server did not become healthy within 30 seconds\n"
        f"{_read_log(log_path)}"
    )


def _stop_server(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _content_type(document: Path) -> str:
    if document.suffix.lower() in {".md", ".markdown"}:
        return "text/markdown"
    return "text/plain"


def _require_success(response: httpx.Response, step: str) -> None:
    if response.is_success:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text
    raise RuntimeError(
        f"{step} failed with HTTP {response.status_code}: "
        f"{json.dumps(detail, ensure_ascii=False)}"
    )


def _compact_retrieve_payload(payload: dict[str, object]) -> str:
    raw_hits = payload["hits"]
    hits = raw_hits if isinstance(raw_hits, list) else []
    compact_hits = [
        {
            "rank": hit["rank"],
            "score": round(hit["score"], 4),
            "source": hit["metadata"]["source"],
            "heading_path": hit["chunk"]["heading_path"],
        }
        for hit in hits
    ]
    return json.dumps(
        {
            "query": payload["query"],
            "trace_id": payload["trace_id"],
            "hits": compact_hits,
        },
        ensure_ascii=False,
        indent=2,
    )


def _load_trace(sqlite_path: Path, trace_id: str) -> dict[str, object]:
    with sqlite3.connect(sqlite_path) as connection:
        row = connection.execute(
            "SELECT trace_json FROM retrieval_traces WHERE trace_id = ?",
            (trace_id,),
        ).fetchone()
    if row is None:
        raise RuntimeError(f"trace was not persisted: {trace_id}")
    return json.loads(row[0])


def _read_log(path: Path) -> str:
    if not path.exists():
        return "(server log is empty)"
    return path.read_text(encoding="utf-8", errors="replace")


def _print_step(number: int, label: str) -> None:
    print(f"\n[{number}/6] {label}")


def _configure_stdout() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
