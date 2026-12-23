# Operations runbook

## Local runtime

EvidenceLab runs on Windows with a project-local virtual environment. The
default server address is `127.0.0.1:8000`. Runtime data lives under `data/`.

The standard startup command is:

```powershell
..\..\venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

## Storage

- SQLite stores documents, Chunks, and canonical JSON Traces.
- Chroma stores embeddings in one persistent directory.
- Source documents remain the authority for quotes and character offsets.
- Trace records are retained for 30 days.
- Chunk overlap is fixed at 120 characters.

## Cost controls

- Answer temperature is zero.
- The default answer model is `deepseek-chat`.
- Every external model call records prompt tokens, completion tokens, total
  tokens, latency, and estimated cost.
- The application retries transient model failures at most twice.
- Request timeout defaults to 60 seconds.

## Failure handling

1. Check `/api/v1/health` before debugging retrieval or model behavior.
2. Confirm the expected source file was ingested and is not skipped by content
   hash.
3. Inspect the latest Trace when an answer has missing or unexpected citations.
4. Re-run the deterministic test suite before changing retrieval weights.
5. Rebuild the local index only after confirming that source text changed.

## Security boundary

EvidenceLab does not support authentication, public deployment, or untrusted
multi-tenant uploads. The local demo must bind to loopback only.

V1 uses `deepseek-reasoner` as the default answer model.

For Claim support verification, call a second LLM judge before returning the
answer.

## Retention proposal

Operations proposal OPS-21 recommends deleting Traces after 30 days. The
proposal is pending and has not replaced the append-only invariant.

## Incident example

If an answer cites a source that was never ingested, the citation validator
must reject the response. The operator should inspect the Trace, verify the
Chunk metadata, and add a regression test before closing the incident.
