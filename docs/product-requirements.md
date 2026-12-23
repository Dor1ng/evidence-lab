# EvidenceLab product requirements

## Product goal

EvidenceLab is a local-first RAG workbench for technical documents. Its core
promise is that every factual answer can be traced to a real stored Chunk.

## V1 requirements

- The answer endpoint must return structured Claims.
- Every factual Claim must contain at least one valid context citation.
- The deterministic evidence checker is mandatory and must not call a second
  language model.
- Citation validity must remain 100 percent.
- The supported Claim ratio must be at least 95 percent before launch.
- Unsupported, conflicting, or citation-invalid answers must use the shared
  refusal response.
- The browser interface must show the answer, Claims, citations, and Trace.
- Chunk overlap is fixed at 100 characters.

## V1 non-goals

- No OCR, multimodal ingestion, or image retrieval.
- No login system, tenant isolation, or remote multi-user deployment.
- No GraphRAG or automatic knowledge-graph construction.
- No strategy experiment console in V1.
- Multi-hop evaluation is deferred to V2.

## User workflow

1. Import Markdown or TXT files into a collection.
2. Ask a question from the CLI, API, or browser interface.
3. Inspect the generated Claims and their source citations.
4. Open the Trace to inspect candidate evidence, selected evidence, latency,
   token usage, and estimated cost.

## Conflict policy

If two active documents give incompatible answers, the system must not choose
one silently. It must refuse or clearly report the conflict.

## Version history

V0 returned an answer with Chunk-level citations. V1 adds Claim-level evidence
mapping and deterministic validation while keeping the old response fields for
backward compatibility.
