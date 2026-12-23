# EvidenceLab architecture

## Scope

EvidenceLab v1 includes the retrieval and answer foundation, Claim-level
evidence mapping, deterministic evidence checker, single-page Web UI, Trace
replay, and the completed Week 6 strategy experiment console. The experiment
console fixed the corpus, dataset, embedding model, and answer model while
comparing candidate pool size, linear/RRF reranking, and answer context size.

```mermaid
flowchart LR
    A[Markdown / TXT] --> B[Loader]
    B --> C[Heading-aware Chunker]
    C --> D[(SQLite metadata)]
    C --> E[Embedding model]
    E --> F[(Chroma vectors)]
    Q[Question] --> X[Technical-term expansion]
    X --> G[Vector Retriever]
    X --> L[SQLite lexical Retriever]
    F --> G
    D --> L
    G --> M[Candidate merge]
    L --> M
    M --> R[Hybrid reranker]
    R --> H[Context builder]
    H --> I[DeepSeek]
    I --> J[Answer + Citations]
    R --> K[RetrievalTrace]
    J --> K
    K --> D
```

## Data flow

1. The loader normalizes source text and computes a file hash.
2. The chunker creates deterministic, heading-aware chunks with character offsets.
3. SQLite stores document and chunk metadata; Chroma stores embeddings.
4. Retrieval merges vector and SQLite lexical candidates, applies source
   diversity, reranks the pool, and records both source ranks and scores.
5. The answer service sends the selected `context_k` evidence to the model.
6. Citation validation rejects any citation that cannot be mapped to a stored chunk.
7. The complete retrieval and answer path is persisted as a `RetrievalTrace`.

Week 4 stores traces in SQLite as canonical JSON. A trace starts with
candidate and selected hits, then is finalized with the answer, validated
citations, token usage, estimated cost, and latency.

V1 additionally returns structured Claims. Each Claim carries evidence links
to selected Chunks, and the deterministic evidence checker rejects a response
whose Claims are unsupported or whose answer markers do not match its Claims.

## V1 default retrieval strategy

The current strategy on the frozen six-document corpus is:

| Setting | Value |
|---|---:|
| Candidate pool | 20 |
| Rerank mode | linear |
| Vector weight | 0.5 |
| Lexical weight | 0.5 |
| Lexical heading weight | 0.2 |
| Source diversity penalty | 0.05 |
| Context dedup | enabled |
| Returned hits (`top_k`) | 5 |
| Answer context (`context_k`) | 5 |

On the 35-question development split, the old vector baseline reached
`16/36` Recall@5. The final hybrid configuration reached `31/36 (86.1%)`.
The 15-question final test split remains frozen until the configuration is
accepted.

The development result clears both the 75 percent sprint gate and the
85 percent product gate. The product gate still needs confirmation on the
frozen final-test split. `context_k=3` remains the conservative fallback when
token cost or latency is the binding constraint.

The runtime values remain environment-configurable through `EVIDENCELAB_*`.
The actual values used by a request are recorded in its `RetrievalTrace`
configuration, so reports and diagnostics must use the trace rather than
assume the documentation values were active.

## API contract

### `GET /api/v1/health`

Returns application status and the configured data directory.

### `POST /api/v1/ingest`

Imports one Markdown or TXT file into a collection using multipart upload:

- `file`: required upload
- `collection`: optional form field, default `default`

The endpoint writes the upload to a temporary file and passes it to the same
`IngestService` used by the CLI. Relative subdirectories in the uploaded
filename are preserved in the document source. A repeated upload with the
same source and content is skipped.

### `GET /api/v1/knowledge-bases`

Returns every Chroma collection with its indexed document and chunk counts.
An empty `default` collection is included when no collection exists yet.

### `GET /api/v1/knowledge-bases/{collection}/preview`

Returns a bounded list of documents and chunks for one collection without
creating the collection or modifying stored data. Query parameters
`max_chunks_per_document` and `max_documents` limit the preview payload.

### `POST /api/v1/retrieve`

Input:

```json
{
  "query": "What is EvidenceLab?",
  "collection": "default",
  "top_k": 5
}
```

Returns ranked `RetrievalHit` values and a `trace_id`.

### `POST /api/v1/answer`

Returns `AnswerResponse` with:

- answer text
- chunk-level citations
- trace identifier
- model name
- latency
- token usage and estimated cost

The response also includes structured Claims with validated evidence links.

The answer endpoint must return an explicit insufficient-evidence response when
the selected context does not support the question.

The accepted V1 field and refusal contract is documented in
[claim-contract.md](claim-contract.md).

The strategy experiment configuration and run records are frozen in
[experiment-contract.md](experiment-contract.md).

### `GET /api/v1/traces/{trace_id}`

Returns the stored `RetrievalTrace` for one retrieval or answer request, or
`404` when the trace does not exist.

### `GET /`

Serves the single-page Web UI. Its static assets live under `app/static/` and
call the JSON API from the browser.

DeepSeek is initialized lazily. An empty retrieval result returns the explicit
refusal without requiring an API key or making a model call.

## Core invariants

- Chunk and citation offsets are half-open character ranges.
- Duplicate content is idempotent: the same source and content do not create
  additional chunks.
- A citation must always resolve to an existing chunk and source.
- A supported Claim must contain at least one EvidenceLink; an unsupported
  Claim must contain none.
- Retrieval and answer traces are append-only during Week 4.
