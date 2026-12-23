# Experiment contract

## Purpose

The experiment runner compares existing retrieval choices without adding a new
model or changing the scoring rules. Every run is reproducible from its stored
configuration snapshot and raw JSONL artifact.

## ExperimentConfig

`ExperimentConfig` is immutable and records:

- `experiment_name` and `collection`
- dataset path and SHA-256
- dataset split: `all`, `dev`, or `test`
- evaluation mode: `full` or `retrieval`
- fixed corpus SHA-256
- optional code revision
- embedding and answer model names
- resolved pre-rerank `candidate_pool_size`
- `top_k` for returned hits
- `context_k` for the answer context
- `rerank_mode`: `linear` or `rrf`
- `rerank_vector_weight`, `rerank_lexical_weight`, and `rrf_k`
- `lexical_recall_enabled` and `lexical_heading_weight`
- `source_diversity_penalty`
- `context_dedup_enabled`
- model `temperature`
- zero-based `repeat_index`

`context_k` must not exceed `top_k`.

## Retrieval diagnostics

Each trace records these distinct views:

- `raw_candidates`: the merged pre-rerank candidate pool, including vector
  rank, lexical rank, both scores, merge score, and candidate sources.
- `reranked_hits`: the full reranked pool. Each hit records vector rank,
  lexical rank, vector score, lexical score, and final score.
- `candidate_hits` and `selected_hits`: the backward-compatible returned hits
  and the answer context.

The trace configuration records vector, lexical, and merged candidate counts.

Linear reranking uses:

`rerank_vector_weight * normalized_vector_score + rerank_lexical_weight * normalized_lexical_score`

Reciprocal rank fusion uses `k=60` by default:

`1 / (rrf_k + vector_rank) + 1 / (rrf_k + lexical_rank)`

Linear weights do not participate in RRF mode.

## ExperimentRun

Each invocation writes one raw JSONL artifact and one SQLite summary:

- `run_id`, `experiment_name`, status, and timestamps
- the complete `ExperimentConfig`
- artifact path
- strict, answerable, refusal, Recall@5, citation, Claim, token, cost,
  latency, and error metrics

The per-question JSONL contains the answer, citations, Claims, expected
behavior, the config snapshot, raw candidates, full reranked hits, returned
hits, selected hits, and runtime errors.

## Repeat policy

- Retrieval metrics are deterministic and use one run per retrieval
  configuration.
- End-to-end strict pass and refusal stability use three runs per
  configuration, identified by `repeat_index` 0, 1, and 2.
- Reports must show all repeats, per-question flips, and the metric range.
  A single best run must not be used to choose the default policy.

## Runner

The existing runner accepts configuration overrides without code changes:

```powershell
..\..\venv\Scripts\python.exe evals\run_eval.py `
  --experiment-name pool-20-linear `
  --candidate-pool-size 20 `
  --context-k 5 `
  --rerank-mode linear `
  --workers 8 `
  --repeat-index 0
```

For deterministic retrieval diagnosis:

```powershell
..\..\venv\Scripts\python.exe evals\run_eval.py `
  --split dev `
  --retrieval-only `
  --candidate-pool-size 20 `
  --workers 4
```

Retrieval-only runs do not call the answer model. They report Recall@5 and
retrieval latency but cannot be used to build the end-to-end report.

`--workers` controls question-level answer concurrency. Retrieval and Chroma
access remain serialized, SQLite writes are locked, and results are returned in
dataset order. Concurrency is an execution detail, not a strategy axis; the
three-repeat policy is unchanged.

The report builder requires the `experiment_config` snapshot in the raw JSONL.
It must not infer configuration from the currently loaded environment.
