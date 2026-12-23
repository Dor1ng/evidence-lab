# Week 6: Pool-20 Linear Repeatability

Run date: 2026-10-13

## Purpose

Verify that the strategy experiment runner can execute the same configuration
twice, persist both runs, and produce comparable artifacts.

## Experimental setup

- Collection: `week6-v1`
- Corpus snapshot: 6 documents, 52 chunks, 52 vectors
- Candidate pool: 20
- Returned hits: `top_k=5`
- Answer context: `context_k=3`
- Rerank: linear with `vector=0.4`, `lexical=0.6`
- Dataset: the corrected 50-question set dated 2026-10-12

The second run differs only in `repeat_index`.

## Runs

| Repeat | Run ID | Raw result | Strict pass | Recall@5 | Citation validity | Supported claims | p95 latency |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | `run_f369d099caa9445cb2dc327806f212cb` | `results/week6-pool-20-linear-r0.jsonl` | 31/50 | 27/48 | 37/37 | 57/57 | 2350.0 ms |
| 1 | `run_9f1c0da55fa14e2f817c609ce6115170` | `results/week6-pool-20-linear-r1.jsonl` | 31/50 | 27/48 | 38/38 | 58/58 | 1925.9 ms |

## Repeatability result

- The stored configuration snapshots are identical except for `repeat_index`.
- The `selected_hits` chunk sequence is identical on all 50 questions.
- Both repeats have 31/50 strict pass and no strict-pass flips.
- Citation and Claim counts vary by one because the model wrote one additional
  cited Claim in repeat 1; this is answer-level variation, not retrieval drift.
- Token usage, cost, and latency vary slightly between runs.

## Conclusion

The minimal experiment loop is reproducible for retrieval configuration
comparison. A single run is enough for deterministic retrieval metrics, while
answer-level metrics must be compared across repeat indices. No candidate
pool, rerank weight, or `context_k` default should be selected from these two
baseline repeats alone.
