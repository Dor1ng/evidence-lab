# Week 6: Context Size and Default Strategy

Run date: 2026-10-15

## Purpose

Compare answer context sizes on the frozen Week 6 snapshot and choose
the V1 default strategy. Retrieval remains deterministic; answer-level
results are compared across repeat indices.

## Experimental setup

- Collection: `week6-v1`
- Dataset SHA-256: `13ec0804fdd5...`
- Corpus SHA-256: `42628c370587...`
- Code revision: `6e89bfd576d9391ae45e6e1009ef6967abca1890`
- Embedding model: `BAAI/bge-small-zh-v1.5`
- Answer model: `deepseek-chat`
- Fixed: `top_k=5`, `temperature=0.0`
- Repeats: up to three per configuration, reported individually
- Working tree note: runs recorded `HEAD` as the code revision while
  the runner and report changes were still uncommitted.
- Runtime note: the real DeepSeek endpoint showed intermittent
  60-second stalls during this session; runs may therefore take longer
  than the Day-3 artifacts while preserving the same configuration.

## Context size at pool=20

| Configuration | Strict pass r0/r1/r2 | Mean | Recall@5 | Citation validity | Supported claims | Context hits | p95 range |
|---|---:|---:|---:|---|---:|---:|---|
| pool=20, linear v=0.5, context_k=3 | 33/33/32 | 32.67 | 27/48 (56.25%) | 37/37 (100.00%) | 57/57 (100.00%) | 3 | 2048, 2305, 2045 ms |
| pool=20, linear v=0.5, context_k=5 | 33/33/33 | 33.00 | 27/48 (56.25%) | 45/45 (100.00%) | 68/68 (100.00%) | 5 | 4368, 3801, 24763 ms |

Recall@5 is computed from the returned top-5 hits and is therefore
unchanged by `context_k`. The strict-pass comparison isolates how many
of those hits enter the answer context.

## Pool interaction

No pool=40 x linear v=0.5 runs are available yet. The Day-3 pool sweep used linear v=0.4 and is documented separately.

## Per-question strict-pass flips

### pool=20, linear v=0.5, context_k=3

| Question | Category | Pass pattern |
|---|---|---|
| `E12` | cross_chunk | `PPF` |

### pool=20, linear v=0.5, context_k=5

No strict-pass flips across the available repeats.

## Gate status

| Gate | Target | Observed result | Status |
|---|---:|---|---|
| Recall@5 | >= 0.85 | 27/48 (56.25%) | fail |
| Citation validity | 100% | 45/45 (100.00%) | pass |
| Supported claim ratio | >= 0.90 | 68/68 (100.00%) | pass |
| p95 latency | <= 10 s | 24763 ms | fail |

The p95 latency gate is an end-to-end measurement and was affected
by the intermittent DeepSeek stalls observed during this session.
The stable Day-3 artifacts had p95 latency below 2.4 seconds; the
latency gate should be rechecked in a stable API window before it
is treated as a regression from `context_k`.

## Default strategy recommendation

Recommend `candidate_pool_size=20`, `rerank_mode=linear`, `rerank_vector_weight=0.5`, `rerank_lexical_weight=0.5`, `top_k=5`, `context_k=5`.
This arm has the highest observed strict-pass mean (33.00/50) among the available configurations.
The gain over `context_k=3` is one strict-pass question in one repeat, and the larger context increases token usage. If cost or latency becomes the binding constraint, `context_k=3` remains the conservative fallback.
Recall@5 remains 27/48 (56.25%) and therefore still fails the 85% gate; the recommendation is a strict-pass default, not a claim that retrieval quality is solved.
All available configurations have three repeats, so the choice is not based on a single run.

## Artifacts

Raw JSONL files live under `evals/results/` (not committed).

| Configuration | Results |
|---|---|
| pool=20, linear v=0.5, context_k=3 | `week6-pool-20-linear-w50-r0.jsonl`, `week6-pool-20-linear-w50-r1.jsonl`, `week6-pool-20-linear-w50-r2.jsonl` |
| pool=20, linear v=0.5, context_k=5 | `week6-pool-20-linear-w50-ctx5-r0.jsonl`, `week6-pool-20-linear-w50-ctx5-r1.jsonl`, `week6-pool-20-linear-w50-ctx5-r2.jsonl` |
