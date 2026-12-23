# Week 6: Candidate Pool and Rerank Strategy Sweeps

Run date: 2026-10-14

## Purpose

Run the two Day-3 strategy sweeps on the frozen `week6-v1` snapshot and keep
comparable runner artifacts: candidate pool size (20 / 40 / full) and rerank
strategy (linear vector weight 0.4 / 0.5 / 0.6 and RRF with `k=60`).

This document reports the two sweeps only. Selecting a Week 6 default strategy
also needs the `context_k` comparison, which is still open.

## Experimental setup

- Collection: `week6-v1` (6 documents, 52 chunks, 52 vectors)
- Dataset: corrected 50-question set, SHA-256 `13ec0804...`
- Corpus snapshot: SHA-256 `42628c37...`
- Code revision: `6e89bfd`
- Fixed: `top_k=5`, `context_k=3`, `temperature=0`
- Repeats: `repeat_index` 0, 1, and 2 for every configuration
- Pool sweep holds rerank at `linear, vector=0.4, lexical=0.6`
- Rerank sweep holds `candidate_pool_size=20`
- Pool-20 / linear-0.4 repeats 0 and 1 come from the 2026-10-13
  repeatability check. They share the same dataset, corpus, and code hashes as
  today's runs, so only repeat 2 was added. The other five configurations are
  new three-repeat batches from 2026-10-14.

## Retrieval determinism

For every configuration the `selected_hits` chunk sequence is identical on all
50 questions across the three repeats. Retrieval metrics are therefore read
from repeat 0, and answer-level metrics are reported as a three-repeat range.

## Sweep 1: candidate pool size

| Pool | Resolved | Strict pass r0/r1/r2 | Mean | Recall@5 | Citation validity | Supported claims | p95 range |
|---|---:|---|---:|---:|---|---|---|
| 20 | 20 | 31/31/32 | 31.33 | 27/48 (56.25%) | 100% | 100% | 1926-2350 ms |
| 40 | 40 | 29/31/30 | 30.00 | 30/48 (62.50%) | 100% | 100% | 1985-2295 ms |
| full | 52 | 30/29/29 | 29.33 | 28/48 (58.33%) | 100% | 100% | 2106-2330 ms |

Evidence coverage changes in the top-5 candidate set:

| Question | pool=20 | pool=40 | full |
|---|---|---|---|
| `E08` | 1 item missing | covered | covered |
| `E16` | 1 item missing | covered | covered |
| `E29` | covered | covered | 2 items missing |
| `E32` | 2 items missing | 1 item missing | 1 item missing |

All other questions keep the same coverage status across the three pools.
Totals: pool=20 misses 21 of 48 expected evidence items, pool=40 misses 18,
and the full pool misses 20.

Findings:

- Growing the pool is not monotonic. `pool=40` recovers `E08` and `E16` and
  raises Recall@5 from 27/48 to 30/48, but strict pass does not improve
  (mean 31.33 -> 30.00).
- The full 52-chunk pool is worse than `pool=40` on both Recall@5 and strict
  pass. The extra candidates push `E29`'s evidence out of the reranked top-5.
- Top-5 evidence coverage is not the binding constraint for strict pass. More
  expected evidence inside the top-5 did not turn into more passing answers,
  which points at the reranked top-3 context and answer stage.
- No pool size comes close to the Recall@5 >= 0.85 gate; the best is 62.50%.

## Sweep 2: rerank strategy at pool=20

| Rerank | Strict pass r0/r1/r2 | Mean | Recall@5 | Citation validity | Supported claims | Answer flips |
|---|---|---:|---:|---|---|---|
| linear v=0.4 | 31/31/32 | 31.33 | 27/48 (56.25%) | 100% | 100% | `E45` F/F/P |
| linear v=0.5 | 33/33/32 | 32.67 | 27/48 (56.25%) | 100% | 100% | `E12` P/P/F |
| linear v=0.6 | 31/31/31 | 31.00 | 27/48 (56.25%) | 100% | 100% | none |
| RRF k=60 | 30/31/31 | 30.67 | 26/48 (54.17%) | 100% | 100% | `E12` F/P/P |

Category pass counts at repeat 0:

| Rerank | single_fact | cross_chunk | constrained | conflict | unanswerable |
|---|---|---|---|---|---|
| linear v=0.4 | 9/11 | 5/12 | 4/10 | 3/7 | 10/10 |
| linear v=0.5 | 9/11 | 5/12 | 4/10 | 5/7 | 10/10 |
| linear v=0.6 | 9/11 | 4/12 | 4/10 | 4/7 | 10/10 |
| RRF k=60 | 8/11 | 2/12 | 4/10 | 6/7 | 10/10 |

Findings:

- At pool=20, linear `v=0.5` is the strongest strict-pass arm. Its worst repeat
  (32) equals the best repeat of `v=0.4` (32) and its mean is 32.67 versus
  31.33. At repeat 0 it gains `E44` and `E45` with no baseline pass lost.
- The gain does not come from extra evidence coverage: Recall@5 stays at 27/48.
  `v=0.5` changes the top-3 context on 21/50 questions, so the improvement is
  in context composition and the answer built from it.
- `v=0.6` is the most stable arm but lands at 31/31/31, no better than the
  current `v=0.4` baseline.
- RRF reorders the most (top-3 changed on 40/50 questions). It is the only arm
  that clearly improves conflict refusal (6/7 versus 3-5/7), but it loses
  `cross_chunk` (2/12) and `single_fact` (8/11) and is the worst arm overall at
  30.67 mean.
- `E12` and `E45` are the only strict-pass flippers in the whole sweep, so each
  configuration carries a 1-2 question range. No default should be chosen from
  a single repeat.

## Cross-cutting status

| Gate | Target | Best result | Status |
|---|---|---|---|
| Recall@5 | >= 0.85 | 30/48 (62.50%), pool=40 | fail |
| Citation validity | 100% | 100% in every run | pass |
| Supported Claim ratio | >= 0.90 | 100% in every run | pass |
| p95 latency | <= 10 s | <= 2.4 s in every run | pass |

## Inputs for the Day-4 report

- `context_k=3` versus `context_k=5` is still unrun and is the remaining
  required comparison.
- Today's sweeps isolated the two axes. The two best settings came from
  different axes (`pool=40` for Recall@5, linear `v=0.5` for strict pass), so
  the combined `pool=40 x linear v=0.5` setting is worth one interaction check
  before freezing the default.

## Artifacts

Raw JSONL files live under `evals/results/` (not committed). Each run also has
an `ExperimentRun` row in `.runtime/week6-v1/evidence_lab.db`.

| Configuration | r0 | r1 | r2 |
|---|---|---|---|
| pool=20, linear v=0.4 | `run_f369d099` | `run_9f1c0da5` | `run_e2c567ca` |
| pool=40, linear v=0.4 | `run_5764dfaa` | `run_87e03c87` | `run_d3874c1f` |
| full pool, linear v=0.4 | `run_e461cba9` | `run_109ce2c1` | `run_e440dfb5` |
| pool=20, linear v=0.5 | `run_13b4641c` | `run_1dca480b` | `run_9e1ef031` |
| pool=20, linear v=0.6 | `run_5db20152` | `run_43cb7f3b` | `run_f7cfbd24` |
| pool=20, RRF k=60 | `run_cbbb0080` | `run_118b85ee` | `run_d2bb7f2f` |

Approximate API cost for the 16 new runs: 1.67 CNY.
