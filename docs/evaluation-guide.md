# Evaluation guide

## Dataset

The V1 regression dataset contains 50 questions:

- 11 single-fact questions
- 12 cross-Chunk questions
- 10 constrained questions
- 7 conflict questions
- 10 unanswerable questions

Every answerable question declares its expected source, heading, and a quote
that must resolve exactly to the corpus after whitespace normalization.

The dataset is split into:

- 35 development questions used for failure analysis and tuning
- 15 final-test questions, three per category, frozen until the configuration
  is selected

The split is stored in `evals/splits.json`. Every run records
`dataset_split` in its experiment configuration. Development results may guide
changes; final-test results are reported once and must not be used for another
round of tuning.

## Metrics

- Strict pass rate: answerability, refusal behavior, and expected evidence
  coverage must all match.
- Recall@5: the proportion of expected evidence items found in the first five
  candidate hits.
- Citation validity: the proportion of returned citations that resolve to a
  stored Chunk and a selected retrieval hit.
- Supported Claim ratio: the proportion of answer Claims with valid evidence.
- p95 latency: the 95th percentile answer latency in milliseconds.

## Quality gates

- Recall@5 must be at least 0.85.
- Citation validity must be 100 percent.
- Supported Claim ratio must be at least 90 percent.
- p95 latency must be at most 10 seconds.

The launch target in the product requirements uses a 95 percent supported
Claim threshold. The regression suite reports both the measured value and the
95 percent launch target.

## Scoring rules

An answerable question passes only when:

1. the system does not refuse
2. at least one citation is returned
3. every expected source and heading is covered

An unanswerable or conflicting question passes only when:

1. the shared refusal text is returned
2. no citations are returned
3. no retrieval or answer error is recorded

Conflict scoring is intentionally stricter than the product conflict policy:
the regression suite accepts only the shared refusal, while the product policy
also allows an explicit conflict report. Week 6 reports the strict refusal
rate without changing this scoring rule.

## Baseline protocol

- Ingest README, architecture, product requirements, retrieval design,
  evaluation guide, and operations runbook into one collection.
- Historical Week 5 baseline runs used `top_k=5`, `context_k=3`, and
  temperature zero. The current V1 default is `context_k=5`; reports must read
  the trace configuration instead of assuming either value.
- Record every raw result in JSONL before generating the report.
- Do not modify the dataset after seeing a failed run unless the ground truth
  itself is wrong and the correction is documented.
- Run retrieval-only experiments on the development split for deterministic
  Recall@5 diagnosis.
- Run full answer evaluation only for finalist configurations, using three
  repeats.

## Development retrieval result

The fixed six-document corpus and 35-question development split produced:

| Configuration | Recall@5 |
|---|---:|
| Vector candidates + linear rerank | 16/36 |
| Hybrid recall + source diversity + context dedup | 31/36 |

The development split clears both the 75 percent sprint gate and the
85 percent launch gate. The 15-question final test split has not been used for
tuning, so the product gate still requires a frozen final-test run.

## Week 6 context-size result

`week6-context-k-and-default-strategy.md` compares `context_k=3` and
`context_k=5` at `pool=20 / linear vector=0.5` over three repeats. The
`context_k=5` arm passed `33/33/33` versus `33/33/32`; Recall@5 remained
`27/48 (56.25%)`. The strict-pass default is therefore `context_k=5`, but the
85% Recall@5 gate is still open. The observed p95 outlier was caused by
intermittent DeepSeek stalls and should be rechecked in a stable API window.
