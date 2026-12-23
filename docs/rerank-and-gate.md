# Optional reranking and evidence gate (tasks 01/02)

This document is **not part of the frozen six-document evaluation corpus**
(`README.md`, `docs/architecture.md`, `docs/product-requirements.md`,
`docs/retrieval-design.md`, `docs/evaluation-guide.md`,
`docs/operations-runbook.md`). Keeping these optional task notes outside that
corpus preserves the 68-Chunk evaluation snapshot used by tasks 01/02/03, whose
canonical hash is
`544175790591239057f25180e6d125fc483d94d5bdfc8386697c3638e3ee8c2b`.

Both features are off by default; the V1 retrieval/answer defaults are
unchanged.

## Cross-encoder reranking (task 01)

`rerank_mode` additionally accepts `none` (merge only, used for vector-only and
hybrid-merge comparisons) and `cross_encoder` (a cross-encoder scores the
original query against every Chunk in the fixed candidate pool). `linear` and
`rrf` are preserved. Cross-encoder configuration, model caching by
model/revision/inference settings, per-hit raw scores, fallback metadata, and
stage-by-stage rankings are recorded in the trace. A model or scoring failure
falls back to `linear` when `rerank_fallback=linear` and is marked as a
fallback, never as a successful cross-encoder run.

The trace records:

- the requested and effective mode, fallback flag and reason;
- model id, resolved model commit, truncation length, batch size, device, and
  the raw per-candidate scores;
- `after_merge`, `after_rerank`, `after_source_penalty`, and
  `after_context_selection` rankings, plus a `linear_reference` ranking;
- per-hit `rerank_raw_score`, `rerank_rank`, `source_penalty_rank`, and
  `linear_rank`.

Configuration is documented in `.env.example` (`rerank_model`,
`rerank_model_revision`, `rerank_max_length`, `rerank_batch_size`,
`rerank_device`, `rerank_local_files_only`, `rerank_fallback`). See
`evals/reports/rerank-comparison.md` for the fixed-pool comparison and fallback tests.

## Evidence sufficiency gate (task 02)

When `evidence_gate_enabled=true`, the answer service evaluates the selected
evidence before calling the answer model:

- `score < low`: return the fixed refusal without calling the model (0 tokens,
  no Claims, no citations);
- `low <= score < high`: grey zone, handed to the existing evidence-constrained
  answer flow;
- `score >= high`: proceed normally;
- missing raw score, reranker fallback, missing/invalid thresholds, an
  unsupported auto score source, or an empty context: keep the original flow.

The score is the maximum raw score over the selected hits: the cross-encoder's
raw output when that reranker actually ran, otherwise raw vector similarity for
the `linear` profile. It is never a candidate-set min-max score. The `linear`
profile was calibrated on `rerank_mode=linear`; `auto` therefore does not apply
it to `rrf`/`none` (use an explicit `score_source=vector` only if you accept
that the threshold was not calibrated for those modes). Thresholds are selected
per score source on the development split plus out-of-domain diagnostic probes
with a false-refusal cap, and the frozen test split is used only for final
validation. OOD probes participate in threshold selection as the irrelevant
interception target, but never enter the false-refusal denominator; they are
not an independent OOD validation set.

Every gate decision records its score, source, low/high thresholds, threshold
version, decision, and whether the answer model was called. A normal gate
refusal is not a runtime error. See `evals/reports/evidence-gate-calibration.md` and
`evals/README.md`.
