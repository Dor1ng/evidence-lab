# Evaluation

## Directory layout

| Path | Purpose |
|---|---|
| `datasets/` | Regression questions, gate probes and Claim review labels |
| `scripts/` | Corpus preparation, report builders and offline experiment runners |
| `reports/` | Reviewed reports |
| `results/` | Local raw artifacts. Back up before rerunning with the same output names. |
| `run_eval.py`, `splits.json` | Stable entry point and split manifest referenced by the frozen corpus |

Run commands from `projects/evidence-lab`. The workspace cache is
`../../.cache/huggingface`. Explicit HF_HOME takes precedence.
Prepare the default `week5-v1` collection in `.runtime/week5-v1` with
`.\venv\Scripts\python.exe evals\scripts\prepare_v1_corpus.py`.
The comparison and gate scripts use `.runtime/experiments/results` for
scratch work by default. Supply the matching input files in that folder
or specify --results-dir. For a custom runtime specify --collection as well.
Historical local runs are archived under `../../archive/evidence-lab/`.
The CSV lists original workspace-relative paths and SHA-256 hashes.
Rows with duplicateOf point to identical files retained in evals/results.

Week 5 stores the V1 evaluation set and the baseline run in this directory.
Final result files are generated under `results/` and are not committed.

## Week 5 dataset

The regression questions are stored in `datasets/questions.jsonl`. Every question uses
the same fixed six-document corpus:

- `README.md`
- `docs/architecture.md`
- `docs/product-requirements.md`
- `docs/retrieval-design.md`
- `docs/evaluation-guide.md`
- `docs/operations-runbook.md`

The V1 dataset contains 50 questions:

- 11 `single_fact` questions
- 12 `cross_chunk` questions
- 10 `constrained` questions
- 7 `conflict` questions
- 10 `unanswerable` questions

The questions are split in `splits.json`:

- 35 development questions
- 15 final-test questions, three per category

The final test split is frozen. Development failures may guide retrieval and
prompt changes; final-test results are reported only for a frozen
configuration.

## Question schema

Each JSONL record contains:

- `id`: stable identifier such as `E01`
- `category`: one of `single_fact`, `cross_chunk`, `constrained`, `conflict`,
  or `unanswerable`
- `query`: user question
- `answerable`: whether the fixed corpus contains enough evidence
- `expected_behavior`: `answer` or `refuse`
- `expected_answer`: required answer or the exact refusal response
- `expected_sources`: source, heading, and supporting quote for answerable
  questions
- `conflict_sources`: conflicting source, heading, and quote pairs recorded for
  `conflict` questions
- `notes`: what the question is intended to test

Ground truth refers to source, heading, and quote rather than a current
`chunk_id`. Chunk IDs may change when chunking or retrieval strategies change.

The schema, headings, and quotes are validated by
`tests/test_eval_dataset.py`, and the six-document corpus is parsed and chunked
by `tests/test_v1_corpus.py`. These tests do not call the embedding model or an
LLM and do not measure answer quality.

## Baseline

The baseline runs the real retrieval and answer pipeline with a fixed
configuration, then stores the result in `results/`. Unit tests and regression
baselines are separate: pytest checks deterministic code behavior, while the
baseline records retrieval and answer quality for one corpus snapshot.

Run the baseline after ingesting the fixed corpus:

```powershell
.\venv\Scripts\python.exe evals\scripts\prepare_v1_corpus.py
.\venv\Scripts\python.exe evals\run_eval.py
.\venv\Scripts\python.exe -m evals.scripts.build_v1_report
```

`evals/results/baseline-v1.jsonl` is a historical raw result. The default full
run refuses to overwrite it when it already exists; pass `--force` to overwrite
it deliberately, or `--output` to write a new file. Any non-default
gate/cross-encoder/weight/threshold override gets a different default output
name so it cannot silently reuse the baseline path.

For a deterministic retrieval-only run on the development split:

```powershell
.\venv\Scripts\python.exe evals\run_eval.py `
  --split dev `
  --retrieval-only `
  --output ..\..\output\evidence-lab-sprint-baseline\retrieval-dev.jsonl
```

This mode records Recall@5 and retrieval latency without calling the answer
model. Use full mode only for repeat and end-to-end evaluation.

The runner writes one JSON object per question to
`evals/results/baseline-v1.jsonl`. The report builder scores those results and
writes the readable summary to `evals/reports/baseline-v1.md`.

Every new raw result contains an `experiment_config` snapshot. The report
builder requires that snapshot and no longer reads the current process
settings. Each run also writes an `ExperimentRun` summary into SQLite.

Configuration overrides are available without changing code:

```powershell
.\venv\Scripts\python.exe evals\run_eval.py `
  --experiment-name pool-20-rrf `
  --candidate-pool-size 20 `
  --rerank-mode rrf `
  --repeat-index 0
```

Retrieval metrics use one deterministic run. End-to-end comparisons use three
runs with repeat indices 0, 1, and 2. The contract is documented in
`docs/experiment-contract.md`.

The report records the strict pass rate, category pass rates, Recall@5,
citation validity, supported-Claim ratio, total and average cost, latency
percentiles, token usage, and every failure reason. Raw result files under
`results/` remain local; `reports/baseline-v1.md` is the reviewable summary.

The Day 6 baseline predates the E01/E40 terminology correction. It remains a
historical record; Week 6 comparisons must re-ingest the corrected corpus and
regenerate the baseline.

## Week 6 repeatability check

The first Week 6 runner check is documented in
`week6-pool-20-linear-repeatability.md`. It used a fresh `week6-v1` corpus
snapshot and ran the same `pool=20 / top_k=5 / context_k=3 / linear 0.4+0.6`
configuration twice. Both repeats returned the same selected chunks on all 50
questions and the same 31/50 strict pass count. This verifies the runner
mechanics; it does not select a new default strategy.

## Week 6 strategy sweeps

The two Day-3 sweeps are documented in
`week6-pool-and-rerank-comparison.md`. With `top_k=5` and `context_k=3` fixed,
they compare candidate pool sizes (20 / 40 / full) and rerank strategies
(linear `v=0.4` / `0.5` / `0.6` and RRF `k=60`) over three repeats each.
`pool=40` gives the best Recall@5 (30/48) but does not improve the strict pass,
and linear `v=0.5` gives the best strict pass (mean 32.67/50). The remaining
`context_k` comparison is documented below.

## Week 6 context size and default strategy

The Day-4 comparison is documented in
`week6-context-k-and-default-strategy.md`. With `pool=20` and linear
`vector=0.5`, `context_k=5` passed `33/33/33` versus `33/33/32` for
`context_k=3`; Recall@5 stayed at `27/48` for both. Citation validity and the
supported-Claim ratio were 100%. The report recommends `context_k=5` as the
strict-pass default, while explicitly recording that the 85% Recall@5 gate is
still failing and that the p95 outlier came from intermittent DeepSeek stalls.

## Week 5 Day 7 diagnosis

The Day 6 baseline left two gaps: Recall@5 was 61.70% against an 85% gate, and
four conflict questions returned a confident answer instead of refusing. A
Day 7 offline diagnosis produced the following evidence:

- The vector candidate pool (top 20) covers 43/47 expected evidence items
  (91.49%). The loss happens in reranking and top-5 truncation, not in
  candidate generation.
- Sweeping the linear rerank weight
  `w * vector + (1 - w) * lexical` over the existing pool peaks at 31/47
  (65.96%) around `w = 0.6`, versus 29/47 (61.70%) at the shipped `w = 0.4`.
  No weight reaches the 85% gate, and the gain is two evidence items.
- Reciprocal rank fusion over vector and lexical ranks does not beat the
  shipped linear rerank.
- The artifact previously named `experiment-context5.md` was not a
  `context_k=5` run. Its recorded configuration and all 50 raw records use
  `context_k=3`; every record contains exactly three `selected_hits`. It is a
  second `context_k=3` run.
- That repeat scored 32/50 strict pass versus 31/50 in the Day 6 baseline while
  changing E01/E39/E42/E45 and E04/E38/E40 in opposite directions. It is
  evidence of single-run LLM refusal variance, not evidence about
  `context_k`.
- No valid `context_k=5` comparison exists yet. It must be rerun after the
  experiment runner records the configuration used for each run.
- Conflict questions mostly fail because the model sees only one side of a
  contradiction: for E39/E42 the opposing Chunk ranks 7 after reranking, and
  for E44 it never enters the 20-candidate pool. Detecting and refusing
  conflicts needs a conflict-aware candidate set or a dedicated conflict
  guard; both are outside Week 5 scope.
- Conflict metrics are refusal-only. An explicit conflict report is not
  counted as a pass here even though the product conflict policy permits it.
- The E01/E40 terminology conflict was corrected on 2026-10-12. The corpus now
  defines the pre-rerank candidate pool, the returned reranked hit limit, and
  the answer context limit separately. E01 uses the corrected three-level
  question, and E40 is reclassified from `conflict` to `single_fact` because
  the underlying document contradiction no longer exists. The dataset now has
  11 single_fact and 7 conflict questions.

Conclusion: the shipped `context_k=3` baseline stands as the Week 5 record.
Improving Recall@5 and conflict handling is the first Week 6 strategy
experiment, using the experiment console and a larger candidate set.

`reports/baseline-v1.md` is the Day 6 snapshot. The Day 7 documentation updates change
the source corpus, so the next strategy run must re-ingest the corpus before
comparing configurations.

## Claim semantic support evaluation (task 03)

This is an **offline** evaluation. It does not change the V1 online contract
or the online call count; see `docs/claim-contract.md` (offline section) and
`claim-semantic-evaluation.md` for the reviewable report.

Inputs and outputs:

- Review set: `claim-support-review.jsonl` (39 Claims item-reviewed by the
  executing AI agent, **not** independently human-annotated: 13 `supported`,
  13 `contradicted`, 13 `insufficient`; evidence quotes are verbatim full
  Chunks from the distributed-systems corpus and the Week 5 six-document
  corpus). The JSONL field `label_source="manual_review"` is a legacy field
  label meaning item-by-item review, not human annotation; there is no second
  human annotator or IAA.
- Offline module: `app/claim_semantics.py`.
- Runner: `evals/scripts/claim_semantic_eval.py`.
- Raw results: `evals/results/claim-semantic-eval.jsonl`,
  `evals/results/baseline-claim-audit.jsonl`, and
  `evals/results/claim-semantic-eval-summary.json` (gitignored).
- Report: `claim-semantic-evaluation.md`.

Run the full offline evaluation (local Chinese NLI + restricted DeepSeek
judge; judge hard-capped at 60 calls / CNY 0.5):

```powershell
$env:HF_HOME = 'E:\LearningForOffer\.cache\huggingface'
.\venv\Scripts\python.exe evals\scripts\claim_semantic_eval.py
```

The local model is `IDEA-CCNL/Erlangshen-Roberta-110M-NLI` (cached under
`HF_HOME`; download once with `huggingface_hub.snapshot_download` if the cache
is empty). The runner validates the review set against the current
loader+chunker output before making any call.

Deterministic, no-model/no-API body-omission audit plus review-set validation:

```powershell
.\venv\Scripts\python.exe evals\scripts\claim_semantic_eval.py --skip-nli --skip-judge
```

Local NLI only (no DeepSeek calls):

```powershell
$env:HF_HOME = 'E:\LearningForOffer\.cache\huggingface'
.\venv\Scripts\python.exe evals\scripts\claim_semantic_eval.py --skip-judge
```

Tests (offline; fake NLI scorer and fake judge client; the real local NLI
smoke test is skipped unless `EVIDENCELAB_RUN_SLOW=1`):

```powershell
.\venv\Scripts\python.exe -m pytest tests\test_claim_semantics.py
$env:EVIDENCELAB_RUN_SLOW = '1'
.\venv\Scripts\python.exe -m pytest tests\test_claim_semantics.py -k real_erlangshen
```

The restricted judge needs the configured `EVIDENCELAB_LLM_API_KEY` in `.env`
(read through `app.config.get_settings()`); the runner never prints or stores
the key. If the model or API is unavailable, the affected judgements are
recorded as failed/undecided (not folded into the three labels).

## Reranking and evidence gate evaluations (tasks 01/02)

Task 01 report: `rerank-comparison.md`. Task 02 report:
`evidence-gate-calibration.md`. Both keep the V1 defaults (`rerank_mode=linear`
and `evidence_gate_enabled=false`) and store raw outputs under
`evals/results/` (gitignored).

Task 01 (dev retrieval-only, fixed pool 20 / top_k 5 / context_k 5):

```powershell
$env:HF_HOME = 'E:\LearningForOffer\.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
# Use a fresh empty directory; the six docs produce the 68-Chunk snapshot.
.\venv\Scripts\python.exe evals\scripts\prepare_v1_corpus.py `
  --collection eval-v1 --data-dir E:\LearningForOffer\tmp\evidence-task01-fresh\runtime
.\venv\Scripts\python.exe evals\run_eval.py `
  --data-dir E:\LearningForOffer\tmp\evidence-task01-fresh\runtime `
  --collection eval-v1 --split dev --retrieval-only `
  --context-k 5 --candidate-pool-size 20 `
  --rerank-mode cross_encoder --rerank-model BAAI/bge-reranker-base `
  --rerank-local-files-only --rerank-device cpu --rerank-batch-size 16 `
  --repeat-index 0 --output evals\results\task01-dev-cross-encoder.jsonl
.\venv\Scripts\python.exe evals\scripts\compare_rerank.py `
  --results-dir evals\results `
  --data-dir E:\LearningForOffer\tmp\evidence-task01-fresh\runtime `
  --collection eval-v1 --measure-memory
```

Task 02 (dev + OOD probes used for threshold selection; the frozen test split is
used only for final validation):

```powershell
# Full gate-off / gate-on runs (CE and vector score sources); outputs are
# task02-full-{dev,test}-{ce,vector}-{gateoff,gateon}.jsonl.
.\venv\Scripts\python.exe evals\run_eval.py `
  --data-dir E:\LearningForOffer\tmp\evidence-task01-fresh\runtime `
  --collection eval-v1 --split dev --context-k 5 --candidate-pool-size 20 `
  --rerank-mode cross_encoder --rerank-model BAAI/bge-reranker-base `
  --rerank-local-files-only --rerank-device cpu --rerank-batch-size 16 `
  --evidence-gate --evidence-gate-score-source auto `
  --evidence-gate-cross-encoder-low-threshold 0.08 `
  --evidence-gate-cross-encoder-high-threshold 0.50 `
  --evidence-gate-threshold-version dev35+ood8-ce-v1 `
  --experiment-name task02-full-dev-ce-gateon `
  --output evals\results\task02-full-dev-ce-gateon.jsonl

# Threshold scan and report reader. `--phase all` means scan + report and
# does NOT run probes-full. The OOD full arms and probe score files are kept
# in evals/results; from an empty results directory run --phase probes-full
# first (8 probes x 4 arms, DeepSeek calls), then --phase scan --run-probes.
.\venv\Scripts\python.exe evals\scripts\evidence_gate_eval.py `
  --phase all --collection eval-v1 `
  --data-dir E:\LearningForOffer\tmp\evidence-task01-fresh\runtime `
  --results-dir evals\results
```

The evaluation corpus is frozen at the 68-Chunk snapshot whose six-document
hash is `544175790591239057f25180e6d125fc483d94d5bdfc8386697c3638e3ee8c2b`.
Task 01/02 notes live in `docs/rerank-and-gate.md` (outside the six-document
corpus) so the snapshot hash stays stable. Re-ingest into an **empty** runtime
directory before a clean reproduction; the task 01 raw configs and task 02
full/probe configs record this same hash.


`evals/scripts/compare_rerank.py` and `evals/scripts/evidence_gate_eval.py` are also importable
helpers: they read existing JSONL, validate experiment configs, and never treat
fallback samples or unmeasured values as cross-encoder successes.

`evals/run_eval.py` no longer lets non-default configurations silently reuse
the historical `baseline-v1.jsonl` path: any gate/cross-encoder/weight/threshold
override gets a strategy-specific default name, and overwriting an existing
`baseline-v1.jsonl` requires `--force` (or an explicit `--output`).

## Task 04-06 artifacts (2026-12-17)

Reports (reviewed, Chinese):

- `reports/task04-bm25-performance.md` - FTS5/BM25 collection index, quality/benchmark, migration and gate compatibility.
- `reports/task05-knowledge-management.md` - document lifecycle/versioning, KB management, PDF/DOCX, import jobs, Web UI.
- `reports/task06-concurrency-performance.md` - bounded runtime, cache/single-flight, async LLM/SSE, load tests.
- `reports/task04-06-delivery.md` - final delivery summary: status, files, schema/API/config, before/after architecture, metrics, tests, migration/rollback, limits, interview Q&A.
- `reports/evidence-gate-calibration.md` - task 02 gate calibration (re-evaluated for FTS in `results/task04/gate/`).

Raw outputs:

- `results/task04/quality/` - dev quality arms (`legacy-*`, `fts-*`; 35 dev questions/36 expected evidences).
- `results/task04/gate/` - FTS test retrieval + OOD probes + score-only threshold scan.
- `results/task04/benchmark/` - synthetic 1k/10k/100k build/query benchmark (synthetic labels, not the frozen corpus).
- `results/task05/` - lifecycle/import/browser evidence and migration verification snapshots.
- `results/task06/loadtest/` - before/after concurrency raw JSON and summaries.

Commands (run from `projects/evidence-lab`; set `HF_HOME=E:\LearningForOffer\.cache\huggingface` and `HF_HUB_OFFLINE=1` for offline embedding/CE runs):

```powershell
# FTS5 mapping migration (inventory / backup / apply / verify / rollback)
.\venv\Scripts\python.exe scripts\migrate_collections.py --inventory
.\venv\Scripts\python.exe scripts\migrate_collections.py --apply --backup-dir .runtime\backups\task04
.\venv\Scripts\python.exe scripts\migrate_collections.py --verify
.\venv\Scripts\python.exe scripts\migrate_collections.py --rollback

# 操作员恢复历史文档版本（默认 dry-run，加 --apply 才切换；两版记录保留）
.\venv\Scripts\python.exe scripts\restore_document_version.py --collection default --document-id <document_id>

# Quality arms against the frozen dev split (coverage default vs pure BM25 analysis)
.\venv\Scripts\python.exe evals\run_eval.py --split dev --data-dir .runtime\week5-v1 --collection week5-v1 `
  --retrieval-index-mode fts --rerank-mode linear --experiment-name fts-linear-coverage `
  --output evals\results\task04\quality\fts-linear-coverage.jsonl

# Score-only gate recalibration (no LLM calls; FTS probes are read from the migrated runtime)
.\venv\Scripts\python.exe evals\scripts\evidence_gate_eval.py --phase scan `
  --results-dir evals\results\task04\gate --data-dir .runtime\week5-v1 --collection week5-v1 `
  --dev-vector-jsonl evals\results\task04\quality\fts-linear-coverage.jsonl `
  --dev-cross_encoder-jsonl evals\results\task04\quality\fts-ce.jsonl --run-probes

# Benchmark and load test
.\venv\Scripts\python.exe evals\scripts\task04_benchmark.py --run    # 合成 1k/10k/100k + 真实 dev 质量汇总
.\venv\Scripts\python.exe evals\scripts\task04_benchmark.py --quality-only
.\venv\Scripts\python.exe evals\scripts\task06_loadtest.py --list   # 查看固定计划
.\venv\Scripts\python.exe evals\scripts\task06_loadtest.py --smoke  # 快速自检
.\venv\Scripts\python.exe evals\scripts\task06_loadtest.py --run    # 完整 before/after 矩阵（会等待其它重任务结束）

# Focused task 04-06 tests (full suite: pytest -q)
.\venv\Scripts\python.exe -m pytest tests\test_collection_index.py tests\test_lifecycle.py `
  tests\test_import_jobs.py tests\test_loader_formats.py tests\test_api_knowledge.py `
  tests\test_runtime_streaming.py tests\test_embedding_cache.py tests\test_concurrency_limits.py `
  tests\test_sqlite_concurrency.py tests\test_task06_loadtest.py tests\test_web_ui.py -q
```

New configuration variables are documented in `.env.example`
(`EVIDENCELAB_RETRIEVAL_INDEX_MODE`, `FTS_*`, `MAX_UPLOAD_BYTES`, `PDF_MAX_PAGES`,
`IMPORT_JOB_WORKERS`, `REQUEST_*`, `EMBEDDING_CACHE_*`, `LLM_ASYNC_*`, `SSE_*`).
Architecture, data model, API and rollback notes: `docs/collection-lifecycle-and-runtime.md`.
The six-document corpus and its hash are unchanged; task 04-06 notes live outside
the frozen documents.
