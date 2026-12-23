# 任务 01｜Cross-Encoder 重排对比报告（dev 检索实验）

- 生成日期：2026-12-16
- 范围：任务 01“增加可切换的 Cross-Encoder 重排”；retrieval-only，不调用回答模型。
- 数据集：`evals/datasets/questions.jsonl`，`dev` split = 35 题；其中 24 题有 `expected_sources`，共 36 条期望证据。`conflict` / `unanswerable` 无期望证据，不计入 IR 指标。
- 固定配置：`candidate_pool_size=20`、`top_k=5`、`context_k=5`、`k=5`、collection=`eval-v1`、固定六文档评测快照（68 Chunks；`corpus_sha256=544175790591239057f25180e6d125fc483d94d5bdfc8386697c3638e3ee8c2b`）。任务 01/02 的说明单独放在 `docs/rerank-and-gate.md`，不进入六文档语料，以免改变快照哈希。
- 默认行为未变：`rerank_mode` 默认仍为 `linear`；`rrf` 保留；新策略仅在显式配置时启用。

## 1. 策略与模型

| 策略 | 配置 | 说明 |
|---|---|---|
| `vector_only` | `rerank_mode=none`, `lexical_recall_enabled=false` | 纯向量召回与排序，不应用来源惩罚 |
| `hybrid_merge` | `rerank_mode=none`, `lexical_recall_enabled=true` | 向量 + 词法候选按合并分排序，不应用来源惩罚 |
| `hybrid_linear` | `rerank_mode=linear` | 既有 V1 线性重排（0.5/0.5）+ 来源惩罚 |
| `hybrid_cross_encoder` | `rerank_mode=cross_encoder` | 同一固定候选池上，用原问题与候选 Chunk 原文做 Cross-Encoder 重排 + 来源惩罚 |

Cross-Encoder 实际运行参数（记录于 `trace.config.rerank_scorer` 与 `trace.rerank`）：

- 模型：`BAAI/bge-reranker-base`
- 解析后的模型版本：`2cfc18c9415c912f9d8155881c133215df768a70`（请求 revision `main`）
- 截断长度 `max_length`：512
- 批大小：16
- 设备：CPU（`auto` 在本机解析为 `cpu`；torch 为 CPU 构建）
- 输出：模型直接输出（未做候选内 Min-Max）；逐候选 raw score 存于 `selected_hits[].metadata.rerank_raw_score` 与 `trace.rerank.raw_scores`
- 缓存：key 为 `model + revision + max_length + batch_size + device + local_files_only`；`revision` 是缓存使用的模型版本（默认 `main`），解析到的 commit 记录在 metadata。相同 revision 下上游快照更新不会使进程内缓存失效，需要变更 revision 或重启进程；`tests/test_reranker.py` 验证了 revision/推理参数变化时重建实例。

## 2. 相关性标签与指标口径

- 相关性标签沿用既有 `expected_sources`：一条命中与某条期望证据的 `source` 相同或 basename 相同，且期望 `heading` 各段按顺序出现在 `heading_path` 中（忽略空白、大小写、反引号），即认为命中该证据；与 `evals/scripts/build_v1_report.py::retrieval_evidence_is_covered` 等价。`expected_sources[].quote` 不参与该 IR 标签，只用于题集构建与核对。
- **Recall@5**：top-5 覆盖的期望证据条目数 / 期望证据条目总数（分母 36）。
- **MRR@5**：一条命中覆盖任意一条期望证据即视为相关；取首个相关命中的 `1/rank`，对 24 道有期望证据的题取平均；无相关命中记 0。
- **nDCG@5**：二元“首次覆盖”相关——一条命中首次覆盖至少一条此前未覆盖的期望证据时 gain=1，否则 gain=0；`DCG = Σ rel_i / log2(i+1)`，`IDCG` 为 `min(期望证据条目数, 5)` 个相关位置；对 24 题取平均。该规则保证 `0 ≤ nDCG ≤ 1`，且与 `build_v1_report` 的条目覆盖口径一致。
- **p95**：`result.latency_ms`（检索 trace 墙钟耗时，retrieval-only）的 nearest-rank p95，与 `build_v1_report.percentile` 一致。Cross-Encoder 首题包含模型加载，另列不含首题的 p95。
- **峰值内存**：每个策略在独立子进程中运行 `run_eval`，用 Windows psapi `PeakWorkingSetSize` 取进程生命周期峰值（含解释器、嵌入模型、Chroma 与 Cross-Encoder 模型）；不能把不同策略的进程峰值直接当作 Python 对象大小比较。
- `selected_hits` 与 `after_context_selection` 受上下文去重影响；`candidate_hits` 与 `after_source_penalty` 的 top-5 一致。本数据集上 `selected_hits` 与 `candidate_hits` 指标相同。

## 3. 结果（dev，固定池 20 / top-5）

### 3.1 主表：candidate_hits

| 策略 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) | p95 不含首题 (ms) | 峰值内存 (MB) | fallback | CE 生效题数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vector_only` | 41.67% (15/36) | 0.3646 | 0.3465 | 39.8 | 49.7 | 46.9 | 597.7 | 0 | 0 |
| `hybrid_merge` | 69.44% (25/36) | 0.6194 | 0.5845 | 67.2 | 84.5 | 84.5 | 598.9 | 0 | 0 |
| `hybrid_linear` | 86.11% (31/36) | 0.6403 | 0.6122 | 64.5 | 72.7 | 72.7 | 598.7 | 0 | 0 |
| `hybrid_cross_encoder` | 83.33% (30/36) | 0.8333 | 0.7185 | 5714.9 | 8517.8 | 7779.0 | 2273.8 | 0 | 35 |

- 相比 `hybrid_linear`：`hybrid_merge` 的 Recall −16.67pp、MRR −0.0208、nDCG −0.0277；`vector_only` 的 Recall −44.44pp、MRR −0.2757、nDCG −0.2657。
- 相比 `hybrid_linear`：`hybrid_cross_encoder` **Recall −2.78pp**（少覆盖 1 条期望证据）、**MRR +0.1931**、**nDCG +0.1063**。CE 把正确证据排得更靠前，但 top-5 覆盖略少。
- `selected_hits` / `after_context_selection` 的指标与上表完全一致（35 题上下文去重未改变 top-5 集合）。完整数值见 `compare-rerank-summary.json`。

### 3.2 分别记录重排、来源惩罚与上下文选择后的排名（top-5）

| 策略 | 阶段 | Recall@5 | MRR@5 | nDCG@5 |
|---|---|---:|---:|---:|
| `vector_only` | `after_merge` / `after_rerank` / `after_source_penalty` / `after_context_selection` | 41.67% | 0.3646 | 0.3465 |
| `hybrid_merge` | 四阶段相同 | 69.44% | 0.6194 | 0.5845 |
| `hybrid_linear` | `after_merge` | 69.44% | 0.6194 | 0.5845 |
| `hybrid_linear` | `after_rerank` | 80.56% | 0.6354 | 0.6070 |
| `hybrid_linear` | `after_source_penalty` | 86.11% | 0.6403 | 0.6122 |
| `hybrid_linear` | `after_context_selection` | 86.11% | 0.6403 | 0.6122 |
| `hybrid_cross_encoder` | `after_merge` | 69.44% | 0.6194 | 0.5845 |
| `hybrid_cross_encoder` | `after_rerank` | 83.33% | 0.8194 | 0.7118 |
| `hybrid_cross_encoder` | `after_source_penalty` | 83.33% | 0.8333 | 0.7185 |
| `hybrid_cross_encoder` | `after_context_selection` | 83.33% | 0.8333 | 0.7185 |

阶段内 top-5 序列变化（相对上一阶段，35 题）：`hybrid_linear` 为 31（merge→rerank）/ 23（rerank→source penalty）/ 0（penalty→context）；`hybrid_cross_encoder` 为 35 / 33 / 0。top-5 集合变化：linear 为 21 / 13 / 0；CE 为 33 / 30 / 0。来源惩罚在 CE 上改变了 33/35 题的序列、30/35 题的 top-5 集合，并把 nDCG 从 0.7118 提到 0.7185。

### 3.3 固定候选集上 linear vs Cross-Encoder

两组检索使用同一向量/词法召回配置，Cross-Encoder 只作用于已截断的 20 个候选，不改变候选池：

| 阶段 | 候选/排名是否一致 | linear vs CE 差异题数（35 题） |
|---|---|---:|
| `after_merge`（固定候选池与合并序） | 完全一致 | 序列 0；top-5 集合 0 |
| `after_rerank` | 同池，重排后不同 | top-5 序列 35；top-5 集合 34 |
| `after_source_penalty` | 同池，来源惩罚后不同 | top-5 序列 35；top-5 集合 35 |
| `after_context_selection` | 同池，最终上下文不同 | top-5 序列 35；top-5 集合 35 |

期望证据覆盖差异：

- `hybrid_linear`：31/36；未覆盖 `E05`(1/2)、`E15`(0/1)、`E28`(0/2)、`E37`(1/2)。
- `hybrid_cross_encoder`：30/36；未覆盖 `E05`(1/2)、`E12`(1/2)、`E13`(1/2)、`E15`(0/1)、`E28`(1/2)、`E37`(1/2)。
- CE 相对 linear **失去** `E12`、`E13` 各 1 条期望证据，**获得** `E28` 的 1 条；净 −1 条。但因为 CE 把已有证据排到更前，MRR/nDCG 明显上升。

逐题阶段排名与 top-5 变化见 `evals/results/compare-rerank-per-question.jsonl`。

## 4. Fallback、空候选与模型不可用

- dev 四策略实际运行：**fallback 0/35**，`effective_rerank_mode=cross_encoder` 35/35，无运行错误。
- 回退行为由测试覆盖：
  - 假评分器抛错：`effective_rerank_mode=linear`、`rerank_fallback=true`、`retriever=hybrid-linear`，候选排序/分数与纯 `linear` 基线一致；`rerank_scorer.loaded=false`；回退样本不计为 CE 成功运行。
  - 真实加载失败（不存在的本地模型名 + `local_files_only=true` + `rerank_fallback=linear`）：同样回退并标记；`rerank_fallback=error` 时抛错并持久化 `retrieval_error`。
  - 空候选：不加载评分器、不调用模型，阶段排名为空，`skipped_reason=empty_candidates`。
- 回退样本在 `compare_rerank.py` 中单独统计；若出现回退，`metrics_excluding_fallback` 给出排除后的指标，报告不会把回退样本算成新模型成功运行。

## 5. 验收核对

| 验收项 | 结果 |
|---|---|
| 固定假评分器验证排序、并列、空候选、回退 | `tests/test_rerank_strategy.py`、`tests/test_reranker.py`：排序/raw score、并列 tie-break、空候选不加载、假评分器回退、真实加载失败回退、error 模式、来源惩罚阶段、候选池固定、原问题输入 |
| 四种策略固定池 20 / top-5 对比 | 本报告 §3；主表、阶段表、逐题明细均落盘 |
| Recall@5、MRR@5、nDCG@5、p95、峰值内存 | 本报告 §3.1；标签定义见 §2 |
| 模型版本、截断长度、批大小、设备、原始分数 | 记录于 trace 的 `rerank_scorer`、`rerank.raw_scores`、每命中 `rerank_raw_score`；本报告 §1 |
| 按模型版本缓存实例 | 缓存 key 含 `model` 与 `revision`（版本）及推理参数；`tests/test_reranker.py`：同 key 复用；revision/batch/max_length 变化重建；resolved commit 记录在 metadata |
| 保留 linear 与 rrf；默认不变 | 默认 `rerank_mode=linear`；既有 linear/rrf 测试全部通过 |
| 回退样本不算新模型成功 | `effective_rerank_mode=linear` + `rerank_fallback=true`；dev fallback=0 |
| 记录重排、来源惩罚、上下文选择后的排名 | `ranking_stages` 四阶段 + `linear_reference`；逐命中 `rerank_rank` / `source_penalty_rank` / `linear_rank` |

## 6. 复现命令

在 `projects/evidence-lab` 下执行（PowerShell）：

```powershell
# 模型已缓存在 E:\LearningForOffer\.cache\huggingface；若为空先下载：
$env:HF_HOME = 'E:\LearningForOffer\.cache\huggingface'
..\..\venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-base', allow_patterns=['*.json','*.safetensors','*.model','*.txt'])"
$env:HF_HUB_OFFLINE = '1'

# 固定语料隔离运行时（必须用空目录；不要写历史 .runtime 或 data/）
# 用当前六文档重建会得到同一 68-Chunk / hash 5441... 的快照。
..\..\venv\Scripts\python.exe evals\scripts\prepare_v1_corpus.py `
  --collection eval-v1 --data-dir E:\LearningForOffer\tmp\evidence-task01-fresh\runtime

# 四策略 retrieval-only（此处以 CE 为例；其余三条替换 rerank-mode / no-lexical-recall）
..\..\venv\Scripts\python.exe evals\run_eval.py `
  --data-dir E:\LearningForOffer\tmp\evidence-task01-fresh\runtime `
  --collection eval-v1 --split dev --retrieval-only `
  --context-k 5 --candidate-pool-size 20 `
  --rerank-mode cross_encoder --rerank-model BAAI/bge-reranker-base `
  --rerank-local-files-only --rerank-device cpu --rerank-batch-size 16 `
  --repeat-index 0 --experiment-name task01-dev-cross-encoder `
  --output evals\results\task01-dev-cross-encoder.jsonl

# 读取既有结果 + 独立子进程测峰值内存，生成汇总/报告
..\..\venv\Scripts\python.exe evals\scripts\compare_rerank.py `
  --results-dir evals\results --output-dir E:\LearningForOffer\tmp\evidence-task01-fresh\results `
  --data-dir E:\LearningForOffer\tmp\evidence-task01-fresh\runtime --collection eval-v1 `
  --measure-memory
```

说明：本报告的主表/延迟取 `evals/results/task01-dev-*.jsonl`（同一轮、无并发争用）；峰值内存取独立子进程测量（`evals/results/compare-rerank-memory*.json/meta.json`）。CE 内存测量与任务 02 full 跑批有部分时间重叠，内存峰值受影响较小；延迟/指标未使用争用期间的内存子进程结果。

## 7. 产物与原始结果

- 逐策略原始 retrieval-only 结果：`evals/results/task01-dev-{vector-only,hybrid-merge,linear,cross-encoder}.jsonl`
- 汇总：`evals/results/compare-rerank-summary.json`
- 逐题 IR / 阶段 / 延迟 / fallback：`evals/results/compare-rerank-per-question.jsonl`
- 峰值内存：`evals/results/compare-rerank-memory.json`、`compare-rerank-memory-*.meta.json`
- 分析脚本：`evals/run_eval.py`、`evals/scripts/compare_rerank.py`、`evals/retrieval_metrics.py`
- 提交报告：`evals/reports/rerank-comparison.md`

## 8. 局限与未测项

- 本对比是 retrieval-only，不调用回答模型，因此不报告 strict pass；CE 对答案质量的影响由任务 02 的 full 实验补充（gateoff 臂）。
- 单轮 CPU 运行；延迟为无并行争用的 clean 重跑（旧争用轮在 `tmp/evidence-lab-task01/results/archive-task01/`），但仍受机器负载影响。CE 首题含模型加载（12.7s），p95 同时给出“不含首题”值；未测 GPU、ONNX、其他 Cross-Encoder 模型或不同 `max_length/batch_size` 的敏感性。
- nDCG 采用二元首次覆盖相关，而非 graded relevance；标签不含 `quote` 精确匹配，沿用既有 source+heading 口径。
- 峰值内存为进程生命周期 working set，包含解释器和嵌入模型；不是模型参数内存的精确拆分。
- dev 未发生真实 fallback；fallback 通过假评分器与真实缺失模型单测验证，未做整轮 dev fallback 跑批。
- 本轮发现 CE 在 `E12/E13/E28` 上改变了证据覆盖；其与回答质量的关系未在检索实验中判断，需结合 full 结果与任务 11 口径复核。
- `linear`/`rrf` 的 tie-break 沿用任务前工作区 hybrid 代码的 `(-score, -vector, -lexical, chunk_id)` 规则（`_diversify_by_source` 未改）；git HEAD 的 Week 4 代码尚无 hybrid/来源惩罚，因此“保留原行为”指相对交接时的工作区基线，而不是相对 HEAD；现有 linear/rrf 测试全部通过，但未补三轮重复的 tie 回归。
- 测试集（`test` split）不参与本报告的策略选择；任务 02 的冻结测试集只用于任务 02 配置的独立验证。

## 9. 回退说明

- 无需数据迁移或索引重建。保持默认 `EVIDENCELAB_RERANK_MODE=linear` 即可完全回到 V1 行为；`rrf` 同样可用。
- 关闭 Cross-Encoder：不设置 `rerank_model` 等配置或改回 `linear`；模型缓存/临时文件在 `.cache/huggingface`，不进入仓库。
- 仅回退任务 01 改动：移除 `app/reranker.py`、`tests/test_rerank*.py`、task 01 报告；还原 `config.py`/`models.py`/`retrieval.py`/`run_eval.py` 中新增字段。由于默认值未变，现有数据、Trace 与历史报告不受影响。
