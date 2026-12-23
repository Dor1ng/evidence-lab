# 任务 02：证据充分性门控评估（dev/test full 臂 + OOD 诊断探针 + 冻结 test 独立验证）

- 生成时间（UTC）：`2026-12-16T15:49:15.187705+00:00`（由 `--phase all --results-dir evals\results` 从最终锁定轮原始结果重算；本报告在生成器输出基础上人工补充归因、验收、局限与回退说明）
- 数据范围：dev split 35 题（answerable 24 / topic_missing 7 / conflict 4）；test split 15 题（answerable 9 / topic_missing 3 / conflict 3）；OOD 诊断探针 8 题（`evals/datasets/evidence_gate_probes.jsonl`，不属于 frozen dev/test split，用于阈值选点中的无关拦截目标与调用节省对比，不参与误拒分母）。
- 冻结配置：cross-encoder 源 `low=0.08, high=0.50`（version `dev35+ood8-ce-v1`，rerank_mode=cross_encoder）；vector 源 `low=0.50, high=0.55`（version `dev35+ood8-vector-v1`，rerank_mode=linear）。
- 边界：`score < low` 固定拒答且不调用回答模型；`low <= score < high` 灰区走现有证据约束流程；`score >= high` 照常生成；`score=None`（缺分/空库）不拒答。
- **OOD 探针参与阈值选点**（作为“无关题提前拒答率”这一选择目标，不进入误拒分母），因此 OOD 8/8、7/8 是样本内结果，不是独立 OOD 验证；**冻结测试集仅用于最终验证，未参与选点**，且 test 中没有 OOD 样本。
- **语料快照**：固定六文档、68 Chunks，`corpus_sha256=544175790591239057f25180e6d125fc483d94d5bdfc8386697c3638e3ee8c2b`；本报告所有 clean full/test/probe 臂与任务 01 的 `experiment_config` 均记录同一哈希。任务 01/02 的说明文档放在 `docs/rerank-and-gate.md`（不在六文档语料内），以保持该快照可复现；重建语料时必须使用空运行目录。

## 读入的 full 结果臂

| 臂（文件） | 划分 | 分数源 | gate | 阈值 low/high | 版本 | rerank | 题数 |
|---|---|---|---|---|---|---|---:|
| `task02-full-dev-ce-gateoff` | dev | cross_encoder | off | —/— | uncalibrated | cross_encoder | 35 |
| `task02-full-dev-ce-gateon` | dev | cross_encoder | on | 0.08/0.5 | dev35+ood8-ce-v1 | cross_encoder | 35 |
| `task02-full-dev-vector-gateoff` | dev | vector | off | —/— | uncalibrated | linear | 35 |
| `task02-full-dev-vector-gateon` | dev | vector | on | 0.5/0.55 | dev35+ood8-vector-v1 | linear | 35 |
| `task02-full-test-ce-gateoff` | test | cross_encoder | off | —/— | uncalibrated | cross_encoder | 15 |
| `task02-full-test-ce-gateon` | test | cross_encoder | on | 0.08/0.5 | dev35+ood8-ce-v1 | cross_encoder | 15 |
| `task02-full-test-vector-gateoff` | test | vector | off | —/— | uncalibrated | linear | 15 |
| `task02-full-test-vector-gateon` | test | vector | on | 0.5/0.55 | dev35+ood8-vector-v1 | linear | 15 |
| `task02-full-probes-ce-gateoff` | probes | cross_encoder | off | 0.08/0.5 | dev35+ood8-ce-v1 | cross_encoder | 8 |
| `task02-full-probes-ce-gateon` | probes | cross_encoder | on | 0.08/0.5 | dev35+ood8-ce-v1 | cross_encoder | 8 |
| `task02-full-probes-vector-gateoff` | probes | vector | off | 0.5/0.55 | dev35+ood8-vector-v1 | linear | 8 |
| `task02-full-probes-vector-gateon` | probes | vector | on | 0.5/0.55 | dev35+ood8-vector-v1 | linear | 8 |

## 关键结论

- Dev `task02-full-dev-ce-gateon` vs `task02-full-dev-ce-gateoff`：strict pass 26→26（Δ+0）；误拒 0/24（0.00%）；gate 提前拒答 5；省 5 次调用 / 5,138 tokens / ¥0.0128。
- Dev `task02-full-dev-vector-gateon` vs `task02-full-dev-vector-gateoff`：strict pass 27→27（Δ+0）；误拒 0/24（0.00%）；gate 提前拒答 3；省 3 次调用 / 3,153 tokens / ¥0.0063。
- 冻结 test `task02-full-test-ce-gateon` vs `task02-full-test-ce-gateoff`：strict pass 12→12（Δ+0）；误拒 0/9（0.00%）；gate 提前拒答 1；省 1 次调用 / 929 tokens / ¥0.0008（未参与选点）。
- 冻结 test `task02-full-test-vector-gateon` vs `task02-full-test-vector-gateoff`：strict pass 11→11（Δ+0）；误拒 0/9（0.00%）；gate 提前拒答 0；省 0 次调用 / 20 tokens / ¥0.0002（模型输出波动，未参与选点）。
- OOD 探针 `task02-full-probes-ce-gateon` vs `task02-full-probes-ce-gateoff`：拦截 8/8，省 8 次调用 / 7,671 tokens / ¥0.0162 / 平均延迟 1,555ms。
- OOD 探针 `task02-full-probes-vector-gateon` vs `task02-full-probes-vector-gateoff`：拦截 7/8，省 7 次调用 / 7,257 tokens / ¥0.0152 / 平均延迟 738ms。
- **跨轮次方差**：更早一轮 clean 重跑为 dev CE 26→26、dev vector 26→26、test CE 11→12（E45 模型自行拒答波动）、test vector 11→11；本报告采用最终语料锁定的这一轮。模型拒答/输出长度会波动，不能把 strict pass 的 ±1 题归因于 gate。
- 冻结一致性：`task02-full-test-ce-gateon` ↔ `task02-full-dev-ce-gateon`，阈值 0.08/0.5、版本 `dev35+ood8-ce-v1`，配置一致=是。
- 冻结一致性：`task02-full-test-vector-gateon` ↔ `task02-full-dev-vector-gateon`，阈值 0.5/0.55、版本 `dev35+ood8-vector-v1`，配置一致=是。

## 阈值扫描与选点（详见 `gate-scan.md`）

- 推荐：**cross_encoder 源、0 误拒候选 low=0.08 / high=0.5**（`dev35+ood8-ce-v1`）。按用户目标优先 0 误拒：在 0 误拒候选中 cross-encoder 源 OOD 拦截最多（8/8）且 topic_missing 拦截 5/7 高于 vector 源；允许 1 误拒候选在 CE 源只增加误拒 E37 而不增加 OOD 拦截，在 vector 源仅多拦 OOD08 但误拒 E25，均不选；取舍见 allow_one_false_tradeoff
- 扫描数据：dev 35 + OOD 8；选点硬约束 5%（≤1/24），目标优先 0 误拒；allow-one-false 候选仅作对比保留（CE 不增加 OOD 拦截；vector 多拦 1 条 OOD 但误拒 E25）。
- 完整扫描表、每组分数、auto 切点与冻结候选对拍：`evals/results/gate-scan.md` / `gate-scan-summary.json` / `gate-scan-<source>.json`。

### 误拒样例与边界（完整扫描保留）

- **冻结的 0 误拒候选**：CE `low=0.08 / high=0.50` 与 vector `low=0.50 / high=0.55` 在 dev 上均 0/24 误拒，误拒样例为空。最接近边界的可回答题：CE `E37=0.08175`（高于 low 0.08，进入灰区，未被拒答）；vector `E25=0.50236`（高于 low 0.50，进入灰区，未被拒答）。
- **允许 1 误拒候选（仅作对比，不选）**：
  - CE `low=0.10`：误拒 `E37=0.08175`（1/24，4.17%），OOD 仍 8/8、topic_missing 仍 5/7、调用 29/43；仅多省 1 次调用，不增加 OOD 拦截，因此不选。
  - vector `low=0.52`：误拒 `E25=0.50236`（1/24，4.17%），OOD 7/8→8/8（多拦 OOD08=0.51985）、调用 31/43；以 1 道可回答题误拒换取 1 条 OOD 拦截，不符合“目标优先 0 误拒”，因此不选。
- **边界分数**：CE `E10=0.07068` 被 low=0.08 拒答；`E37=0.08175` 未被拒答；`E13=0.11787`、`E28=0.14358`、`E35=0.21349`、`E18=0.45274` 进入灰区；`E20=0.64484` 为高分。vector `E48=0.45196`、`E46=0.47851`、`E50=0.48729` 被 low=0.50 拒答；`E25=0.50236`、`E33=0.53059`、`E37=0.54809`、`E47=0.53158`、`E10=0.53507` 进入灰区；`OOD08=0.51985` 为灰区。
- **high 的作用**：完整扫描（`gate-scan-*.json`，86 个 auto 切点/源，high=low）给出 low 的完整敏感性；冻结候选的 high 只把部分样本从“answer”改记为“gray”，不改变拒答集合、模型调用数、tokens 或成本。`after_gate` 的拒答集合在 CE low=0.08 与 auto 切点 0.0762175 上一致；vector low=0.50 与 auto 切点 0.4948272 上一致。

## Dev：gate on/off 结果对比

| 臂 | 分数源 | gate | strict pass | answerable | refusal | 误拒题 ID | 误拒率 | gate 提前拒答 | 模型调用 | tokens | 估算成本(¥) | 平均延迟 ms | p95 ms | 运行错误题 | 校验失败题 |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `task02-full-dev-ce-gateoff` | cross_encoder | off | 26/35 | 18/24 | 8/11 | — | 0/24 (0.00%) | 0 | 35 | 41096 | 0.109294 | 9361.7 | 28908.1 | 0 | 0 |
| `task02-full-dev-ce-gateon` | cross_encoder | on | 26/35 | 18/24 | 8/11 | — | 0/24 (0.00%) | 5 | 30 | 35958 | 0.096486 | 6837.1 | 8886.2 | 0 | 0 |
| `task02-full-dev-vector-gateoff` | vector | off | 27/35 | 20/24 | 7/11 | — | 0/24 (0.00%) | 0 | 35 | 38991 | 0.104718 | 1097.0 | 2205.2 | 0 | 0 |
| `task02-full-dev-vector-gateon` | vector | on | 27/35 | 20/24 | 7/11 | — | 0/24 (0.00%) | 3 | 32 | 35838 | 0.098442 | 946.8 | 1975.1 | 0 | 0 |

- 误拒率分母为 answerable 题数（dev 24）；strict pass 沿用 V1 严格规则；gate 提前拒答指 `evidence_gate.decision=refuse`。
- “误拒题 ID”按回答层统计：answerable 且最终回答为固定拒答文本（包含 gate 提前拒答、校验失败/模型拒答回退、模型自行拒答）；`gate_false_refusal_ids` 仅统计 gate refuse；JSON 的 `gate_false_matches_answer_false` 标明两者是否一致，校验失败导致的回退拒答同时会计入下面的“校验失败”。

### Dev：gate-on 相对 gate-off 的节省

| gate-on 臂 | 对照 gate-off | Δstrict pass | 误拒变化 | 提前拒答 | 省模型调用 | 省 tokens | 省成本(¥) | 省总延迟 ms | 省平均延迟 ms | p95 on/off ms |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `task02-full-dev-ce-gateon` | `task02-full-dev-ce-gateoff` | +0 | 0/0 | 5 | 5 | 5138 | 0.012808 | 88361 | 2524.6 | 8886 / 28908 |
| `task02-full-dev-vector-gateon` | `task02-full-dev-vector-gateoff` | +0 | 0/0 | 3 | 3 | 3153 | 0.006276 | 5257 | 150.2 | 1975 / 2205 |

- **Dev 延迟口径**：以上为无并行争用的 clean 重跑（旧争用轮在 `archive-run1/`；更早 clean 轮在 `archive-docs2191/`，均不用于本表）。CE `dev-ce-gateoff` 出现 3 次 API 长停顿（E02 23.2s、E23 28.9s、E25 29.0s），故 p95=28.9s；更早 clean 轮该臂 p95=8.6s、gateon=7.7s，说明 CE 的 p95 主要受 API 停顿影响，不能稳定作为 gate 的延迟收益。vector 延迟稳定（p95 2.2s→2.0s）。调用量、tokens、成本不受延迟停顿影响。
- **严格通过变化归因**：dev CE 26→26、vector 27→27，gate 未改变任何可回答题的通过/失败。CE 与 vector 的 answerable 分别为 18/24 与 20/24；topic_missing 分别为 7/7 与 6/7；conflict 均为 1/4。更早 clean 轮为 CE 26→26、vector 26→26（模型拒答波动）；当前轮次为最终语料锁定的权威结果。
- **早期拒答断言**：CE 的 5 次（E10,E46,E47,E48,E50）与 vector 的 3 次（E46,E48,E50）gate 提前拒答均满足：固定拒答文本、claims=[]、citations=[]、tokens=0、成本=0、`model_called=false`、`errors=[]`；断言违规 0，调用/tokens 不一致 0。正常提前拒答与运行错误分开计数：运行错误 0、校验失败 0、空上下文 0；其余拒答为模型自行拒答（CE：E18,E20,E42；vector：E10,E20,E42,E47）。

## OOD 诊断探针（8 题，不参与误拒分母）

| 臂 | 分数源 | gate | OOD 拦截 | 模型调用 | tokens | 成本(¥) | 平均延迟 ms | p95 ms | 回答层拒答 | 非空 citations | 运行错误 | 校验失败 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `task02-full-probes-ce-gateoff` | cross_encoder | off | 0/8 | 8 | 7671 | 0.016158 | 6315.8 | 13872.5 | 8 | 0 | 0 | 0 |
| `task02-full-probes-ce-gateon` | cross_encoder | on | 8/8 | 0 | 0 | 0.000000 | 4761.1 | 5298.8 | 8 | 0 | 0 | 0 |
| `task02-full-probes-vector-gateoff` | vector | off | 0/8 | 8 | 8135 | 0.017086 | 843.2 | 1755.7 | 8 | 0 | 0 | 0 |
| `task02-full-probes-vector-gateon` | vector | on | 7/8 | 1 | 878 | 0.001858 | 105.0 | 522.1 | 8 | 0 | 0 | 0 |

| gate-on 臂 | 对照 gate-off | OOD 拦截 on/off | 省模型调用 | 省 tokens | 省成本(¥) | 省平均延迟 ms |
|---|---|---|---:|---:|---:|---:|
| `task02-full-probes-ce-gateon` | `task02-full-probes-ce-gateoff` | 8/8 vs 0/8 | 8 | 7671 | 0.016158 | 1554.7 |
| `task02-full-probes-vector-gateon` | `task02-full-probes-vector-gateoff` | 7/8 vs 0/8 | 7 | 7257 | 0.015228 | 738.2 |

## 冻结测试集独立验证（15 题；仅验证，未参与选点）

| 臂 | 分数源 | gate | strict pass | answerable | refusal | 误拒题 ID | 误拒率 | gate 提前拒答 | 模型调用 | tokens | 成本(¥) | 平均延迟 ms | p95 ms | 运行错误题 | 校验失败题 |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `task02-full-test-ce-gateoff` | cross_encoder | off | 12/15 | 7/9 | 5/6 | — | 0/9 (0.00%) | 0 | 15 | 18318 | 0.048972 | 13405.0 | 38680.5 | 0 | 0 |
| `task02-full-test-ce-gateon` | cross_encoder | on | 12/15 | 7/9 | 5/6 | — | 0/9 (0.00%) | 1 | 14 | 17389 | 0.048170 | 7764.6 | 18810.0 | 0 | 0 |
| `task02-full-test-vector-gateoff` | vector | off | 11/15 | 6/9 | 5/6 | — | 0/9 (0.00%) | 0 | 15 | 17381 | 0.046102 | 1011.3 | 2357.0 | 0 | 0 |
| `task02-full-test-vector-gateon` | vector | on | 11/15 | 6/9 | 5/6 | — | 0/9 (0.00%) | 0 | 15 | 17361 | 0.045942 | 1027.5 | 2397.3 | 0 | 0 |

- 冻结测试集只有 9 道 answerable；不据此调参。若 gate-on 在 test 出现误拒，如实列出题号与数量，并注明未参与选点。
- `task02-full-test-ce-gateon` gate 提前拒答 ID：E19（非 answerable 题不计入误拒；误拒题 ID 见上表）。

| test gate-on 臂 | 对应 dev 臂 | 阈值 | 版本 | 配置一致 |
|---|---|---|---|---|
| `task02-full-test-ce-gateon` | `task02-full-dev-ce-gateon` | 0.08/0.5 | dev35+ood8-ce-v1 | 是 |
| `task02-full-test-vector-gateon` | `task02-full-dev-vector-gateon` | 0.5/0.55 | dev35+ood8-vector-v1 | 是 |

| gate-on 臂 | 对照 gate-off | Δstrict pass | 误拒变化 | 省模型调用 | 省 tokens | 省成本(¥) | 省平均延迟 ms |
|---|---|---:|---|---:|---:|---:|---:|
| `task02-full-test-ce-gateon` | `task02-full-test-ce-gateoff` | +0 | 0/0 | 1 | 929 | 0.000802 | 5640.4 |
| `task02-full-test-vector-gateon` | `task02-full-test-vector-gateoff` | +0 | 0/0 | 0 | 20 | 0.000160 | -16.2 |

- **冻结 test 的严格通过与方差**：最终锁定语料轮次 CE 12→12、vector 11→11，gate 未改变任何可回答题；CE gate-on 的 `E19`（unanswerable，score 0.0026）为 gate 提前拒答，不计入误拒。更早一轮 clean 重跑中 CE gate-off 为 11/15、gate-on 为 12/15，差异来自冲突题 `E45`（gate 决策 `answer`、`model_called=true`，gate-off 回答、gate-on 拒答）；该轮与最终轮合计表明 `E45`/`E42` 等冲突题的模型拒答会在轮次间波动，不能归因于 gate。vector gate-on 在 test 上 0 次拒答、0 误拒；`E19` 的 vector 分数 0.529（高于 low=0.50）落入灰区并调用模型，因此 test 上无调用节省（tokens 少 20、成本少 ¥0.00016 为模型输出波动）。
- **冻结 test 的独立验证结论**：两组冻结阈值在 test 上均为 0/9 可回答误拒；CE gate 拦截 test 的 3 道 unanswerable 中的 1 道（E19；E09=0.6267 为高分、E49=0.2478 为灰区，均走模型并自行拒答），vector gate 未拦截任何 test unanswerable（E09=0.633、E19=0.529、E49=0.563 均高于 low，其中 E19 灰区）。test 集未参与选点，上述结果只作验证，未回调阈值。
- **Test 延迟**：`test-ce-gateoff` 的 avg/p95 为 13,405/38,681ms，含 4 次 API 长停顿（E01 38.7s、E06 28.4s、E07 29.0s、E09 28.5s）；`test-ce-gateon` 为 7,765/18,810ms（含 1 次约 18s 停顿）。两者质量、调用、tokens、成本可核对，但延迟只作如实记录，不据此宣称 gate 的延迟收益。vector 的 test 延迟稳定（约 1.0s/题，p95 2.4s）。

## 正常提前拒答 vs 既有拒答 vs 校验失败 vs 运行错误

| 臂 | 正常 gate 提前拒答 | 既有拒答（非 gate） | 空上下文标记 | 校验失败题 | 运行错误题 | 提前拒答断言违规 | 调用/tokens 不一致 |
|---|---:|---:|---:|---|---|---:|---:|
| `task02-full-dev-ce-gateoff` | 0 | 8 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-dev-ce-gateon` | 5 | 3 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-dev-vector-gateoff` | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-dev-vector-gateon` | 3 | 4 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-test-ce-gateoff` | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-test-ce-gateon` | 1 | 4 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-test-vector-gateoff` | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-test-vector-gateon` | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-probes-ce-gateoff` | 0 | 8 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-probes-ce-gateon` | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-probes-vector-gateoff` | 0 | 8 | 0 | 0 | 0 | 0 | 0 |
| `task02-full-probes-vector-gateon` | 7 | 1 | 0 | 0 | 0 | 0 | 0 |

- 正常 gate 提前拒答：`evidence_gate.decision=refuse`；断言为 `model_called=false`、tokens=0、成本=0、claims/citations 为空、回答为固定拒答文本。
- 既有拒答（非 gate）：回答为固定拒答文本但不是 gate refuse（例如空上下文直接拒答、模型自行拒答、校验失败后回退拒答）。
- 校验失败：`invalid_model_response`、`invalid_citation*`、`unsupported_claim`、`missing_claims/citations` 等；运行错误：`llm_error`、`retrieval_error`、`missing_chunk`、`other_error`；`insufficient_evidence` 是空上下文正常标记，不计为错误。

## 逐题与原始文件

所有原始结果保存在 `evals/results/`（gitignored），报告中的数字均可回溯：

- 逐题决定/分数/调用/tokens/成本/延迟/错误：`evals/results/evidence-gate-eval-per-question.jsonl`
- 机器可读汇总：`evals/results/evidence-gate-eval-summary.json`
- 阈值扫描：`evals/results/gate-scan.md`、`gate-scan-summary.json`、`gate-scan-cross_encoder.json`、`gate-scan-vector.json`、`gate-records-<source>.jsonl`（完整 86 个 auto 切点/源，含每组分数、拒答/拦截 ID、估算完整性）
- Full 原始 JSONL：`evals/results/task02-full-{dev,test}-{ce,vector}-{gateoff,gateon}.jsonl`、`task02-full-probes-{ce,vector}-{gateoff,gateon}.jsonl`
- 跑批脚本：`evals/run_eval.py`、`evals/scripts/evidence_gate_eval.py`、`evals/gate_calibration.py`、`app/evidence_gate.py`
- 旧轮结果仅保存在 `tmp/evidence-lab-task01/results/archive-run1/`（早期争用轮）和 `archive-docs2191/`（语料锁定前的 clean 轮），均不参与本报告；本报告采用 `corpus_sha256=5441...` 的最终锁定轮。

## 验收核对

| 验收项 | 结果 |
|---|---|
| 保留空上下文直接拒答 | 是；`AnswerService` 先检查 `selected_hits`，为空直接返回固定拒答（error 标记 `insufficient_evidence`），不调用模型；gate 启用时额外记录 `empty_context` |
| 在 `complete` 前增加可关闭判定器 | 是；gate 位于检索后、`_resolve_llm_client().complete()` 前；`evidence_gate_enabled=false` 默认，不改变 V1 路径 |
| 优先 01 原始分；独立时原始向量相似度 | 是；auto 在 CE 实际生效时取 `rerank_raw_score`，否则取 `vector_score`；两类各自校准 |
| 禁止候选内 Min-Max 阈值 | 是；只使用逐命中原始分（CE raw / 原始 cosine），测试含“所有向量分都很低、min-max 会归一化到 1”的反例 |
| 缺分/回退沿用原流程 | 是；`skipped_missing_score` / `skipped_fallback` / `skipped_missing_threshold` 均继续调用模型；测试覆盖 |
| 低分固定拒答、灰区现有流程、高分照常 | 是；`score < low` 固定拒答；`[low,high)` 与 `>=high` 都调用同一现有证据约束流程；high 只改变 decision 记录 |
| 阈值两侧与相等边界 | 是；测试覆盖 0.399/0.4/0.599/0.6（refuse/gray/gray/answer）以及 low=high 的 calibration 语义 |
| 记录分数、阈值版本、决定、是否调用模型 | 是；`RetrievalTrace.evidence_gate` 与 `AnswerResponse.evidence_gate` 含 `score/score_source/low/high/threshold_version/decision/model_called`；成功/失败路径均透传 |
| 稳定拒答与运行错误分开 | 是；gate 拒答 `errors=[]`，不写运行错误；运行错误仅 `llm_error`/`retrieval_error`，校验失败单列；全臂运行错误 0、校验失败 0 |
| 低分 0 调用/0 tokens/空 claims/citations | 是；全臂 24 次 gate 提前拒答断言违规 0；单测另有“无 LLM key 也能拒答”用例 |
| 阈值扫描、分组、误拒上限、0 误拒优先 | 是；dev 24 answerable + 7 topic_missing + 4 conflict + 8 OOD 探针；硬上限 5%（≤1/24），目标 0；完整扫描保留；allow-one 候选保留对比 |
| dev 对比、冻结 test 独立验证 | 是；dev 四臂 clean 重跑，test 四臂冻结配置验证，test 未参与选点；OOD 四臂 full 实测 |
| 误拒率、无关拦截、调用量、成本、延迟 | 是；见 §Dev/§OOD/§冻结测试集；OOD CE 8/8、vector 7/8；成本按 settings 估算并注明非账单 |
| 默认关闭、旧默认保留 | 是；`evidence_gate_enabled=false`；`rerank_mode=linear`；旧测试全通过 |
| 未改 V1 契约/在线调用次数（任务 03 联动） | 任务 02 只在显式启用 gate 时减少调用；默认仍单次调用；任务 03 的离线语义评测不接入在线路径 |

## 结论

- **推荐配置**：`rerank_mode=cross_encoder` + `evidence_gate_enabled=true` + `evidence_gate_score_source=auto` + CE 阈值 `low=0.08 / high=0.50`（version `dev35+ood8-ce-v1`）。dev 0/24 误拒、8/8 OOD 拦截、5/7 topic_missing 拦截、5 次调用/5,138 tokens/¥0.01281 节省；冻结 test 0/9 误拒、拦截 test 的 E19（1 次调用/929 tokens/¥0.00080 节省）。
- **vector 回退配置**：`rerank_mode=linear` + `low=0.50 / high=0.55`（`dev35+ood8-vector-v1`）。dev 0/24 误拒、7/8 OOD、3/7 topic_missing、3 次调用/3,153 tokens/¥0.00628 节省；冻结 test 0/9 误拒但 0 次 gate 拒答（E19 落灰区，其余 unanswerable 分数高于 low），因此 test 上无调用节省（tokens 少 20 为模型输出波动）。适合 CE 延迟/内存不可接受时的低成本回退。
- **质量边界**：本任务只证明“低分提前拒答可省调用且 dev/test 0 误拒”；gate 不解决高分但缺答案/冲突题（CE 的 E18/E20、vector 的 E10/E20 等仍由模型判断；冲突题 0/4 被 gate 拦截）。dev 上 CE 26/35（answerable 18/24）、vector 27/35（answerable 20/24）；更早 clean 轮为 CE 26/35、vector 26/35。test 最终轮 CE/vector 均 12→12、11→11；更早 clean 轮 CE 11→12 的 +1 来自 E45 模型波动，不是 gate。
- **误拒上限达成**：冻结配置在 dev 与 test 的 answerable 误拒均为 0（上限 5% / ≤1 题）；allow-one 候选的误拒样例 E37（CE）/ E25（vector）仅作对比保留，不启用。

## 局限与未测项

- **样本小、OOD 参与选点**：dev 只有 24 道 answerable、test 只有 9 道；0 误拒不等于总体误拒率为 0，阈值存在过拟合风险。OOD 探针是人工构造的 8 条题，且其拦截率被用于阈值选点，OOD 8/8 不是独立验证；冻结 test 无 OOD 样本，未测更大规模 OOD/领域漂移。
- **单轮、单模型**：full 结果为单轮实测；`temperature=0` 仍有模型拒答/长度波动（跨轮次：dev CE gateoff 25→26 由冲突题 E42 翻转；vector 26→27；test CE gateoff 11→12 由 E45 翻转；最终锁定轮 test CE 12→12）。gate 提前拒答/误拒/模型调用次数由规则确定；strict pass 的 ±1 题不能归因于 gate。未做重复三轮的 gate 方差；未测 `deepseek-reasoner`、不同模型或不同提示词；未测 gate 对真实用户流量的影响。
- **延迟**：dev/test 四臂均为无并行争用的 clean 单轮，但 DeepSeek API 会出现 20–39s 长停顿——最终轮 dev CE gateoff 有 3 次（p95=28.9s），test CE gateoff 有 4 次（p95=38.7s）；更早 clean 轮 dev CE gateoff p95=8.6s。因此 CE 的 p95/平均延迟**不能稳定归因于 gate**，报告只如实列示；vector 延迟稳定（约 1.0s/题，p95 2.2–2.4s）。CE 本身有约 6.2s/题（CPU，任务 01 clean retrieval）与 2.27GB 峰值内存成本，若延迟/内存敏感，gate 省下的调用未必抵消 CE 开销，应结合任务 01 权衡。
- **score 定义与模式限制**：gate 分数取 `selected_hits` 的最大原始分；未比较 mean/top-2 聚合或按问题类型分库校准。CE raw 为 sigmoid 输出，vector raw 为余弦相似度，两者尺度不同，分别校准；不同 embedding/reranker 模型需要重新校准。`auto` 只对 `rerank_mode=linear` 应用 vector 阈值；`rrf`/`none` 的 `auto` 会跳过（`skipped_missing_score`，原因写明未校准），显式 `score_source=vector` 才启用但阈值未针对这些模式校准。空候选时 `effective_rerank_mode=none`、`skipped_reason=empty_candidates`，不计作 CE 生效。
- **high 阈值**：V1 中 gray 与 answer 都走同一生成流程，high 只改变 decision 标签与灰度计数，不影响调用/成本；若未来让灰区走更严格流程，需要重新定义并复测。
- **成本**：按当前 settings 的 token 单价估算（输入 ¥2/M、输出 ¥8/M），非实际账单；DeepSeek usage 为准；未计检索/嵌入/CE CPU 的电力或机器成本。
- **未做**：在线 API/服务级集成测试（`run_eval` 与 `AnswerService` 同一路径，但未起服务做端到端 HTTP 压测）；并发/超时下 gate 行为；gate 与流式输出/取消的交互；自动阈值回归监控；跨知识库校准。
- **运行错误分类**：全臂无 `llm_error`/`retrieval_error`/`missing_chunk`，因此“运行错误与正常拒答分开”的实测样本为 0；逻辑由单测覆盖（`AnswerService` LLM error、gate refusal errors=[]、校验失败等）。

## 回退说明

- **运行时回退**：设置 `EVIDENCELAB_EVIDENCE_GATE_ENABLED=false`（默认即 false）即可完全回到 V1 行为；阈值/版本字段保留但不生效，无需数据迁移、不改索引与历史 Trace。
- **切换回 vector 源**：使用 `rerank_mode=linear` + vector 阈值（0.50/0.55），不加载 Cross-Encoder；或把 `evidence_gate_score_source=vector`。
- **关闭全部新功能**：`EVIDENCELAB_RERANK_MODE=linear`（默认）+ gate off；删除 `app/evidence_gate.py`、`app/reranker.py` 及对应 tests/reports 即回到任务前工作区的 V1/hybrid 行为（`rerank_mode=linear`、来源惩罚等既有逻辑保留）。已保存的 Trace/JSONL 仅新增可选字段，旧记录读取不受影响。
- **不建议的回退**：不要通过提高 gate 阈值来“修复”误拒；如 test 出现误拒，应先下线 gate 或改用更保守阈值并重新走 dev 校准。

## 复现命令

在 `projects/evidence-lab` 下（模型/运行时路径见任务 01 报告）：

```powershell
$env:HF_HOME = 'E:\LearningForOffer\.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
# gate-on dev CE（其余臂替换 source/rerank/阈值；test 用 --split test）
..\..\venv\Scripts\python.exe evals\run_eval.py `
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

# 扫描 + 报告（读取 evals/results；不调用 DeepSeek；不覆盖 full JSONL）
# 注意：--phase all = scan + report，不含 probes-full。
..\..\venv\Scripts\python.exe evals\scripts\evidence_gate_eval.py `
  --phase all --collection eval-v1 `
  --data-dir E:\LearningForOffer\tmp\evidence-task01-fresh\runtime `
  --results-dir evals\results
```

- `--phase all` 等价于 `scan` + `report`，**不运行** `probes-full`；本次 OOD full 臂已保存在 `evals/results/task02-full-probes-*.jsonl`，probe 分数文件 `lead-gate-probes-*.jsonl` 也已保存，故可直接复现报告。
- 从空结果目录复现时依次运行：`--phase probes-full`（8 题 × 4 臂，CE gateoff 8 次 + vector gateoff 8 次 + vector gateon 1 次 DeepSeek 调用）→ `--phase scan --run-probes`（无 probe 分数时生成 `gate-probes-*.jsonl`）→ `--phase report`；或 `--phase scan --run-probes` → `--phase probes-full` → `--phase report`。
- 所有原始结果与扫描可在 `evals/results/` 复核；`gate-scan.md` 含完整 86 切点/源表与每组分数。
