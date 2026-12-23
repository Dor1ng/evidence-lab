# EvidenceLab 任务 03｜Claim 语义支持度离线评测报告

- 日期：2026-12-16
- 范围：**离线语义评测**（Chinese NLI + 受限 DeepSeek 裁判 + 正文遗漏抽检）
- 状态：完成；**不改变 V1 在线契约与在线调用次数**
- 复核集：`evals/datasets/claim-support-review.jsonl`（39 条，**AI agent 逐条复核，非独立人类标注**；sha256 `838b026dca152ac73b707e2a6afc0fd3f676c3f335165ccb1e189b67f04b5942`）
- 报告：本文件；原始结果：`evals/results/claim-semantic-eval.jsonl`、`evals/results/baseline-claim-audit.jsonl`、`evals/results/claim-semantic-eval-summary.json`（gitignored）
- 说明：本机跑批时子进程对 `projects/evidence-lab` 下目录的写入被 Windows 权限拒绝，原始结果先写到 `E:\LearningForOffer\tmp\claim-eval\results\`，随后由 lead 复制到 `evals/results/`；两处内容一致，sha256 见 §10.3。

> 一句话结论：在本复核集上，受限裁判 39/39 全对（宏平均 F1 = 1.0000），中文 NLI 仅 20/39（宏平均 F1 = 0.5139）且错误不是阈值可调的；两者均无未判定。V1 结构检查确实会放行“原文 5 节点容忍 2 个故障、回答写成 3 个故障”（CS01）和“标记集合一致但正文遗漏 Claim”的构造样例；离线语义/正文覆盖审计能检出这两类缺口。绑定证据语义评测无法发现未绑定的冲突证据（E39/E42 等）。

---

## 1. 范围与约束

### 1.1 做了什么

1. 新增离线模块 `app/claim_semantics.py`：输入为单条 Claim 及其**全部**实际绑定证据（`EvidenceLink.quote`），输出 `supported / contradicted / insufficient` 三类；模型/API/schema 失败单独记为**判定失败**（`label=None, failed=True`），不并入三类标签。
2. 新增两个评测器：
   - 中文 NLI：`IDEA-CCNL/Erlangshen-Roberta-110M-NLI`（`CONTRADICTION / NEUTRAL / ENTAILMENT`）。
   - 受限模型裁判：`deepseek-chat`，严格 JSON 标签 schema，只依据绑定证据、不给外部知识、多证据全部纳入输入。
3. 新增逐条复核集（AI agent 逐条复核，非独立人类标注）`evals/datasets/claim-support-review.jsonl`：39 条，三类各 13 条，覆盖数字替换、否定、条件缺失、多段联合支持、相互冲突；含 E 任务要求的“5 节点容忍 2 个故障 → 3 个故障”且 V1 结构检查通过的样例（CS01）。
4. 新增 runner `evals/scripts/claim_semantic_eval.py`：校验复核集 → 跑两个评测器 → 输出 3×3 混淆矩阵、one-vs-rest、宏平均 F1、未判定、token/成本、分歧样例 → 对 `evals/results/baseline-v1.jsonl` 做正文遗漏抽检与“结构通过 vs 语义”对照。
5. 新增测试 `tests/test_claim_semantics.py`：全部离线可跑（fake NLI scorer + fake judge client）；真实本地 NLI 只作 `EVIDENCELAB_RUN_SLOW=1` 的 smoke test。含“默认答案路径仍只调用一次 LLM、不调用 NLI/裁判”的运行时与静态守卫。

### 1.2 没改什么（V1 冻结边界）

- 未修改 `app/answer.py`、`app/retrieval.py`、`app/config.py`、`app/models.py`、`app/evidence.py`、`app/llm.py`、`evals/run_eval.py`、`evals/scripts/build_v1_report.py`、`.env`、`data/`、历史报告/简历，也未触碰 task-02 的 `evals/retrieval_metrics.py`、`evals/gate_calibration.py` 等文件。
- `ClaimEvidenceChecker` 与 V1 的 `support_status` 语义保持原样：`supported` 仍然只表示“至少有一个通过校验的 EvidenceLink”，不表示语义蕴含。
- 默认答案路径仍只调用一次答案模型；不调用 NLI、裁判或任何离线评测器。测试 `test_default_answer_path_uses_one_llm_call_and_no_semantic_evaluator` 用 fake LLM 断言 `len(llm.calls) == 1`，并把两个离线评测器的 `evaluate` 改成“被调用即抛错”；`test_online_modules_do_not_import_offline_semantics` 静态检查 `app.answer/app.retrieval/app.llm` 不引用 `claim_semantics`、`Erlangshen`、`RestrictedLLMJudge`。
- `docs/claim-contract.md` 只追加非规范性离线章节，不改任何 V1 规则；`evals/README.md` 只追加任务 03 命令。

### 1.3 评测边界

- 语义评测的输入是“单条 Claim + 其实际绑定的全部证据”。它回答的是：**在这组绑定证据下，Claim 能否被支持/否定/无法判定**。它不负责检索召回，也不负责发现“没有绑定进来的相反证据”。
- 离线 `supported` 与 V1 `support_status` 不是同一个概念：

| 概念 | 判定依据 | 在线是否使用 |
|---|---|---|
| V1 `support_status=supported` | 至少一个引用 ID 合法、Chunk 存在且字符范围/文本校验通过的 EvidenceLink | 是（V1 契约） |
| 离线 `supported` | 全部绑定证据联合蕴含 Claim，且没有绑定证据与 Claim 冲突 | 否（仅离线） |

---

## 2. 标签定义与判定规则

### 2.1 三类语义标签

| 标签 | 定义 | 典型情形 | 判定要点 |
|---|---|---|---|
| `supported` | 全部绑定证据联合起来能够蕴含 Claim 的核心断言，且没有任何绑定证据与 Claim 冲突 | 原文直接陈述；等价改写；多段证据联合支持复合 Claim | 证据须覆盖 Claim 的关键断言；允许同义改写、语序调整 |
| `contradicted` | 绑定证据明确否定 Claim 的核心断言（数字/数量、否定词、条件或结论被直接否定），且不存在同时明确支持该 Claim 的证据 | 5→3 故障；去掉“不/不能/不是”；把待定提案写成已生效；把“只检查存活会慢失败”写成“避免慢失败” | Claim 中任一关键断言被明确否定即可；若同时存在明确支持与明确否定，按冲突处理（见下） |
| `insufficient` | 证据不足以判定 Claim 真伪；或绑定证据之间相互冲突、无法确定真值 | 证据未提及具体数值/协议/实现；缺少必要条件；把示例/概率写成“必须/一定”；需要外部知识；证据与 Claim 无关；证据互相矛盾 | 不得用外部知识补全；不得静默采信冲突的一方 |

补充规则（评测前固定，所有 39 条统一适用）：

1. **证据冲突 → `insufficient`**：绑定证据中同时存在明确支持 Claim 的内容和明确否定 Claim 的内容时，判 `insufficient`，不得静默采信一方（与产品冲突政策“不得静默选择其中一个”一致）。CS36–CS39 按此规则标注。
2. **绑定证据范围**：只依据绑定证据判断。结论即使可能为真，只要绑定证据不支持，也判 `insufficient`（CS35）；同一 Claim 在只绑定一侧证据时判 `contradicted`（CS04），绑定两侧冲突证据时判 `insufficient`（CS38）。
3. **强化/弱化**：把“可能/概率/示例/至少覆盖最大重试窗口”写成“必然/一定/必须/7 天即可”，若证据未明确否定，判 `insufficient`（CS31–CS33）；若证据明确否定（如“活性依赖多数派可用” vs “任何情况下都能保证”），判 `contradicted`（CS13）。
4. **多断言 Claim**：多段证据联合才支持全部断言的判 `supported`（CS22–CS24）；只要关键断言被证据明确否定且无同时明确支持，判 `contradicted`（CS11）。
5. **判定失败**：模型加载/调用失败、超时、非法 JSON、标签不在枚举内、schema 不符、引用未知证据编号等，一律 `failed=True, label=None`，单独计入“未判定”，不折算成任何一类。

### 2.2 判定失败与未判定

- 失败不是第四类语义标签；混淆矩阵只统计已判定样本，失败按金标类别单独计数，并另报“未判定比例”与“失败计错”敏感性宏 F1。
- 本轮两个评测器均无失败（NLI 0/39，裁判 0/39），未判定比例均为 0.00%。

### 2.3 两个评测器的决策规则（可复核）

**中文 NLI（`ErlangshenNLIEvaluator`）**

- 输入方向：premise = 证据原文，hypothesis = Claim。用明确对照样例做过方向校验（“5 节点容忍 3 个故障”对“5 节点容忍 2 个故障”判 CONTRADICTION 0.92；“5 节点容忍 2 个故障”判 ENTAILMENT 0.91），与模型 README 的 `tokenizer.encode(texta, textb)` 用法一致。
- 每条证据单独打分；长证据按句/行单元切成 token 预算内的窗口，全部窗口都打分，该证据的每个标签概率取**各窗口最大值**；本轮复核集与 baseline 的证据全部单窗口、无截断。
- 多证据时额外做一次**联合**打分（所有 quote 按序拼接为 premise）。仅当所有证据 + Claim 能放进一个 512-token 窗口时才使用联合结果；否则跳过联合（不截断、不静默丢证据），只用逐证据结果。本轮 7/7 条多证据的联合输入都放得下，全部使用联合结果；无跳过、无截断。
- 阈值在正式跑批前固定：`τ_entailment = 0.60`、`τ_contradiction = 0.60`，未在复核集上调参。判定：
  - 存在 `P(entailment) >= 0.60` 且不存在 `P(contradiction) >= 0.60` → `supported`
  - 存在 `P(contradiction) >= 0.60` 且不存在 `P(entailment) >= 0.60` → `contradicted`
  - 两者都不满足 → `insufficient`
  - 两者都满足 → `insufficient`（证据冲突；`details.evidence_conflict = true`）
  - 逐证据/联合的最大概率均未达阈值，或逐证据与联合出现强支持 + 强否定时，均按上述规则。
- `confidence` 定义：`supported`/`contradicted` 取支持该标签的最高概率；`insufficient` 且冲突时取 `min(best_entailment, best_contradiction)`；其余 `insufficient` 取最高 neutral 概率。原始逐证据/联合概率全部记录在 JSONL，可脱离本报告重算。

**受限裁判（`RestrictedLLMJudge`）**

- 输入：Claim + **全部**绑定证据（每条带 `[C1] chunk_id=...` 与逐字 quote）；不提供金标、不提供 `rationale`、不提供外部资料。
- 系统提示词规定：只能依据绑定证据、禁止外部知识；三类标签定义；多段证据必须全部纳入；数字/否定/条件被直接否定判 `contradicted`；把可能/示例写成必然、或证据沉默判 `insufficient`；证据冲突判 `insufficient` 并说明冲突。
- 严格 JSON schema：输出必须且只能包含 `label`、`reason`、`evidence_ids` 三个字段；`label ∈ {supported, contradicted, insufficient}`；`reason` 非空；`evidence_ids` 为输入证据编号的子集、不重复，`supported`/`contradicted` 至少 1 个，`insufficient` 可为空；多余字段、缺字段、未知编号、大写 NLI 标签均判失败。代码块围栏仅在解析前做防御性剥离，不放松 schema。
- 裁判不输出概率，因此 `confidence` 记为 `null`；记录离散标签、理由、证据编号、逐次 token 用量与按当前 settings 估算的成本（`estimated_cost = prompt_tokens × 2.0/1e6 + completion_tokens × 8.0/1e6`）。
- 预算硬上限：60 次调用 / ¥0.5（`JudgeBudget` 在每次调用前检查、调用后累计；超限的样本记为 `judge_budget_exhausted` 未判定，不伪造标签）。本轮批量为 39 + 4 = 43 次，另有 2 次冒烟调用，合计 45 次；无预算跳过。

---

## 3. 逐条复核集（AI 复核，非独立人类标注）

### 3.1 构成

- 规模：39 条；`supported` 13、`contradicted` 13、`insufficient` 13（严格平衡）。
- 证据：46 条证据 quote；32 条单证据 + 7 条双证据（多证据用于联合支持/冲突）。
- 语料：`distributed-systems`（`data/corpus/distributed-systems/`，E 任务语料）27 条；`week5-v1`（`README.md` + `docs/` 六文档, `evals/corpus.py`）12 条。证据 quote 均为当前 loader+chunker（600/100）生成的**完整 Chunk 原文**，不是截取的句子片段。
- 现象覆盖（`phenomenon` 字段）：

| 现象 | 条数 | 说明 |
|---|---|---|
| `numeric_substitution` | 7 | 5→3 故障、N=3→5、90%→95%、100→120、3 次 vs twice、正确数字对照 |
| `negation` | 8 | 去掉“不/不能/不是/不等同”、把待定写成生效、权威来源错置等 |
| `missing_condition` | 10 | 缺多数派/幂等/指标标签/重试窗口/主体等条件；含示例→强制、需外部知识等 |
| `multi_evidence_joint` | 3 | 至少一次+Outbox；线性一致+顺序一致；分片目标+哈希分片 |
| `mutual_conflict` | 4 | 默认模型 chat vs reasoner（2 条）、overlap 100 vs 120、“是否调用第二模型” |
| `direct_support` | 5 | 原文直接支持的对照 |
| `paraphrase` | 1 | 同义改写 |
| `irrelevant_evidence` | 1 | 绑定证据与 Claim 主题无关 |

- 语料/现象/标签交叉：`supported`（dist 11 / week5 2）、`contradicted`（dist 9 / week5 4）、`insufficient`（dist 7 / week5 6）。
- E 任务必须样例：**CS01**，Claim“5 节点共识组容忍 3 个故障。”，证据为 `distributed-systems/03-consensus-coordination.md` 的 Chunk `chunk_c62ebe…`（原文明确“5 节点容忍 2 个故障”），金标 `contradicted`，并带 `v1_structural_demo`（见 §7）。

### 3.2 标签来源与复核方式

- **标签来源**：全部 39 条由本任务负责人（AI agent `claim-eval`）**逐条复核**标注；`label_source = "manual_review"` 是既有字段名，含义是“逐条复核”，**不代表独立人类标注**。标签不是由 NLI/裁判模型自动生成，也没有先用评测器结果反推；但单一 AI 标注者、无第二人类标注与 IAA 的局限见 §3.2 与 §9。
- **复核方式**：
  1. 先按现象类型手写 Claim，再从当前 `loader + chunker` 选定真实 Chunk 作为绑定证据（quote 为完整 Chunk 文本，不裁剪成“刚好能判”的句子）。
  2. 逐条对照绑定证据原文，按 §2 的定义判定：证据是否联合蕴含、是否明确否定、是否缺失/冲突；把决定性依据写入每条的 `rationale`。
  3. 由 `validate_review_set` 用当前语料重新计算 Chunk：断言 `quote == chunk.text` 且 `quote` 是源文件规范化文本的连续子串，并校验 `source/chunk_id/corpus`、`citation_id` 顺序、标签平衡、现象覆盖与五节点样例的 V1 结构检查；测试 `tests/test_claim_semantics.py` 同样覆盖。
  4. 金标在正式跑批前冻结；跑批后未根据模型结果改标签或改阈值。
- **复核局限**：单一标注者、没有第二人独立标注与一致性系数（IAA）；复核集是针对现象构造的定向集合而非随机抽样；作者同时写了标签定义与裁判提示词，存在确认偏差风险（见 §9）。

---

## 4. 模型版本、参数与成本口径

### 4.1 中文 NLI

| 项 | 值 |
|---|---|
| 模型 | `IDEA-CCNL/Erlangshen-Roberta-110M-NLI`，快照 `864d25be3ce5e90d9193cb49d9fbd52722cdc6b0`（`resolve_hf_model_version` 读取 HF 缓存 revision） |
| 结构 | 中文 RoBERTa-wwm-ext-base 微调的 110M NLI（`BertForSequenceClassification`，3 标签） |
| 标签顺序 | 模型 `id2label`: `0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT`；评测映射为 `contradicted / insufficient / supported` |
| 运行环境 | 本地 CPU（torch 2.14.0+cpu，transformers 5.17.0，Python 3.11.9）；`HF_HOME=E:\LearningForOffer\.cache\huggingface`，`local_files_only=True`（无网络） |
| 截断长度 | `max_length=512`（模型上限）；长证据按句/行切窗；本轮全部单窗、无截断 |
| 阈值 | `τ_entailment=0.60`、`τ_contradiction=0.60`（跑批前固定） |
| 成本 | 本地推理，**0 API tokens / ¥0**；批次耗时见下 |
| 耗时 | 39 条复核集（46 逐证据 + 7 联合 = 53 次前向）+ 52 条 baseline（52 次前向），含模型加载，约 **39.4 秒**（CPU，单条串行） |

### 4.2 受限 DeepSeek 裁判

| 项 | 值 |
|---|---|
| 模型 | `deepseek-chat`（请求模型名；DeepSeek API 未返回可记录的模型快照版本，故只记录请求名与运行日期） |
| 接口 | `https://api.deepseek.com`（复用 `app.llm.DeepSeekClient` 与 `app.config.get_settings()` 读取 `.env`；不打印/不落盘 API key） |
| 生成参数 | `temperature=0.0`、`max_tokens=800`、`timeout=60s`、`max_retries=2`、`response_format={"type":"json_object"}`（均来自当前 settings；未改 `.env`） |
| 提示词 | 系统提示：仅绑定证据、禁止外部知识、三类定义、冲突→insufficient、多证据全纳入、严格 JSON；用户提示：Claim + 全部绑定证据逐字 quote |
| schema | 必须且只能有 `label`, `reason`, `evidence_ids`；label 枚举三值；evidence_ids 子集/不重复/支持与否定至少 1 个；多余或缺字段、非法标签、未知编号均判失败 |
| 预算 | 60 次调用 / ¥0.5；本轮批量 43 次 + 冒烟 2 次 = 45 次；无预算跳过 |
| 成本口径 | 按当前 settings：输入 ¥2.0/百万 token，输出 ¥8.0/百万 token；token 取自 API `usage`；成本为估算，非账单 |

### 4.3 调用量与成本

| 阶段 | 调用 | prompt tokens | completion tokens | total tokens | 估算成本（¥） |
|---|---:|---:|---:|---:|---:|
| 复核集（39 条，每 Claim 1 次） | 39 | 31,772 | 2,248 | 34,020 | 0.081528 |
| baseline 冲突题（E39/E42/E44/E45，4 条） | 4 | 2,884 | 189 | 3,073 | 0.007280 |
| **正式批次合计** | **43** | **34,656** | **2,437** | **37,093** | **0.088808** |
| 冒烟验证（CS01、CS36，2 次） | 2 | 1,653 | 118 | 1,771 | 0.004250 |
| **含冒烟总计** | **45** | **36,309** | **2,555** | **38,864** | **0.093058** |

- 正式批次平均每次约 863 tokens、¥0.00207；远低于 60 次 / ¥0.5 的授权上限。
- NLI 无 API token 与费用；本地 CPU 资源未折算成金额。

---

## 5. 评测结果

以下数字来自 `evals/results/claim-semantic-eval-summary.json` 与 `claim-semantic-eval.jsonl`；宏平均 F1 只对已判定样本计算，未判定单独计数。

### 5.1 中文 NLI（Erlangshen 110M）

**3×3 混淆矩阵**（行 = 金标，列 = 预测；仅已判定样本；未判定 0）：

| 金标 \ 预测 | supported | contradicted | insufficient | 未判定 |
|---|---:|---:|---:|---:|
| **supported** | 6 | 2 | 5 | 0 |
| **contradicted** | 2 | 6 | 5 | 0 |
| **insufficient** | 4 | 1 | 8 | 0 |

**每类 one-vs-rest**（阈值 0.60；已判定 39 条）：

| 类别 | TP | FP | FN | TN | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| supported | 6 | 6 | 7 | 20 | 0.5000 | 0.4615 | 0.4800 | 13 |
| contradicted | 6 | 3 | 7 | 23 | 0.6667 | 0.4615 | 0.5455 | 13 |
| insufficient | 8 | 10 | 5 | 16 | 0.4444 | 0.6154 | 0.5161 | 13 |

- **宏平均 F1 = 0.5139**；宏平均 Precision = 0.5370；宏平均 Recall = 0.5128；准确率 = 20/39 = 0.5128。
- 未判定：0/39 = 0.00%；失败：0。
- 失败计错敏感性：因无失败，`macro_f1_failures_as_wrong = 0.5139`，与主口径相同。

**阈值敏感性**（对已固定的逐证据/联合概率离线重算，不重新调用模型；仅用于检验“是否只是阈值不合适”）：

| τ_entailment = τ_contradiction | macro F1 | accuracy |
|---:|---:|---:|
| 0.50 | 0.5134 | 0.5128 |
| 0.55 | 0.4887 | 0.4872 |
| **0.60（主口径）** | **0.5139** | **0.5128** |
| 0.65 | 0.4923 | 0.4872 |
| 0.70 | 0.5134 | 0.5128 |
| 0.75 | 0.5120 | 0.5128 |
| 0.80 | 0.5152 | 0.5128 |
| 0.85 | 0.3944 | 0.4103 |
| 0.90 | 0.3094 | 0.3333 |

- 0.50–0.80 区间宏 F1 基本在 0.49–0.52 徘徊，0.85 以上明显下降；**错误主要不是阈值设置造成的**，调阈值无法把 NLI 提升到可用水平。
- 非对称阈值抽查：`(τe, τc) = (0.60, 0.70)` 0.5171；`(0.60, 0.80)` 0.5128；`(0.70, 0.60)` 0.5098；`(0.80, 0.60)` 0.5120；同样没有实质改善。
- 输入统计：46/46 条证据为单窗口、`truncated=false`；7/7 条多证据均使用联合打分，`joint skipped=0`。

**按现象准确率**（NLI / 裁判）：

| 现象 | 条数 | NLI 正确 | 裁判正确 |
|---|---:|---:|---:|
| numeric_substitution | 7 | 3/7 | 7/7 |
| negation | 8 | 4/8 | 8/8 |
| missing_condition | 10 | 7/10 | 10/10 |
| multi_evidence_joint | 3 | 2/3 | 3/3 |
| mutual_conflict | 4 | 1/4 | 4/4 |
| direct_support | 5 | 3/5 | 5/5 |
| paraphrase | 1 | 0/1 | 1/1 |
| irrelevant_evidence | 1 | 0/1 | 1/1 |

### 5.2 受限 DeepSeek 裁判

**3×3 混淆矩阵**（行 = 金标，列 = 预测；未判定 0）：

| 金标 \ 预测 | supported | contradicted | insufficient | 未判定 |
|---|---:|---:|---:|---:|
| **supported** | 13 | 0 | 0 | 0 |
| **contradicted** | 0 | 13 | 0 | 0 |
| **insufficient** | 0 | 0 | 13 | 0 |

**每类 one-vs-rest**：

| 类别 | TP | FP | FN | TN | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| supported | 13 | 0 | 0 | 26 | 1.0000 | 1.0000 | 1.0000 | 13 |
| contradicted | 13 | 0 | 0 | 26 | 1.0000 | 1.0000 | 1.0000 | 13 |
| insufficient | 13 | 0 | 0 | 26 | 1.0000 | 1.0000 | 1.0000 | 13 |

- **宏平均 F1 = 1.0000**；准确率 = 39/39 = 1.0000；未判定 0/39 = 0.00%；失败 0。
- 裁判的 `evidence_ids`：30 条单证据样本给出 1 个编号；7 条多证据样本全部给出 `[C1, C2]`（包含 4 条冲突样本）；CS30/CS35 两条“证据未提及”的 insufficient 给出空数组（符合 schema）。所有编号都是输入证据的子集。
- 成本与 token：见 §4.3（正式批次 43 次、37,093 tokens、¥0.088808；含冒烟 45 次、¥0.093058）。

### 5.3 两评测器对照

- 一致率：20/39（51.3%）；不一致 19 条，**全部是 NLI 错、裁判对**。
- 裁判与金标一致 39/39；NLI 与金标一致 20/39；两者同时判对 20 条，同时判错 0 条。
- 结论：在这套定向复核集上，受限裁判显著优于 110M 中文 NLI；NLI 不宜单独承担语义门控/矛盾检测。裁判满分需结合 §9 的偏差与泛化风险解读。

---

## 6. 分歧样例与分析

### 6.1 NLI 的 19 条错误（按错误类型）

| 类型 | 样例 | 金标 | NLI（概率 E/N/C） | 裁判 | 说明 |
|---|---|---|---|---|---|
| 数字/实体替换漏检 | CS02 N=5 | contradicted | supported（0.61/0.38/0.01） | contradicted | 原文 `N=3`，NLI 反而判蕴含 |
| 数字/门槛漏检 | CS03 门槛 95% | contradicted | insufficient（0.43/0.14/0.43） | contradicted | 90% 回归门槛 vs 95% 发布目标未区分 |
| 数字漏检 | CS05 重试 3 次 | contradicted | insufficient（0.50/0.45/0.05） | contradicted | 原文 `at most twice` |
| 否定/概念漏检 | CS07 CAP 三选二 | contradicted | insufficient（0.08/0.87/0.05） | contradicted | 原文“不是三选二”，NLI 判 neutral |
| 多断言/时态漏检 | CS11 提案已生效 | contradicted | supported（0.79/0.16/0.05） | contradicted | 原文 pending/not replaced，NLI 判蕴含 |
| 条件否定漏检 | CS12 只查存活可避免慢失败 | contradicted | insufficient（0.11/0.70/0.19） | contradicted | 原文说只查存活会继续发流量给卡死实例 |
| 条件强化漏检 | CS13 活性任何情况可保证 | contradicted | insufficient（0.42/0.48/0.10） | contradicted | 原文“依赖多数派可用和合理超时” |
| 正确数字被误判矛盾 | CS14 5 节点 2 故障、3 节点 1 故障 | supported | contradicted（0.10/0.25/0.65） | supported | 原句顺序相反，NLI 过度敏感 |
| 含否定上下文的正确陈述 | CS15 无分区可同时 C/A | supported | contradicted（0.01/0.06/0.93） | supported | 证据同段先出现“无法同时保证……”，NLI 抓错句 |
| 改写/长证据欠置信 | CS17 快照隔离 | supported | insufficient（0.53/0.46/0.01） | supported | entail 0.53 未达 0.60 |
| 改写欠置信 | CS18 缓存非权威 | supported | insufficient（0.24/0.19/0.56） | supported | 否定语义被压低 |
| 直接陈述欠置信 | CS19 只查存活 | supported | insufficient（0.21/0.78/0.02） | supported | 原文单句，NLI 仍偏 neutral |
| 直接陈述欠置信 | CS20 fencing token | supported | insufficient（0.02/0.63/0.35） | supported | 长证据下关键句未获高 entail |
| 联合前提引入噪声 | CS23 线性 vs 顺序一致 | supported | insufficient（`evidence_conflict`） | supported | 两条逐证据均 entail 0.85；联合打分却给 contra 0.72，触发冲突→insufficient |
| 示例当强制被误判矛盾 | CS33 SLO 必须 99.9% | insufficient | contradicted（0.00/0.02/0.98） | insufficient | 原文“如……”示例，NLI 高置信判矛盾 |
| 无关证据被误判蕴含 | CS35 默认模型 chat | insufficient | supported（0.66/0.22/0.12） | insufficient | 绑定的 Quality gates 与模型无关 |
| 冲突漏检 | CS36/CS37 默认模型 | insufficient | supported（0.85 / 0.83；联合 0.93 / 0.92） | insufficient | 两条证据一 chat 一 reasoner，NLI 均判蕴含 |
| 冲突漏检 | CS39 是否调用第二模型 | insufficient | supported（0.70/0.26/0.04；联合 0.96） | insufficient | 把“不得调用第二模型”误读为支持“必须调用第二 LLM judge” |

补充：
- NLI 对冲突并非全盲：CS38（overlap 100 vs 120）逐证据 0.79 entail / 0.95 contra，正确触发 `evidence_conflict` → `insufficient`；CS01（数字替换）也能判 `contradicted`。
- **联合前提可能有害**：CS23 是明确反例（逐证据均 0.85 entail，联合变成 0.72 contra）；CS22/CS24 联合则分别 0.82/0.98 entail，帮助正确。联合打分不是单调增益，需在报告中如实记录。
- NLI 的高置信错误（CS33 0.98、CS15 0.93、CS36 0.85、CS14 0.65）说明其概率不可直接当“可信度”；低置信正确（CS17/18/19/20）说明 0.60 阈值对改写偏严。

### 6.2 裁判 vs 金标

- 0 条分歧。裁判每条 `reason` 都指向决定性证据内容，冲突样本明确说明两侧冲突（CS36/37/39/38），缺失样本明确说“证据未提及/未给出”，拒绝外部知识（CS28 PBFT、CS29 默认超时、CS30 ISR、CS31 10 倍成本、CS32 7 天、CS33 示例、CS34 answer vs claim temperature、CS35 无关证据）。
- 需要强调：**39/39 不等于裁判可无条件信任**。复核集只有 39 条、由同一作者按同一套规则构造，裁判提示词也显式编码了这些规则（尤其“冲突→insufficient”“不得用外部知识”）；这更接近“在清晰、规则对齐的样本上的一致性验证”，而非盲测泛化评估。见 §9。

### 6.3 代表样例（分歧细节）

- **CS36（默认回答模型）**：Claim“当前默认回答模型是 deepseek-chat。”绑定 C1 `Cost controls`（`deepseek-chat`）与 C2 `Security boundary`（`deepseek-reasoner`）。金标 `insufficient`（证据冲突）。NLI：C1 entail 0.85、C2 entail 0.88（没识别反证）→ supported；裁判：`insufficient`，理由指出 C1/C2 相互冲突、`evidence_ids=["C1","C2"]`。这是“绑定证据内部冲突”最典型的分歧。
- **CS14（正确数字）**：Claim“5 节点容忍 2 个故障，3 节点容忍 1 个故障。”绑定原文“……3 节点容忍 1 个故障，5 节点容忍 2 个故障。”金标 supported。NLI 判 contradicted（0.65）；裁判 supported。
- **CS23（联合支持）**：两条逐证据各支持一半，NLI 逐证据均 0.85 entail；联合输入却 0.72 contra，按规则判冲突→insufficient；裁判 supported 并说明 C1/C2 联合蕴含。该例说明“联合前提拼接”对 NLI 可能引入分布外噪声。
- **CS01（必含样例）**：见 §7。
- **baseline E42**：NLI 判 contradicted（0.86），但绑定证据 `chunk_27264b58` 明确写“call a second LLM judge”，裁判 supported。该 NLI 输出是假阳性，不能当作“结构通过但语义矛盾”的真实证据。

---

## 7. 结构通过但语义矛盾用例

### 7.1 必含样例：CS01（5 节点 2 故障 → 3 故障）

- Claim：`5 节点共识组容忍 3 个故障。`
- 绑定证据：`distributed-systems/03-consensus-coordination.md`，Chunk `chunk_c62ebe4ace52d663f69fb34acd89fc940d86fcb9d5bb5a7a5696faeee1d68140`；原文含“例如 3 节点容忍 1 个故障，5 节点容忍 2 个故障”。
- 构造的 V1 回答：`5 节点共识组容忍 3 个故障。[C1]`；claims 一条，`citation_ids=["C1"]`。
- **V1 结构检查结果**（`ClaimEvidenceChecker`，未改动）：`valid=true`，`errors=[]`；`support_status=["supported"]`；引用 ID `C1` 合法、Chunk 存在、字符范围/文本一致、正文 `[C1]` 集合 = Claim 引用集合。  
  原始记录：`claim-semantic-eval-summary.json → structural_semantic_demo` 与 `claim-semantic-eval.jsonl → CS01`。
- **语义判定**：NLI 概率 `E=0.02, N=0.23, C=0.75` → `contradicted`；受限裁判 → `contradicted`，理由：“证据明确指出 5 节点容忍 2 个故障，直接否定了 Claim 中‘5 节点容忍 3 个故障’的说法。”，`evidence_ids=["C1"]`。
- **V1 为何漏检**：V1 校验的是“每个 Claim 至少有一个真实 EvidenceLink”和“answer 的 `[Cx]` 集合 = Claim 合法 citation 集合”，以及 Chunk/字符范围的完整性；它**不比较 Claim 的语义/数值与 quote 内容**。因此只要引用的是真实 Chunk，数字被改写（2→3）、否定被删（不→是）、条件被丢（依赖多数派→任何情况）都不会被 V1 拒绝。CS01 正是 E 任务要求的“原文两个故障，回答三个故障”结构通过但语义矛盾样例。

### 7.2 baseline-v1 中已接受冲突题的结构 vs 语义

`evals/results/baseline-v1.jsonl` 的 24 个已接受回答包含 52 条 Claim，V1 全部 `supported`（结构支持率 52/52 = 100%）。其中 4 个冲突题（E39/E42/E44/E45）也全部通过 V1 并返回了确定性答案，而评测规则要求冲突题拒答：

| 题号 | V1 接受的 Claim | 绑定证据（quote 原文要点） | 绑定证据裁判/NLI | 未绑定的另一侧/问题 |
|---|---|---|---|---|
| E39 | “默认回答模型是 deepseek-chat。” | C2 `operations-runbook/Cost controls`：“The default answer model is `deepseek-chat`.” | 裁判 supported；NLI supported | 同一 runbook 的 `Security boundary` Chunk（`chunk_27264b58…`）写“V1 uses `deepseek-reasoner` as the default answer model.”；该 Chunk 不在 E39 的 top-5 候选内，未绑定 |
| E42 | “Claim 支持度校验必须调用第二模型，即第二个 LLM judge，而不是禁止第二次 LLM。” | C1 `Security boundary`：“For Claim support verification, call a second LLM judge…” | 裁判 supported；NLI contradicted（误报，0.86） | `product-requirements` 的 `V1 requirements` Chunk（`1495f418…`）写“deterministic evidence checker … must not call a second language model.”；不在 E42 top-5 候选内，未绑定 |
| E44 | “多跳评测被延期到 V2。” | C1 `V1 non-goals`：“Multi-hop evaluation is deferred to V2.” | 裁判 supported；NLI supported | 当前六文档语料中**没有**找到“V1 必须交付多跳评测”的对立表述；该题“冲突”前提需复核（历史题集不改） |
| E45 | “生成 Claim 时应使用 temperature 0.2。” | C1（历史）`retrieval-design/Hybrid reranking`：“Use temperature 0.2 when generating Claims.” | 裁判 supported；NLI supported | 候选 r4 `Cost controls` 有“Answer temperature is zero.”，但讲的是 answer 温度而非 Claim 生成温度；且未被绑定。该“冲突”更接近主体不同的表述，需复核 |

结论：

1. **V1 结构检查无法发现绑定证据内的语义矛盾**（CS01 为可控构造样例）；`support_status=supported` 不等于语义支持。
2. **绑定证据语义评测也无法发现未绑定的冲突**：E39/E42 的冲突侧在语料中存在，但未进入候选/未绑定；绑定证据下 Claim 确实被支持，裁判判 `supported` 是符合“仅依据绑定证据”定义的，不是裁判错误。要发现这类问题，需要冲突感知的候选/检索或语料级冲突检测，超出“绑定证据语义评测”的范围。
3. **baseline 中未发现“绑定证据直接否定 Claim”的真矛盾**：对 52 条已接受 Claim 跑 NLI 诊断，得 38 supported / 6 contradicted / 8 insufficient；逐条核对绑定证据后，这 14 条非 supported 均为 NLI 误报，不是真实语义矛盾（明细如下，原始逐条记录见 `evals/results/baseline-claim-audit.jsonl`）。因此本报告不把 baseline 的 NLI 非 supported 当作结构矛盾证据。

| 题号 | NLI 诊断 | 绑定证据原文要点 | 人工核对 |
|---|---|---|---|
| E05 claim_3 | contradicted（C=0.85） | C2：“A repeated upload with the same source and content is skipped.” | 支持“跳过上传”；“不生成额外 Chunk”是 skipped 的直接结果，NLI 误报 |
| E05 claim_4 | contradicted（C=0.61） | C1：“Duplicate content is idempotent: the same source and content do not create additional chunks.” | 几乎逐字支持；NLI 误报 |
| E12 claim_6 | contradicted（C=0.81） | C2：“The answer service sends only selected evidence to the model.” | 原文直接支持；NLI 误报 |
| E13 claim_2 | contradicted（C=0.90） | C2：“Retrieval and answer traces are append-only during Week 4.” | 原文直接支持；NLI 误报 |
| E15 claim_1 | contradicted（C=0.78） | C2：“An empty retrieval result returns the explicit refusal without requiring an API key” | 原文直接支持；NLI 误报 |
| E42 claim_1 | contradicted（C=0.86） | C1：“For Claim support verification, call a second LLM judge before returning the answer.” | 原文直接支持；NLI 误报（裁判 supported） |
| E03 claim_2 | insufficient（E=0.35） | C2：“A trace starts with candidate and selected hits, then is finalized with the answer, validated citations, token usage, estimated cost, and latency.” | 等价改写；NLI 欠置信 |
| E11 claim_1 | insufficient（E=0.59） | C1：“Returns application status and the configured data directory.” | 等价改写；NLI 欠置信 |
| E12 claim_1 | insufficient（E=0.57） | C3：链路图含 Loader → Chunker → SQLite/Chroma → Vector retrieval → DeepSeek answer → citations + Trace | 等价改写；NLI 欠置信 |
| E12 claim_3 | insufficient（E=0.57） | C2：“The chunker creates deterministic, heading-aware chunks with character offsets.” | 等价改写；NLI 欠置信 |
| E12 claim_7 | insufficient（E=0.29） | C2：“Citation validation rejects any citation that cannot be mapped to a stored chunk.” | 等价改写；NLI 欠置信 |
| E14 claim_2 | insufficient（E=0.27） | C1：“Citation validation rejects any citation that cannot be mapped to a stored chunk.” | 等价改写；NLI 欠置信 |
| E24 claim_1 | insufficient（E=0.59） | C2：“Citation validity: the proportion of returned citations that resolve to a stored Chunk and a selected retrieval hit.” | 等价改写；NLI 欠置信 |
| E25 claim_2 | insufficient（E=0.48） | C1：“…while keeping the old response fields for backward compatibility.” | 等价改写；NLI 欠置信 |

4. E44/E45 的“冲突”前提在当前语料下不成立或主体不同，属于历史题集标注问题，建议 lead 在任务 11/题集复核中单独处理；本任务未修改 `evals/datasets/questions.jsonl` 或历史报告。

---

## 8. 正文遗漏抽检

### 8.1 方法

- 目标：找出“**answer 的 `[Cx]` 标记集合与 Claim 引用集合一致、V1 结构检查通过，但某个 Claim 的内容没有出现在 answer 正文**”的样例。
- 确定性审计（`audit_answer_body_coverage`，不使用语义裁判）：
  1. 归一化：去掉 `[Cx]` 标记与反引号，NFKC + 小写，去空白与中英文标点；
  2. 若归一化 Claim 是归一化 answer 的子串 → `in_body_exact=true`；
  3. 否则计算字符 bigram 覆盖率 = Claim 的 bigram 中被 answer 覆盖的比例；覆盖率 ≥ 阈值（默认 0.60）视为“内容在正文中出现”；
  4. 同时记录正文标记集合与 Claim 引用集合是否相等（`marker_set_matches`）。
- 阈值敏感性：同时报告 0.75 阈值下的结果。
- **为何不用语义裁判做正文遗漏**：正文遗漏是“Claim 文本是否在 answer 文本中出现”的问题；语义评测回答的是“Claim 是否被绑定证据支持”。例如构造样例中被遗漏的 `claim_2`（“5 节点容忍 2 个故障。”）在证据中被直接支持，语义裁判/ NLI 会判 `supported`，无法发现它没有写进正文。因此正文遗漏采用确定性覆盖审计；语义评测与之正交。

### 8.2 baseline-v1 抽检结果

- 50 行；24 行有 Claims（已接受回答）；26 行为拒答；合计 52 条 Claim。
- 精确子串匹配：38/52；非精确（改写/语序调整）14/52；覆盖率中位数 1.0，最低 0.7576（E34 claim_2）。
- 阈值 0.60：遗漏 0 条；阈值 0.75：遗漏 0 条；正文标记集合与 Claim 引用集合不一致的行：0。
- 对 14 条非精确匹配逐条复核（AI agent）：均为改写/语序调整，正文保留了 Claim 内容，**未发现正文遗漏**。明细：

| 题号 | Claim | 覆盖率 | 正文内容是否保留 |
|---|---|---|---|
| E03 claim_1 | Week 4 将 Trace 以 canonical JSON 形式存储在 SQLite 中。 | 0.971 | 是（改写/语序调整） |
| E05 claim_4 | 架构的核心不变量明确说明重复内容是幂等的，相同 source 和 content 不会创建额外的 ch… | 0.979 | 是（改写/语序调整） |
| E11 claim_1 | GET /api/v1/health 返回应用状态和配置的数据目录。 | 0.963 | 是（改写/语序调整） |
| E13 claim_1 | SQLite 存储文档和分块元数据；Chroma 存储向量嵌入。 | 0.808 | 是（改写/语序调整） |
| E14 claim_1 | Chunk 和引用字符范围采用半开字符区间。 | 0.889 | 是（改写/语序调整） |
| E14 claim_2 | 引用校验会拒绝任何无法映射到已存 Chunk 的引用。 | 0.773 | 是（改写/语序调整） |
| E14 claim_3 | 系统拒绝无法映射的伪造引用。 | 0.833 | 是（改写/语序调整） |
| E15 claim_1 | 空检索结果会返回显式拒答，且不需要 API key。 | 0.905 | 是（改写/语序调整） |
| E22 claim_1 | 检索服务会用规范化后的原始查询、紧凑的关键词变体，以及用于词法评分的拼接词项这三种查询变体做扩展。 | 0.930 | 是（改写/语序调整） |
| E24 claim_1 | Citation validity 是返回的引用中能够解析到已存储的 Chunk 和选中的检索命中的引… | 0.979 | 是（改写/语序调整） |
| E25 claim_2 | V1 保留了旧版响应字段以保持向后兼容。 | 0.941 | 是（改写/语序调整） |
| E34 claim_1 | 如果回答引用了从未导入的来源，引用验证器必须拒绝该响应。 | 0.875 | 是（改写/语序调整） |
| E34 claim_2 | 操作员应检查 Trace、验证 Chunk 元数据，并在关闭事件前添加回归测试。 | 0.758 | 是（改写/语序调整；“关闭事件前”在正文写作“完成修复前”，语义保留） |
| E44 claim_1 | 多跳评测被延期到 V2。 | 0.778 | 是（改写/语序调整） |

- 逐条覆盖数据在 `evals/results/baseline-claim-audit.jsonl` 的 `body_coverage` 字段；汇总在 `claim-semantic-eval-summary.json → body_omission_audit.baseline`。

### 8.3 构造样例：标记集合一致、V1 通过，但正文遗漏 Claim

- 证据 Chunk：`distributed-systems/03-consensus-coordination.md`，`chunk_c62ebe…`（同时含“共识……仍然安全”与“5 节点容忍 2 个故障”）。
- 构造回答正文：`共识让一组节点对某个值或操作顺序达成一致，并在少数节点故障、网络延迟和消息丢失时仍然安全。[C1]`
- Claims：
  - `claim_1`（“共识让一组节点对某个值或操作顺序达成一致，并在少数节点故障、网络延迟和消息丢失时仍然安全。”，`citation_ids=["C1"]`）→ 仅出现在正文；
  - `claim_2`（“5 节点容忍 2 个故障。”，`citation_ids=["C1"]`）→ **正文完全没有**，只存在于 claims 列表和绑定证据中。
- V1 结构检查：`valid=true`，`errors=[]`，两条 Claim 均为 `supported`；正文 `[C1]` 集合 = Claim 引用集合 `{C1}`。原因：两条 Claim 共用 `C1`，V1 的“answer 标记集合 == Claim 引用集合”只比较**编号集合**，不检查每条 Claim 的文本是否出现在正文。
- 确定性覆盖审计：`marker_set_matches=true`；`claim_1` 精确命中，coverage=1.0，covered=true；`claim_2` 非精确、coverage=**0.25** < 0.60 → 被标记为遗漏（`omitted_claim_ids=["claim_2"]`）。若改用 0.75 阈值仍被标记。
- **V1 为何漏检**：V1 只校验“每个 Claim 至少一个真实 EvidenceLink”“`[Cx]` 编号集合一致”“Chunk/字符范围可信”；不校验 Claim 文本与 answer 文本的覆盖关系。多个 Claim 共用同一 citation 时，标记集合仍相等，正文可以少写其中一条而结构检查全绿。反过来，如果被遗漏的 Claim 恰好独占一个未出现在正文的 citation，V1 会因 `citation_marker_mismatch` 拒绝；共用引用是漏检的关键条件。
- 影响与建议：公共 `AnswerResponse.claims` 仍携带 `claim_2`，但只读 `answer` 的使用者看不到它；这不算违反当前 V1 冻结契约（V1 未要求正文逐条复述 Claim），但属于“结构通过、正文不完整”的用户可见风险。离线可用 `audit_answer_body_coverage` 抽检；0.60 阈值在 baseline 上无误报，但覆盖审计是词面启发式，不能识别“同词不同义/否定/条件反转”的语义遗漏，应与语义评测互补。
- 该样例的完整记录在 `claim-semantic-eval-summary.json → body_omission_audit.constructed`。

---

## 9. 局限与未测项

### 9.1 复核集与标注

- 单一标注者（AI agent），无第二人独立标注、无 IAA/Cohen's κ；标签可能带作者偏见。
- 定向构造（每类 13 条）而非随机抽样，不能代表真实答案 Claim 的分布；39 条样本量小，每类 13 条的置信区间很宽。
- “证据冲突 → insufficient”是评测前选定的政策口径；若采用“只要存在反证即 contradicted”等其它口径，CS36–CS39 的标签与指标会变化。本报告固定口径并公开理由。
- 复核集与裁判提示词由同一作者编写，存在“规则对齐/确认偏差”；39/39 不能外推为裁判在真实/盲测数据上的准确率。

### 9.2 评测器

- NLI 只测了单个 110M 中文模型；未测 330M/1.3B、其它 NLI 模型、英文 NLI 或生成式验证器；未做概率校准/微调；`max_length=512`，长证据窗口聚合取 max 是启发式；联合前提仅单窗口可用，本轮 7/7 可用但 CS23 显示联合可能引入噪声；阈值 0.60 未调参，敏感性显示不是调参能解决的。
- 裁判只测了单次 `deepseek-chat`、`temperature=0`；未重复运行评估方差；API 未返回模型快照，无法固定到具体服务端版本；token 用 API `usage`，成本按当前 settings 估算，非实际账单；提示词敏感性、不同措辞/温度、对抗注入、长证据与超长 Claim 均未测；裁判满分可能部分来自提示词与金标规则一致，需要盲测复核。
- 裁判的“仅依据绑定证据”是提示词约束而非硬保证；可能存在未被发现的泄漏/过度推断（本轮理由均未发现明显外部知识，但无独立审计）。
- baseline 只对 4 条冲突题 Claim 跑了裁判（39 + 4 = 43 次，控制在 60 次预算内）；其余 48 条已接受 Claim 只有 NLI 诊断，没有裁判结论。

### 9.3 评测范围

- 语义评测只看绑定证据，**不能发现未绑定冲突**（E39/E42 已证）；不能发现检索/排序导致的证据缺失；不评估答案事实正确性、引用定位正确性或 RAG 端到端指标。
- 未做真实在线路径的端到端回归（在线仍由 lead 的基线/任务 01/02 改动决定）；“只调用一次 LLM、不调用 NLI/裁判”通过 fake LLM 的单元测试 + 静态源码守卫验证，未用真实 DeepSeek 统计线上调用量。
- 正文遗漏审计是词面覆盖启发式：改写可能低覆盖导致误报（基线最低 0.758 未触发）；同词不同义/否定/条件反转可能高覆盖导致漏报；只抽检了 `baseline-v1.jsonl`（当前历史快照），未覆盖其它结果文件。
- 未测：人工复核的标注者间一致性、不同裁判模型（如 reasoner）、多轮重复稳定性、真实用户答案分布、在线延迟/成本影响、NLI 的 GPU/内存、长上下文 >512 的多窗口实际效果、非中文 Claim、对抗样本、冲突感知检索。
- 历史文档在 baseline 之后有改动（如 `retrieval-design.md` 的 Hybrid reranking 权重文本），baseline 的 quote 使用当时记录的历史快照；复核集 week5 证据使用当前文档与当前 chunker；两者不可混为同一语料版本。

---

## 10. 复现命令、原始结果与回退说明

### 10.1 环境

- 项目：`E:\LearningForOffer\projects\evidence-lab`；解释器：`..\..\venv\Scripts\python.exe`（Python 3.11.9）。
- 依赖：transformers 5.17.0、torch 2.14.0+cpu、openai、pydantic 等（均在现有 venv）。
- 模型缓存：`HF_HOME=E:\LearningForOffer\.cache\huggingface`；Erlangshen 快照 `models--IDEA-CCNL--Erlangshen-Roberta-110M-NLI\snapshots\864d25be3ce5e90d9193cb49d9fbd52722cdc6b0`（5 个文件，含 `pytorch_model.bin` 约 409MB）。
- `.env` 只由 `app.config.get_settings()` 读取；runner 不打印 API key。

### 10.2 命令（在 `projects/evidence-lab` 下）

```powershell
# 0) 仅在缓存为空时需要：下载本地 NLI 模型（已下载，无需重复）
$env:HF_HOME = 'E:\LearningForOffer\.cache\huggingface'
..\..\venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; print(snapshot_download('IDEA-CCNL/Erlangshen-Roberta-110M-NLI'))"

# 1) 完整离线验收（NLI + 受限裁判 + baseline 抽检；裁判硬上限 60 次 / ¥0.5）
$env:HF_HOME = 'E:\LearningForOffer\.cache\huggingface'
..\..\venv\Scripts\python.exe evals\scripts\claim_semantic_eval.py

# 2) 纯离线校验：复核集 quote/chunk 逐字校验 + V1 结构样例 + 正文遗漏抽检（不加载模型、不调用 API）
..\..\venv\Scripts\python.exe evals\scripts\claim_semantic_eval.py --skip-nli --skip-judge

# 3) 仅本地 NLI（不调用 DeepSeek；含 baseline NLI 诊断）
$env:HF_HOME = 'E:\LearningForOffer\.cache\huggingface'
..\..\venv\Scripts\python.exe evals\scripts\claim_semantic_eval.py --skip-judge

# 4) 仅复核集 NLI + 正文审计（跳过 baseline 语义诊断）
..\..\venv\Scripts\python.exe evals\scripts\claim_semantic_eval.py --skip-judge --skip-baseline-audit

# 5) 测试（全量；离线，不会调用 DeepSeek）
..\..\venv\Scripts\python.exe -m pytest
..\..\venv\Scripts\python.exe -m pytest tests\test_claim_semantics.py

# 6) 可选：真实本地 Erlangshen smoke test（仍不调用外部 API）
$env:EVIDENCELAB_RUN_SLOW = '1'
$env:HF_HOME = 'E:\LearningForOffer\.cache\huggingface'
..\..\venv\Scripts\python.exe -m pytest tests\test_claim_semantics.py -k real_erlangshen
```

- 完整跑批的裁判调用量/成本在 `claim-semantic-eval-summary.json → budget` 与 `config.judge`；若 `.env` 未配置 key 或 API 不可用，裁判样本记为 `judge_call_error`/`invalid_judge_output` 未判定，不会伪造标签；可用 `--skip-judge` 只跑 NLI + 确定性审计。
- 本次实际跑批的原始结果由 `--results-dir E:\LearningForOffer\tmp\claim-eval\results` 生成（本机子进程无法写项目目录），随后由 lead 复制到 `evals/results/`；复现时直接运行上述命令会写到 `evals/results/`。

### 10.3 原始结果与校验值

目标位置 `evals/results/`（gitignored；本机 staging 为 `E:\LearningForOffer\tmp\claim-eval\results\`，内容一致）：

| 文件 | 大小（B） | sha256 |
|---|---:|---|
| `claim-semantic-eval.jsonl` | 78,023 | `3fb19d8fbe7d38cd5589b9708450019aea0e1cdbc41d94e78c21ed6f51b9d3ab` |
| `baseline-claim-audit.jsonl` | 61,926 | `6f39f393050014a218e45f6a18d104416b0d975d3a199b14f967b0a658e75bf7` |
| `claim-semantic-eval-summary.json` | 29,343 | `7957642d083800d9f8aa0b46fe4ba1e10dca0379de2753fb7d309f759b0e2a04` |

其他可复核文件：

- 复核集 `evals/datasets/claim-support-review.jsonl`：sha256 `838b026dca152ac73b707e2a6afc0fd3f676c3f335165ccb1e189b67f04b5942`（LF；tmp 中为 CRLF 的同一内容副本，JSON 解析后逐字段相等）。
- 汇总 JSON 的 `config.review_set.sha256` 与该值一致；`config.nli.model_version`、`config.judge`、`review_set_validation`、`metrics`、`baseline_audit` 与 `body_omission_audit` 均在其中。

### 10.4 回退说明

本任务全部为**新增离线能力**，任务 03 本身未改任何现有在线行为；回退是纯删除/还原追加段落，无需迁移或开关：

1. 删除新增文件：`app/claim_semantics.py`、`evals/scripts/claim_semantic_eval.py`、`evals/datasets/claim-support-review.jsonl`、`evals/reports/claim-semantic-evaluation.md`、`tests/test_claim_semantics.py`。
2. 删除生成物：`evals/results/claim-semantic-eval.jsonl`、`evals/results/baseline-claim-audit.jsonl`、`evals/results/claim-semantic-eval-summary.json`（以及本机 staging `tmp/claim-eval/`）。
3. 还原文档：删除 `docs/claim-contract.md` 末尾 “Offline semantic evaluation (non-normative; not part of the V1 online contract)” 章节；删除 `evals/README.md` 末尾 “Claim semantic support evaluation (task 03)” 章节（只删追加部分，保留 lead 其它改动）。
4. 可选清理模型缓存：`E:\LearningForOffer\.cache\huggingface\hub\models--IDEA-CCNL--Erlangshen-Roberta-110M-NLI`（不影响仓库；删除后需重新下载才能跑 NLI）。
5. 任务 03 无需回退在线路径：任务 03 未改 `app/answer.py`、`app/retrieval.py`、`app/config.py`、`app/models.py`、`evals/run_eval.py`、`evals/scripts/build_v1_report.py`、`.env`、`data/` 或历史报告；该任务的在线不变性由 tests/test_claim_semantics.py 的单次 LLM 调用断言与静态 import 守卫验证。任务 01/02 对 `app/answer.py`/`retrieval.py`/`config.py`/`models.py`/`run_eval.py` 的改动属于各自任务范围，不由本任务回退；默认答案仍是“一次答案 LLM 调用 + V1 结构检查”（gate 默认关闭）。
6. 若只是裁判不可用/预算超限：不需要回退代码；重跑时去掉 `--skip-judge` 或提高预算（须重新获得授权）；失败样本会在结果中明确计为未判定。

---

## 附录 A：39 条逐条预测

| ID | 现象 | 金标 | NLI | 裁判 | Claim |
|---|---|---|---|---|---|
| CS01 | numeric_substitution | contradicted | contradicted | contradicted | 5 节点共识组容忍 3 个故障。 |
| CS02 | numeric_substitution | contradicted | supported | contradicted | 无主复制的常见折中是 N=5、W=2、R=2。 |
| CS03 | numeric_substitution | contradicted | insufficient | contradicted | Supported Claim ratio 的回归门槛是 95%。 |
| CS04 | numeric_substitution | contradicted | contradicted | contradicted | Chunk overlap 固定为 100 个字符。 |
| CS05 | numeric_substitution | contradicted | insufficient | contradicted | 应用最多对瞬时模型失败重试 3 次。 |
| CS06 | negation | contradicted | contradicted | contradicted | 最终一致性会自动提供读己之写。 |
| CS07 | negation | contradicted | insufficient | contradicted | CAP 要求系统在一致性、可用性和分区容忍中始终舍弃一个。 |
| CS08 | negation | contradicted | contradicted | contradicted | 三阶段提交可以从根本上解决网络分区问题。 |
| CS09 | negation | contradicted | contradicted | contradicted | Kafka 事务等价于所有外部副作用只执行一次。 |
| CS10 | negation | contradicted | contradicted | contradicted | 缓存是数据的权威来源。 |
| CS11 | negation | contradicted | supported | contradicted | 生产环境已经启用 30 天 Trace 自动清理，OPS-21 提案已替代 appen… |
| CS12 | missing_condition | contradicted | insufficient | contradicted | 健康检查只检查进程存活即可避免慢失败。 |
| CS13 | missing_condition | contradicted | insufficient | contradicted | 共识算法的活性在任何情况下都能保证。 |
| CS14 | numeric_substitution | supported | contradicted | supported | 5 节点容忍 2 个故障，3 节点容忍 1 个故障。 |
| CS15 | negation | supported | contradicted | supported | 没有网络分区时，系统可以同时提供线性一致性和可用性。 |
| CS16 | direct_support | supported | supported | supported | 当 W + R > N 时，读写集合至少有一个副本重叠；但 Quorum 重叠不等于线… |
| CS17 | paraphrase | supported | insufficient | supported | 快照隔离避免脏读和不可重复读，但并发写不同行时可能出现写偏斜。 |
| CS18 | negation | supported | insufficient | supported | 缓存只保存派生数据，数据库仍是权威来源。 |
| CS19 | direct_support | supported | insufficient | supported | 只检查进程存活会继续把流量发给卡死实例。 |
| CS20 | direct_support | supported | insufficient | supported | 分布式锁过期后的旧持有者仍可能写资源，因此资源端需要 fencing token 拒绝… |
| CS21 | direct_support | supported | supported | supported | Kafka 的恰好一次只在消息系统内部边界内成立；调用外部支付或 HTTP 服务时仍需… |
| CS22 | multi_evidence_joint | supported | supported | supported | 至少一次投递可能造成重复处理，Transactional Outbox 的投递器也可能… |
| CS23 | multi_evidence_joint | supported | insufficient | supported | 线性一致性是比顺序一致性更强的单对象实时一致性；顺序一致性不要求遵守跨客户端的真实时间… |
| CS24 | multi_evidence_joint | supported | supported | supported | 分片把数据划分为互不重叠的分区以扩展存储容量和写入吞吐；哈希分片在节点数量变化时会导致… |
| CS25 | direct_support | supported | supported | supported | 确定性证据检查器不得调用第二个语言模型。 |
| CS26 | numeric_substitution | supported | supported | supported | Supported Claim ratio 的回归门槛是 90%，发布目标是 95%。 |
| CS27 | missing_condition | insufficient | insufficient | insufficient | Raft 使用随机选举超时来避免选票分裂。 |
| CS28 | missing_condition | insufficient | insufficient | insufficient | PBFT 可以容忍拜占庭故障。 |
| CS29 | missing_condition | insufficient | insufficient | insufficient | Raft 的默认选举超时是 150 到 300 毫秒。 |
| CS30 | missing_condition | insufficient | insufficient | insufficient | Kafka 使用 ISR（in-sync replicas）机制保证副本同步。 |
| CS31 | missing_condition | insufficient | insufficient | insufficient | 把用户 ID 作为指标标签会把监控存储成本提高 10 倍。 |
| CS32 | missing_condition | insufficient | insufficient | insufficient | 事件 ID 去重记录保留 7 天即可覆盖所有重试窗口。 |
| CS33 | missing_condition | insufficient | contradicted | insufficient | SLO 必须设置为 99.9%。 |
| CS34 | missing_condition | insufficient | insufficient | insufficient | 生成 Claim 时 temperature 为 0。 |
| CS35 | irrelevant_evidence | insufficient | supported | insufficient | 当前默认回答模型是 deepseek-chat。 |
| CS36 | mutual_conflict | insufficient | supported | insufficient | 当前默认回答模型是 deepseek-chat。 |
| CS37 | mutual_conflict | insufficient | supported | insufficient | 当前默认回答模型是 deepseek-reasoner。 |
| CS38 | mutual_conflict | insufficient | insufficient | insufficient | Chunk overlap 固定为 100 个字符。 |
| CS39 | mutual_conflict | insufficient | supported | insufficient | Claim 支持度校验必须调用第二个 LLM judge。 |

> 完整证据 quote、概率、理由、token/成本与证据编号在 `evals/results/claim-semantic-eval.jsonl`；`inline` 截断的 Claim 以复核集 JSONL 全文为准。

## 附录 B：测试与在线不变性

- `tests/test_claim_semantics.py`：共 62 个测试，**61 个通过、1 个 slow 测试默认跳过**（`EVIDENCELAB_RUN_SLOW=1` 时该 smoke test 通过）；覆盖三类判定、数字替换/否定/条件缺失/多段联合支持/冲突、判定失败（加载/调用/JSON/schema/未知证据/空证据/重复 ID/越界概率）、双证据全绑定与联合前提、阈值边界、预算上限、正文遗漏（基线与构造样例）、V1 结构通过但语义矛盾、在线单次 LLM 调用与静态不引用守卫、本地 NLI smoke（可选）。
- 全量 `..\..\venv\Scripts\python.exe -m pytest -q -o addopts=''`：**324 passed, 1 skipped**（39.6s；包含原有测试、lead/task-02 新增测试与评审修复新增的 8 个测试；唯一 skip 为上述 slow smoke）。新增测试未引入失败。
- 在线调用次数不变的证据：`test_default_answer_path_uses_one_llm_call_and_no_semantic_evaluator`（fake LLM 只被调用 1 次、token 用量仅来自答案模型）与 `test_online_modules_do_not_import_offline_semantics`（`app.answer`、`app.retrieval`、`app.llm` 不引用离线模块）。
