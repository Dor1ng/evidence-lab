# 任务 11 · 实验与简历数字复核

[机器可读汇总](recomputed/summary.json) 保存输入文件、配置快照、原始 SHA-256、Git 版本、当前未提交文件状态、源码哈希、审计机器和 Python 版本。历史未记录的机器和未提交差异无法回填。表中每行链接到逐题判定，凭 id 与 trace_id 可在汇总的 sources 中复查原始输入。未修改简历和历史报告。

## 原指标与新指标

| 数据 | 候选前五章节命中 | 候选原文命中 | 入模章节命中 | 入模原文命中 | 严格通过 | 引用在选中片段中 | 结构 supported |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Week 6 r0](recomputed/week6-pool-20-linear-w50-ctx5-r0.jsonl) | 27/48 | 23/48 | 27/48 | 23/48 | 33/50 | 45/45 | 68/68 |
| [Week 6 r1](recomputed/week6-pool-20-linear-w50-ctx5-r1.jsonl) | 27/48 | 23/48 | 27/48 | 23/48 | 33/50 | 46/46 | 69/69 |
| [Week 6 r2](recomputed/week6-pool-20-linear-w50-ctx5-r2.jsonl) | 27/48 | 23/48 | 27/48 | 23/48 | 33/50 | 45/45 | 69/69 |
| [Sprint 向量召回加线性重排](recomputed/sprint-vector.jsonl) | 16/36 | 15/36 | 14/36 | 14/36 | 仅检索 | — | — |
| [Sprint 混合方案](recomputed/sprint-hybrid.jsonl) | 31/36 | 30/36 | 24/36 | 23/36 | 仅检索 | — | — |
| [01 纯向量](recomputed/01-vector.jsonl) | 15/36 | 14/36 | 15/36 | 14/36 | 仅检索 | — | — |
| [01 混合线性](recomputed/01-linear.jsonl) | 31/36 | 30/36 | 31/36 | 30/36 | 仅检索 | — | — |
| [02 开发与冻结题合并](recomputed/02-linear-full.jsonl) | 39/48 | 38/48 | 39/48 | 38/48 | 38/50 | 64/64 | 94/94 |
| [新留出题首轮](recomputed/blind-details.jsonl) | 5/8 | 5/8 | 4/8 | 4/8 | 仅检索 | — | — |

### 数字来源和可比性

- Week 6 的三份源文件是 R 的 evals/results/week6-pool-20-linear-w50-ctx5-r{0,1,2}.jsonl。候选池 20，线性权重各 0.5，top_k 与 context_k 均为 5。对照[当时的报告](../week6-context-k-and-default-strategy.md)可以复算这些数字。原始配置的题集哈希与当前题集不同，E01 和 E06 的问题文本也变了。旧题集完整字节快照未确认，当前复算以 ID 对齐现有标注，无法证明历史环境完全相同。45/45 与 68/68 同时成立的只有第 1 轮。
- Sprint 的两份源文件在根目录 archive/evidence-lab/history-20261217.zip 内的 output/evidence-lab-sprint-final/retrieval-vector.jsonl 和 retrieval-dev.jsonl。审计先比对归档 CSV 中的 SHA-256。固定开发集 35 题、36 项证据，语料哈希前缀 883fc5，context_k=3。两臂均使用线性重排和上下文去重，区别包括启用词法召回、来源惩罚从 0 调到 0.05。不能把差额单独归因于去重。
- 01 的源文件是 task01-dev-vector-only.jsonl 与 task01-dev-linear.jsonl。题集相同，语料哈希前缀 544175，context_k=5。15/36 的向量臂采用 rerank_mode=none。和 Sprint 16/36 同时存在重排及语料差异，无法单独归因于算法退化。
- 39/48 可由 task02-full-dev-vector-gateoff.jsonl 的 31/36 与 task02-full-test-vector-gateoff.jsonl 的 8/12 合并复核。两者均使用混合线性检索、关闭门控。名称中的 vector 指门控分数来源，不能据此判为纯向量检索。仅能证明这一组记录复现该数值，不能判定简历最初引用了哪份文件。
- 历史全量 50 题用于 context_k 的选择，后拆出的 15 题与历史调参题存在交集。因此旧数字按历史回归报告。新建[独立题集](../../datasets/holdout-v2.jsonl)共 10 题，8 项目标证据和 2 道无答案题。使用独立 6 文档、70 片段快照，锁定 20/5/3、FTS5、线性各 0.5、门控关闭后首次仅测检索。[原始结果](blind.jsonl)中 B01、B02、B07 未进前五，B05 进入前五但未进入上下文。后续[三轮在线复测](online11.json)均严格通过 6/10，每轮两道无答案题均正确拒答。样本小且集中在两份文档，仅用于诊断。不要再用此题集调参后宣称独立验收。[双语检索同题回归](online12.json)三轮均为 9/10，B06 退化。

### 复算口径及边界

[审计程序](../../scripts/evidence_audit.py) 检查 ID 重复、遗漏、多余、开发与测试交集、同文件配置以及题目漂移。先按 ID 对齐，再调用[原评测函数](../../scripts/build_v1_report.py)中的 calculate_recall_at_5、score_result、calculate_citation_validity、calculate_supported_claim_ratio。旧召回计算来源和章节，分母为证据项数。新增原文覆盖还要求去空白后的预期引文出现在同一命中正文中。selected_hits 只表示选择了哪些上下文。严格通过沿用原来的回答、拒答、引用和错误规则。逐题 stages 可能并列，表示诊断线索，不证明唯一根因。

第一轮 Week 6 中，33 道可回答题有 7 道被拒，17 道不可回答题有 14 道拒答。按逐题原始 expected_answer 对照实际答案，本次 AI 复核要求关键事实完整，20/33 达标。7 道未回答，E05、E06、E26、E28、E31、E36 缺关键信息。复核意见保存在脚本的 INCOMPLETE 与逐题 fact_reason 中，绑定到 r0 文件哈希。这是 AI 复核，未经过独立人工标注。

同轮 68 条论断在结构上全部通过。另用[本地语义评测](../../scripts/audit_semantics.py)对每条论断绑定的原文做 NLI，[逐条结果](nli-r0.jsonl)为支持 54、证据不足 9、矛盾 5。自动支持率 54/68。该模型在[任务 03](../claim-semantic-evaluation.md)上和 AI 标签仅 20/39 一致，不能据此断言 14 条论断真的错误。后两轮未重做语义或事实复核。

## 复现

从 R 目录执行，所有输出换用新目录。需要本地原始结果、归档与离线模型缓存。历史报告数字复核使用已保存的 r0 NLI 标签和盲测结果，后两组命令单独重复推理。禁止将重复结果覆盖初次记录。

```powershell
$py = '.\venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:HF_HOME = (Resolve-Path '..\..\.cache\huggingface').Path
$env:OMP_NUM_THREADS = '4'
& $py -m evals.scripts.evidence_audit --out .runtime/audit-repeat
& $py -m evals.scripts.audit_semantics evals/results/week6-pool-20-linear-w50-ctx5-r0.jsonl .runtime/audit-repeat/nli.jsonl
& $py -m evals.scripts.prepare_v1_corpus --data-dir .runtime/holdout-repeat --collection holdout-v2
& $py -m evals.run_eval --data-dir .runtime/holdout-repeat --collection holdout-v2 --split blind --retrieval-only --candidate-pool-size 20 --context-k 3 --rerank-mode linear --vector-weight 0.5 --lexical-weight 0.5 --retrieval-index-mode fts --no-evidence-gate --output .runtime/audit-repeat/blind.jsonl --experiment-name holdout-v2
```

## 简历候选文案

- 在同一 35 题开发集与固定语料上，以向量召回加线性重排为对照，加入词法补召回与来源多样性惩罚后，按证据来源和章节计算的 Recall@5 从 16/36 提高到 31/36。
- 建立 50 题历史回归，在固定策略下连续三轮严格通过 33/50。首轮 45/45 条引用指向选中片段，68/68 条论断通过结构映射校验。另行评测引用原文对论断的语义支持。
- 后续混合检索配置在同一套历史题的开发和测试分区合并后命中 39/48 项预期证据。该结果不能表述为全新问题上的泛化率。
