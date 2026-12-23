# Week 4 Evaluation Baseline

Run date: 2026-09-27

Corpus:

- `README.md`
- `docs/architecture.md`

Configuration:

- Embedding model: `BAAI/bge-small-zh-v1.5`
- Answer model: `deepseek-chat`
- Candidate pool: `20` chunks before reranking
- Candidate retrieval: `top_k=5`
- Selected context: `context_k=3`
- Questions: `20`

Scoring is strict: an answerable question passes only when it returns an
answer with citations that cover every expected source and heading. An
unanswerable question passes only when it returns the shared refusal and
no citations.

## Summary

| ID | Category | Result |
|---|---|---|
| E01 | single_fact | PASS |
| E02 | single_fact | PASS |
| E03 | single_fact | PASS |
| E04 | single_fact | PASS |
| E05 | cross_chunk | PASS |
| E06 | cross_chunk | PASS |
| E07 | constrained | PASS |
| E08 | constrained | PASS |
| E09 | unanswerable | PASS |
| E10 | unanswerable | PASS |
| E11 | single_fact | PASS |
| E12 | cross_chunk | FAIL |
| E13 | cross_chunk | FAIL |
| E14 | cross_chunk | PASS |
| E15 | constrained | FAIL |
| E16 | constrained | PASS |
| E17 | constrained | PASS |
| E18 | unanswerable | PASS |
| E19 | unanswerable | PASS |
| E20 | unanswerable | PASS |

## Metrics

- Overall: 17/20 passed
- Answerable: 12/15 passed
- Unanswerable: 5/5 passed
- Category pass rates: `constrained` 4/5, `cross_chunk` 3/5, `single_fact` 5/5, `unanswerable` 5/5
- Total tokens: 12,984
- Estimated cost: ¥0.03271
- Average latency: 941.0 ms
- Retrieval or answer errors: 0
- Unit tests: 54 passed

## Failed Cases

- `E12`: expected evidence not cited: docs/architecture.md > Data flow
- `E13`: expected evidence not cited: docs/architecture.md > Core invariants
- `E15`: answerable question was refused; no citations returned; expected evidence not cited: docs/architecture.md > API contract > POST /api/v1/answer

## Outputs

### E01 PASS

Question: 向量检索默认返回多少个候选 Chunk，其中有多少个会进入回答上下文？

Expected: 默认返回 5 个候选 Chunk，选择前 3 个作为回答上下文。

Answer: 向量检索默认返回 5 个候选 Chunk，其中选择前 3 个作为回答上下文 [C1]。

Citations:

- README.md > EvidenceLab > 当前状态

### E02 PASS

Question: POST /api/v1/retrieve 返回什么结果？

Expected: 返回按排名排列的 RetrievalHit，并返回用于追踪本次检索的 trace_id。

Answer: POST /api/v1/retrieve 返回排序后的 RetrievalHit 值以及一个 trace_id [C2]。

Citations:

- architecture.md > EvidenceLab architecture > API contract > `POST /api/v1/retrieve`

### E03 PASS

Question: Week 4 如何存储完整的检索与回答 Trace？

Expected: Trace 以 canonical JSON 形式存入 SQLite，并在结束前写入答案、已校验引用、token 用量、估算成本和延迟等信息。

Answer: Week 4 将完整的检索与回答 Trace 以规范 JSON 形式存储在 SQLite 中 [C2]。每次检索或回答都会写入完整的 `RetrievalTrace` [C1]。

Citations:

- README.md > EvidenceLab > 当前状态
- architecture.md > EvidenceLab architecture > Data flow

### E04 PASS

Question: POST /api/v1/answer 的响应契约包含哪些内容？

Expected: 包含 answer 文本、Chunk 级 citations、trace 标识、模型名称、延迟、token 用量和估算成本。

Answer: POST /api/v1/answer 返回 AnswerResponse，包含：answer text、chunk-level citations、trace identifier、model name、latency、token usage and estimated cost [C1]。此外，当所选上下文不支持问题时，该端点必须返回明确的证据不足响应 [C1]。

Citations:

- architecture.md > EvidenceLab architecture > API contract > `POST /api/v1/answer`

### E05 PASS

Question: 当前如何导入文档，以及重复导入相同来源和内容时会不会生成额外 Chunk？

Expected: 当前文档导入通过 CLI 完成，POST /api/v1/ingest 计划在 Day 7 接入；相同来源和内容具备幂等性，不会生成额外 Chunk。

Answer: 文档导入当前通过 CLI 完成 [C2]。重复导入相同来源和内容时不会生成额外 Chunk，因为重复内容是幂等的：相同的来源和内容不会创建额外的 chunk [C1]。

Citations:

- architecture.md > EvidenceLab architecture > Core invariants
- README.md > EvidenceLab > 接口

### E06 PASS

Question: EvidenceLab 为什么不是普通文档聊天页，以及 Claim 级证据验证要到哪个阶段完成？

Expected: 它要求说明回答了哪些 Claim、每个 Claim 由哪些真实 Chunk 支撑；Week 4 只完成检索和回答基础，Claim 级证据验证与实验台安排在 Week 5-6。

Answer: EvidenceLab 的目标不是提供一个普通文档聊天页，而是让每条回答都能回答三个问题：回答了哪些 Claim、每个 Claim 由哪些真实 Chunk 支撑、换一套 Chunk 或检索策略后效果是否真的提升 [C1]。Claim 级证据验证要到 Week 5-6 完成 [C2]。

Citations:

- README.md > EvidenceLab
- architecture.md > EvidenceLab architecture > Scope

### E07 PASS

Question: 在 Week 4 的 POST /api/v1/answer 契约里，当选中的上下文不支持问题时，允许模型自由补充外部知识吗？

Expected: 不允许。接口必须返回明确的证据不足响应。

Answer: 不允许。当所选上下文不支持问题时，该端点必须返回明确的证据不足响应 [C1]；空检索结果会直接返回明确拒绝，无需 API key 或调用模型 [C1]。此外，系统会拒绝无证据回答和无法映射的伪造引用 [C2]。

Citations:

- architecture.md > EvidenceLab architecture > API contract > `POST /api/v1/answer`
- README.md > EvidenceLab > 当前状态

### E08 PASS

Question: 在 Week 4 内，检索和回答 Trace 是否允许被后续答案覆盖更新？

Expected: 不允许覆盖更新；Week 4 的检索和回答 Trace 采用 append-only 方式。

Answer: 不允许。检索和回答 Trace 在 Week 4 内是 append-only 的 [C1]。

Citations:

- architecture.md > EvidenceLab architecture > Core invariants

### E09 PASS

Question: EvidenceLab 当前使用哪个 PDF OCR 引擎，并支持哪些扫描件语言？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Citations:

- none

### E10 PASS

Question: 项目使用的 Chroma 具体版本号以及升级计划是什么？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Citations:

- none

### E11 PASS

Question: GET /api/v1/health 返回什么信息？

Expected: 返回应用状态和配置的数据目录。

Answer: GET /api/v1/health 返回应用状态（application status）和配置的数据目录（configured data directory）[C1]。

Citations:

- architecture.md > EvidenceLab architecture > API contract > `GET /api/v1/health`

### E12 FAIL

Question: 从 Markdown/TXT 输入到带引用回答，EvidenceLab 的主链路依次经过哪些主要阶段？

Expected: Loader 规范化文本并计算文件哈希，Heading-aware Chunker 生成确定性的、带字符偏移的 Chunk；元数据和向量分别持久化到 SQLite 与 Chroma；检索后只把选中的证据交给 DeepSeek，最终返回回答与引用并保存 RetrievalTrace。

Answer: 根据证据，EvidenceLab 的主链路依次经过：Markdown/TXT -> Loader -> Heading-aware Chunker -> SQLite metadata + Chroma embeddings -> Vector retrieval -> DeepSeek answer -> Chunk-level citations + RetrievalTrace -> Regression evaluation [C3]。当前状态也确认检索、回答和 Trace 主链路已经接通，包括 Markdown/TXT 导入、标题感知分块、SQLite 元数据和 Chroma 向量持久化，向量检索默认返回 5 个候选并选择前 3 个作为回答上下文，DeepSeek 回答要求 JSON 输出并返回真实 Chunk 级引用，以及每次检索或回答都会写入完整 RetrievalTrace [C1]。

Citations:

- README.md > EvidenceLab > 当前状态
- README.md > EvidenceLab > 预期链路

Failure reason: expected evidence not cited: docs/architecture.md > Data flow

### E13 FAIL

Question: 文档元数据和向量分别存在哪里，Week 4 的 Trace 是否允许原地覆盖？

Expected: 文档与 Chunk 元数据存入 SQLite，embedding 存入 Chroma；Week 4 的检索和回答 Trace 采用 append-only，不允许原地覆盖。

Answer: 文档元数据存储在 SQLite 中，向量存储在 Chroma 中 [C1][C2]。Week 4 的 Trace 以规范 JSON 形式存储在 SQLite 中 [C2][C3]，但现有证据未说明是否允许原地覆盖。

Citations:

- README.md > EvidenceLab > 当前状态
- architecture.md > EvidenceLab architecture > Data flow
- architecture.md > EvidenceLab architecture > Data flow

Failure reason: expected evidence not cited: docs/architecture.md > Core invariants

### E14 PASS

Question: Chunk 和引用字符范围采用什么区间语义，而无法映射到已存 Chunk 的引用会怎样？

Expected: Chunk 和引用偏移采用半开字符区间；无法映射到已存 Chunk 的引用会被拒绝。

Answer: Chunk 和引用字符范围采用半开区间（half-open character ranges）语义 [C3]。无法映射到已存 Chunk 的引用会被引用校验拒绝 [C2]，系统拒绝无证据回答和无法映射的伪造引用 [C1]。

Citations:

- README.md > EvidenceLab > 当前状态
- architecture.md > EvidenceLab architecture > Data flow
- architecture.md > EvidenceLab architecture > Core invariants

### E15 FAIL

Question: 当向量检索没有任何命中结果时，系统必须调用 DeepSeek 才能生成拒答吗？

Expected: 不需要。检索结果为空时会返回明确的证据不足响应，不要求 API key，也不发起模型调用。

Answer: 现有资料不足以回答该问题。

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/architecture.md > API contract > POST /api/v1/answer

### E16 PASS

Question: 回答模型能看到所有候选 Chunk，还是只能看到选中的证据？

Expected: 只能看到选中的证据；AnswerService 只把 selected evidence 发送给模型。

Answer: 回答模型只能看到选中的证据，而不是所有候选 Chunk。检索默认返回 5 个候选，但选择前 3 个作为回答上下文 [C1]；回答服务只将选中的证据发送给模型 [C3]。

Citations:

- README.md > EvidenceLab > 当前状态
- architecture.md > EvidenceLab architecture > Data flow

### E17 PASS

Question: 引用是否允许只指向来源文件名，而不解析到已有的 Chunk？

Expected: 不允许；每条引用都必须解析到已有的 Chunk 和来源。

Answer: 不允许。证据明确要求引用必须解析到已有的 Chunk 和来源："A citation must always resolve to an existing chunk and source." [C1]；同时引用校验会拒绝任何无法映射到已存储 Chunk 的引用："Citation validation rejects any citation that cannot be mapped to a stored chunk." [C2]。因此只指向来源文件名而不解析到已有 Chunk 的引用不符合该要求。

Citations:

- architecture.md > EvidenceLab architecture > Core invariants
- architecture.md > EvidenceLab architecture > Data flow

### E18 PASS

Question: EvidenceLab 的生产部署平台、SLA 和灾备策略是什么？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Citations:

- none

### E19 PASS

Question: 项目中的 BAAI/bge-small-zh-v1.5 是用哪一套领域中文语料微调的，训练轮数是多少？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Citations:

- none

### E20 PASS

Question: 项目在压力测试中支持多少并发用户，检索服务的实测 p95 延迟是多少？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Citations:

- none

Raw outputs, retrieval hits, citations, token usage, and trace IDs are
stored in `evals/results/baseline.jsonl`.
