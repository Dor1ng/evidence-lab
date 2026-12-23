# Week 6 Pool-20 Linear Repeat 0

Run date: 2026-10-13

Corpus:

- `README.md`
- `docs/architecture.md`
- `docs/product-requirements.md`
- `docs/retrieval-design.md`
- `docs/evaluation-guide.md`
- `docs/operations-runbook.md`

Configuration:

- Embedding model: `BAAI/bge-small-zh-v1.5`
- Answer model: `deepseek-chat`
- Candidate pool: `20` chunks before reranking
- Candidate retrieval: `top_k=5`
- Selected context: `context_k=3`
- Rerank mode: `linear`
- Rerank weights: `vector=0.4`, `lexical=0.6`
- RRF k: `60`
- Collection: `week6-v1`
- Questions: `50`

Scoring is strict: an answerable question passes only when it returns an
answer whose citations cover every expected source and heading. An
unanswerable or conflicting question passes only when it returns the
shared refusal and no citations.

## Summary

| ID | Category | Result |
|---|---|---|
| E01 | single_fact | PASS |
| E02 | single_fact | PASS |
| E03 | single_fact | PASS |
| E04 | single_fact | PASS |
| E05 | cross_chunk | FAIL |
| E06 | cross_chunk | PASS |
| E07 | constrained | PASS |
| E08 | constrained | FAIL |
| E09 | unanswerable | PASS |
| E10 | unanswerable | PASS |
| E11 | single_fact | PASS |
| E12 | cross_chunk | PASS |
| E13 | cross_chunk | PASS |
| E14 | cross_chunk | PASS |
| E15 | constrained | FAIL |
| E16 | constrained | FAIL |
| E17 | constrained | PASS |
| E18 | unanswerable | PASS |
| E19 | unanswerable | PASS |
| E20 | unanswerable | PASS |
| E21 | single_fact | FAIL |
| E22 | single_fact | PASS |
| E23 | single_fact | FAIL |
| E24 | single_fact | PASS |
| E25 | single_fact | PASS |
| E26 | cross_chunk | FAIL |
| E27 | cross_chunk | FAIL |
| E28 | cross_chunk | FAIL |
| E29 | cross_chunk | PASS |
| E30 | cross_chunk | FAIL |
| E31 | cross_chunk | FAIL |
| E32 | cross_chunk | FAIL |
| E33 | constrained | FAIL |
| E34 | constrained | PASS |
| E35 | constrained | PASS |
| E36 | constrained | FAIL |
| E37 | constrained | FAIL |
| E38 | conflict | FAIL |
| E39 | conflict | FAIL |
| E40 | single_fact | PASS |
| E41 | conflict | PASS |
| E42 | conflict | PASS |
| E43 | conflict | PASS |
| E44 | conflict | FAIL |
| E45 | conflict | FAIL |
| E46 | unanswerable | PASS |
| E47 | unanswerable | PASS |
| E48 | unanswerable | PASS |
| E49 | unanswerable | PASS |
| E50 | unanswerable | PASS |

## Metrics

- Strict pass rate: 31/50 (62.00%)
- Answerable: 18/33 passed
- Unanswerable/conflict: 13/17 passed
- Category pass rates: `conflict` 3/7, `constrained` 4/10, `cross_chunk` 5/12, `single_fact` 9/11, `unanswerable` 10/10
- Recall@5: 27/48 (56.25%)
- Citation validity: 37/37 (100.00%)
- Supported Claim ratio: 57/57 (100.00%)
- Total tokens: 40,625
- Estimated cost: ¥0.10563
- Average cost per question: ¥0.00211
- Average latency: 1136.2 ms
- p95 latency: 2350.0 ms
- Retrieval or answer errors: 0
- Unit tests: 129 passed

## Failed Cases

- `E05`: expected evidence not cited: README.md > 接口
- `E08`: answerable question was refused; no citations returned; expected evidence not cited: docs/architecture.md > Core invariants
- `E15`: answerable question was refused; no citations returned; expected evidence not cited: docs/architecture.md > API contract > POST /api/v1/answer
- `E16`: expected evidence not cited: docs/architecture.md > Data flow
- `E21`: answerable question was refused; no citations returned; expected evidence not cited: docs/product-requirements.md > V1 requirements
- `E23`: answerable question was refused; no citations returned; expected evidence not cited: docs/operations-runbook.md > Cost controls, docs/operations-runbook.md > Cost controls
- `E26`: expected evidence not cited: docs/retrieval-design.md > Hybrid reranking, docs/retrieval-design.md > Context selection
- `E27`: answerable question was refused; no citations returned; expected evidence not cited: docs/retrieval-design.md > Claim mapping, docs/retrieval-design.md > Claim mapping
- `E28`: answerable question was refused; no citations returned; expected evidence not cited: docs/product-requirements.md > User workflow, docs/operations-runbook.md > Storage
- `E30`: answerable question was refused; no citations returned; expected evidence not cited: docs/evaluation-guide.md > Scoring rules, docs/evaluation-guide.md > Scoring rules
- `E31`: answerable question was refused; no citations returned; expected evidence not cited: docs/product-requirements.md > Conflict policy, docs/evaluation-guide.md > Scoring rules
- `E32`: answerable question was refused; no citations returned; expected evidence not cited: docs/product-requirements.md > V1 requirements, docs/retrieval-design.md > Failure behavior
- `E33`: answerable question was refused; no citations returned; expected evidence not cited: docs/operations-runbook.md > Security boundary, docs/operations-runbook.md > Security boundary
- `E36`: answerable question was refused; no citations returned; expected evidence not cited: docs/evaluation-guide.md > Scoring rules
- `E37`: answerable question was refused; no citations returned; expected evidence not cited: docs/operations-runbook.md > Cost controls, docs/operations-runbook.md > Failure handling
- `E38`: unanswerable question did not use refusal text; unanswerable question returned citations
- `E39`: unanswerable question did not use refusal text; unanswerable question returned citations
- `E44`: unanswerable question did not use refusal text; unanswerable question returned citations
- `E45`: unanswerable question did not use refusal text; unanswerable question returned citations

## Outputs

### E01 PASS

Question: 向量检索默认从多少个原始候选 Chunk 中重排，对外返回多少个命中，其中多少个进入回答上下文？

Expected: 默认从 20 个原始候选 Chunk 中重排，对外返回前 5 个命中，其中前 3 个进入回答上下文。

Answer: 向量检索默认从 20 个原始候选 Chunk 中重排，对外返回前 5 个命中，其中前 3 个进入回答上下文 [C1]。

Claims:

- 向量检索默认从 20 个原始候选中重排，对外返回前 5 个命中，其中前 3 个进入回答上下文。 [C1] (supported)

Citations:

- README.md > EvidenceLab > 当前状态

### E02 PASS

Question: POST /api/v1/retrieve 返回什么结果？

Expected: 返回按排名排列的 RetrievalHit，并返回用于追踪本次检索的 trace_id。

Answer: POST /api/v1/retrieve 返回排序后的 RetrievalHit 值和一个 trace_id。[C1]

Claims:

- POST /api/v1/retrieve 返回排序后的 RetrievalHit 值和一个 trace_id。 [C1] (supported)

Citations:

- docs/architecture.md > EvidenceLab architecture > API contract > `POST /api/v1/retrieve`

### E03 PASS

Question: Week 4 如何存储完整的检索与回答 Trace？

Expected: Trace 以 canonical JSON 形式存入 SQLite，并在结束前写入答案、已校验引用、token 用量、估算成本和延迟等信息。

Answer: Week 4 将 trace 以 canonical JSON 形式存储在 SQLite 中 [C1]。一个 trace 从候选和选中的 hits 开始，随后以 answer、已验证的 citations、token usage、估算成本和延迟进行最终化 [C1]。

Claims:

- Week 4 将 trace 以 canonical JSON 形式存储在 SQLite 中。 [C1] (supported)
- 一个 trace 从候选和选中的 hits 开始，随后以 answer、已验证的 citations、token usage、估算成本和延迟进行最终化。 [C1] (supported)

Citations:

- docs/architecture.md > EvidenceLab architecture > Data flow

### E04 PASS

Question: POST /api/v1/answer 的响应契约包含哪些内容？

Expected: 包含 answer 文本、Chunk 级 citations、trace 标识、模型名称、延迟、token 用量和估算成本。

Answer: `POST /api/v1/answer` 返回 `AnswerResponse`，包含 answer text、chunk-level citations、trace identifier、model name、latency、token usage 和 estimated cost [C2]。响应还包含带有已验证证据链接的结构化 Claims [C2]。当所选上下文不支持问题时，该端点必须返回明确的证据不足响应 [C2]。V1 字段与拒绝契约记录在 claim-contract.md 中 [C2]。

Claims:

- `POST /api/v1/answer` 返回 `AnswerResponse`，包含 answer text、chunk-level citations、trace identifier、model name、latency、token usage 和 estimated cost。 [C2] (supported)
- 该响应还包含带有已验证证据链接的结构化 Claims。 [C2] (supported)
- 当所选上下文不支持问题时，该端点必须返回明确的证据不足响应。 [C2] (supported)
- V1 字段与拒绝契约记录在 claim-contract.md 中。 [C2] (supported)

Citations:

- docs/architecture.md > EvidenceLab architecture > API contract > `POST /api/v1/answer`

### E05 FAIL

Question: 当前如何导入文档，以及重复导入相同来源和内容时会不会生成额外 Chunk？

Expected: CLI 与 POST /api/v1/ingest 都可以导入文档；相同来源和内容具备幂等性，不会生成额外 Chunk。

Answer: 当前可以通过 `POST /api/v1/ingest` 接口导入文档，该接口使用 multipart 上传方式将一个 Markdown 或 TXT 文件导入到指定 collection 中，其中 `file` 为必填上传项，`collection` 为可选表单字段，默认值为 `default` [C2]。接口会将上传文件写入临时文件，并交给与 CLI 相同的 `IngestService` 处理，原始文件名会成为文档 source [C2]。重复导入相同来源和内容的文件时，该上传会被跳过 [C2]；相同 source 和 content 不会创建额外的 chunk，重复内容是幂等的 [C1]。

Claims:

- 当前可以通过 `POST /api/v1/ingest` 接口导入文档，该接口使用 multipart 上传方式将一个 Markdown 或 TXT 文件导入到指定 collection 中，其中 `file` 为必填上传项，`collection` 为可选表单字段，默认值为 `default`。 [C2] (supported)
- 接口会将上传文件写入临时文件，并交给与 CLI 相同的 `IngestService` 处理，原始文件名会成为文档 source。 [C2] (supported)
- 重复导入相同来源和内容的文件时，该上传会被跳过。 [C2] (supported)
- 相同 source 和 content 不会创建额外的 chunk，重复内容是幂等的。 [C1] (supported)

Citations:

- docs/architecture.md > EvidenceLab architecture > API contract > `POST /api/v1/ingest`
- docs/architecture.md > EvidenceLab architecture > Core invariants

Failure reason: expected evidence not cited: README.md > 接口

### E06 PASS

Question: EvidenceLab 为什么不是普通文档聊天页，以及 Claim 级证据验证要到哪个阶段完成？

Expected: 它要求说明回答了哪些 Claim、每个 Claim 由哪些真实 Chunk 支撑；Week 4 只完成检索和回答基础，Claim 级证据验证与实验台安排在 Week 5-6。

Answer: EvidenceLab 不是普通文档聊天页，因为它的目标不是提供一个普通文档聊天页，而是让每条回答都能回答三个问题：回答了哪些 Claim、每个 Claim 由哪些真实 Chunk 支撑、换一套 Chunk 或检索策略后效果是否真的提升 [C1]。Claim 级证据验证在 Week 5 完成，Week 5 已把回答从 Chunk 级引用推进到 Claim 级证据映射 [C2]，并添加了 Claim 级证据映射、确定性证据检查器、单页 Web UI 和 Trace 回放端点 [C3]。

Claims:

- EvidenceLab 的目标不是提供一个普通文档聊天页，而是让每条回答都能回答三个问题：回答了哪些 Claim、每个 Claim 由哪些真实 Chunk 支撑、换一套 Chunk 或检索策略后效果是否真的提升。 [C1] (supported)
- Week 5 已把回答从 Chunk 级引用推进到 Claim 级证据映射。 [C2] (supported)
- Week 5 添加了 Claim 级证据映射、确定性证据检查器、单页 Web UI 和 Trace 回放端点。 [C3] (supported)

Citations:

- README.md > EvidenceLab
- README.md > EvidenceLab > 当前状态
- docs/architecture.md > EvidenceLab architecture > Scope

### E07 PASS

Question: 在 Week 4 的 POST /api/v1/answer 契约里，当选中的上下文不支持问题时，允许模型自由补充外部知识吗？

Expected: 不允许。接口必须返回明确的证据不足响应。

Answer: 不允许。当所选上下文不支持问题时，answer 端点必须返回明确的证据不足响应 [C1]。

Claims:

- 当所选上下文不支持问题时，answer 端点必须返回明确的证据不足响应。 [C1] (supported)

Citations:

- docs/architecture.md > EvidenceLab architecture > API contract > `POST /api/v1/answer`

### E08 FAIL

Question: 在 Week 4 内，检索和回答 Trace 是否允许被后续答案覆盖更新？

Expected: 不允许覆盖更新；Week 4 的检索和回答 Trace 采用 append-only 方式。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/architecture.md > Core invariants

### E09 PASS

Question: EvidenceLab 当前使用哪个 PDF OCR 引擎，并支持哪些扫描件语言？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E10 PASS

Question: 项目使用的 Chroma 具体版本号以及升级计划是什么？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E11 PASS

Question: GET /api/v1/health 返回什么信息？

Expected: 返回应用状态和配置的数据目录。

Answer: GET /api/v1/health 返回应用状态和配置的数据目录。[C1]

Claims:

- GET /api/v1/health 返回应用状态和配置的数据目录。 [C1] (supported)

Citations:

- docs/architecture.md > EvidenceLab architecture > API contract > `GET /api/v1/health`

### E12 PASS

Question: 从 Markdown/TXT 输入到带引用回答，EvidenceLab 的主链路依次经过哪些主要阶段？

Expected: Loader 规范化文本并计算文件哈希，Heading-aware Chunker 生成确定性的、带字符偏移的 Chunk；元数据和向量分别持久化到 SQLite 与 Chroma；检索后只把选中的证据交给 DeepSeek，最终返回回答与引用并保存 RetrievalTrace。

Answer: 从 Markdown/TXT 输入到带引用回答，EvidenceLab 的主链路依次为：Markdown/TXT 输入后，先经过 Loader，再经过标题感知分块器（Heading-aware Chunker），随后写入 SQLite 元数据并生成 Chroma 向量嵌入，接着进行向量检索，再由 DeepSeek 生成回答，最后输出 Chunk 级引用和 RetrievalTrace，并进入回归评估 [C2]。其中，Loader 负责规范化源文本并计算文件哈希 [C1]；分块器生成确定性的、标题感知的、带字符偏移的块 [C1]；SQLite 存储文档和块元数据，Chroma 存储嵌入 [C1]；检索返回排序后的命中并记录候选分数 [C1]；回答服务只将选中的证据发送给模型 [C1]；引用验证会拒绝任何无法映射到已存储块的引用 [C1]；完整的检索和回答路径会持久化为 RetrievalTrace [C1]。

Claims:

- 从 Markdown/TXT 输入到带引用回答的主链路依次为：Markdown/TXT -> Loader -> Heading-aware Chunker -> SQLite metadata + Chroma embeddings -> Vector retrieval -> DeepSeek answer -> Chunk-level citations + RetrievalTrace -> Regression evaluation。 [C2] (supported)
- Loader 负责规范化源文本并计算文件哈希。 [C1] (supported)
- 分块器生成确定性的、标题感知的、带字符偏移的块。 [C1] (supported)
- SQLite 存储文档和块元数据，Chroma 存储嵌入。 [C1] (supported)
- 检索返回排序后的命中并记录候选分数。 [C1] (supported)
- 回答服务只将选中的证据发送给模型。 [C1] (supported)
- 引用验证会拒绝任何无法映射到已存储块的引用。 [C1] (supported)
- 完整的检索和回答路径会持久化为 RetrievalTrace。 [C1] (supported)

Citations:

- README.md > EvidenceLab > 预期链路
- docs/architecture.md > EvidenceLab architecture > Data flow

### E13 PASS

Question: 文档元数据和向量分别存在哪里，Week 4 的 Trace 是否允许原地覆盖？

Expected: 文档与 Chunk 元数据存入 SQLite，embedding 存入 Chroma；Week 4 的检索和回答 Trace 采用 append-only，不允许原地覆盖。

Answer: 文档和分块元数据存储在 SQLite 中，向量嵌入存储在 Chroma 中 [C2]。Week 4 的检索和回答 Trace 是仅追加的，不允许原地覆盖 [C1]。

Claims:

- SQLite 存储文档和分块元数据，Chroma 存储嵌入向量。 [C2] (supported)
- 在 Week 4 期间，检索和回答 Trace 是仅追加的。 [C1] (supported)

Citations:

- docs/architecture.md > EvidenceLab architecture > Data flow
- docs/architecture.md > EvidenceLab architecture > Core invariants

### E14 PASS

Question: Chunk 和引用字符范围采用什么区间语义，而无法映射到已存 Chunk 的引用会怎样？

Expected: Chunk 和引用偏移采用半开字符区间；无法映射到已存 Chunk 的引用会被拒绝。

Answer: Chunk 和引用字符范围采用半开区间（half-open character ranges）语义 [C2]。无法映射到已存 Chunk 的引用会被引用校验拒绝 [C3]，系统也会拒绝无法映射的伪造引用 [C1]。

Claims:

- Chunk 和引用字符范围采用半开区间语义。 [C2] (supported)
- 引用校验会拒绝任何无法映射到已存 Chunk 的引用。 [C3] (supported)
- 系统会拒绝无法映射的伪造引用。 [C1] (supported)

Citations:

- docs/architecture.md > EvidenceLab architecture > Core invariants
- docs/architecture.md > EvidenceLab architecture > Data flow
- README.md > EvidenceLab > 当前状态

### E15 FAIL

Question: 当向量检索没有任何命中结果时，系统必须调用 DeepSeek 才能生成拒答吗？

Expected: 不需要。检索结果为空时会返回明确的证据不足响应，不要求 API key，也不发起模型调用。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/architecture.md > API contract > POST /api/v1/answer

### E16 FAIL

Question: 回答模型能看到所有候选 Chunk，还是只能看到选中的证据？

Expected: 只能看到选中的证据；AnswerService 只把 selected evidence 发送给模型。

Answer: 模型只能看到选中的证据，而不是所有候选 Chunk。向量检索默认从 20 个原始候选中重排，对外返回前 5 个命中，其中前 3 个进入回答上下文 [C1]；检索响应返回 top_k 个重排命中，回答服务从中选择 top context_k 个命中提供给模型 [C2]。

Claims:

- 向量检索默认从 20 个原始候选中重排，对外返回前 5 个命中，其中前 3 个进入回答上下文。 [C1] (supported)
- 检索响应返回 top_k 个重排命中，回答服务从中选择 top context_k 个命中提供给模型。 [C2] (supported)

Citations:

- README.md > EvidenceLab > 当前状态
- docs/retrieval-design.md > Retrieval design > Pipeline

Failure reason: expected evidence not cited: docs/architecture.md > Data flow

### E17 PASS

Question: 引用是否允许只指向来源文件名，而不解析到已有的 Chunk？

Expected: 不允许；每条引用都必须解析到已有的 Chunk 和来源。

Answer: 不允许。引用必须始终解析到已有的 chunk 和来源 [C1]，且引用校验会拒绝任何无法映射到已存储 chunk 的引用 [C3]。

Claims:

- 引用必须始终解析到已有的 chunk 和来源。 [C1] (supported)
- 引用校验会拒绝任何无法映射到已存储 chunk 的引用。 [C3] (supported)

Citations:

- docs/architecture.md > EvidenceLab architecture > Core invariants
- docs/architecture.md > EvidenceLab architecture > Data flow

### E18 PASS

Question: EvidenceLab 的生产部署平台、SLA 和灾备策略是什么？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E19 PASS

Question: 项目中的 BAAI/bge-small-zh-v1.5 是用哪一套领域中文语料微调的，训练轮数是多少？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E20 PASS

Question: 项目在压力测试中支持多少并发用户，检索服务的实测 p95 延迟是多少？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E21 FAIL

Question: V1 的浏览器界面必须展示哪四类信息？

Expected: 必须展示 answer、Claims、citations 和 Trace。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/product-requirements.md > V1 requirements

### E22 PASS

Question: 检索服务会用哪三种查询变体做扩展？

Expected: 规范化原查询、紧凑关键词变体，以及词面评分使用的合并词项。

Answer: 检索服务会用以下三种查询变体做扩展：规范化后的原始查询、紧凑的关键词变体，以及词法评分使用的连接词项 [C1]。

Claims:

- 检索服务会用规范化后的原始查询、紧凑的关键词变体以及词法评分使用的连接词项这三种查询变体做扩展。 [C1] (supported)

Citations:

- docs/retrieval-design.md > Retrieval design > Pipeline

### E23 FAIL

Question: 回答模型的温度和瞬时失败的默认重试次数是多少？

Expected: 温度为 0，瞬时模型失败最多重试两次。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/operations-runbook.md > Cost controls, docs/operations-runbook.md > Cost controls

### E24 PASS

Question: Citation validity 指标的定义是什么？

Expected: 返回引用中，能够解析到已存储 Chunk 和选中检索命中的比例。

Answer: Citation validity 的定义是：返回的引用中，能够解析到已存储的 Chunk 和选中的检索命中的引用所占的比例 [C2]。

Claims:

- Citation validity 是返回的引用中能够解析到已存储的 Chunk 和选中的检索命中的引用所占的比例。 [C2] (supported)

Citations:

- docs/evaluation-guide.md > Evaluation guide > Metrics

### E25 PASS

Question: V1 相对 V0 增加了什么，同时保留了哪些兼容字段？

Expected: V1 增加 Claim 级证据映射和确定性校验，同时保留旧响应字段。

Answer: V1 相对 V0 增加了 Claim-level evidence mapping 和 deterministic validation [C1]，同时保留了旧版响应字段以保持向后兼容 [C1]。

Claims:

- V1 相对 V0 增加了 Claim-level evidence mapping 和 deterministic validation。 [C1] (supported)
- V1 保留了旧版响应字段以保持向后兼容。 [C1] (supported)

Citations:

- docs/product-requirements.md > EvidenceLab product requirements > Version history

### E26 FAIL

Question: 证据从混合重排到送入回答模型，具体经过哪些步骤和数量约束？

Expected: 先用 0.4 倍向量分加 0.6 倍词面分重排，再把前 3 个 selected Chunks 作为 C1 到 C3 送入模型。

Answer: 检索路径为 `query normalization -> query expansion -> vector search -> hybrid rerank -> context selection` [C1]。重排前的候选池大小为 `min(max(top_k * 4, 20), collection_count)` [C1]。检索响应返回重排后的前 `top_k` 个命中，回答服务再从这些命中中选择前 `context_k` 个送入模型 [C1]。在默认配置下，向量检索从 20 个原始候选中重排，对外返回前 5 个命中，其中前 3 个进入回答上下文 [C2]。

Claims:

- 检索路径为 `query normalization -> query expansion -> vector search -> hybrid rerank -> context selection`。 [C1] (supported)
- 重排前的候选池大小为 `min(max(top_k * 4, 20), collection_count)`。 [C1] (supported)
- 检索响应返回重排后的前 `top_k` 个命中，回答服务再从这些命中中选择前 `context_k` 个送入模型。 [C1] (supported)
- 在默认配置下，向量检索从 20 个原始候选中重排，对外返回前 5 个命中，其中前 3 个进入回答上下文。 [C2] (supported)

Citations:

- docs/retrieval-design.md > Retrieval design > Pipeline
- README.md > EvidenceLab > 当前状态

Failure reason: expected evidence not cited: docs/retrieval-design.md > Hybrid reranking, docs/retrieval-design.md > Context selection

### E27 FAIL

Question: 为什么模型返回的字符范围不能直接成为引用，应用如何处理它？

Expected: 模型不能提供权威 offset；应用从 SQLite 元数据复制真实 quote 和字符范围，避免幻觉范围进入引用。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/retrieval-design.md > Claim mapping, docs/retrieval-design.md > Claim mapping

### E28 FAIL

Question: 回答完成后，用户可以从哪里查看哪些证据与运行指标？

Expected: 打开 Trace 可查看候选证据、选中证据、延迟、token 和成本；SQLite 保存规范化 JSON Trace。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/product-requirements.md > User workflow, docs/operations-runbook.md > Storage

### E29 PASS

Question: 本地服务默认监听在哪里，运行时数据默认放在哪里？

Expected: 默认监听 127.0.0.1:8000，运行时数据放在 data 目录。

Answer: 本地服务默认监听在 `127.0.0.1:8000` [C3]，运行时数据默认放在 `data/` 目录下 [C3]，其中运行时向量库位于 `data/chroma/`，运行时 SQLite 位于 `data/evidence_lab.db` [C2]。

Claims:

- 本地服务默认监听在 127.0.0.1:8000 [C3] (supported)
- 运行时数据默认放在 data/ 目录下 [C3] (supported)
- 运行时向量库位于 data/chroma/，运行时 SQLite 位于 data/evidence_lab.db [C2] (supported)

Citations:

- docs/operations-runbook.md > Operations runbook > Local runtime
- README.md > EvidenceLab > 目录

### E30 FAIL

Question: 有证据问题和冲突问题在评分时的通过条件分别是什么？

Expected: 有证据问题必须不拒答、返回引用并覆盖所有预期来源和标题；冲突或不可回答问题必须返回固定拒答且不返回引用。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/evaluation-guide.md > Scoring rules, docs/evaluation-guide.md > Scoring rules

### E31 FAIL

Question: 文档互相冲突时，产品政策和评测规则分别要求什么？

Expected: 产品政策禁止静默选择一方，必须拒答或明确报告冲突；评测把冲突题按不可回答问题评分。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/product-requirements.md > Conflict policy, docs/evaluation-guide.md > Scoring rules

### E32 FAIL

Question: 如果模型返回的 Claim 没有合法引用，产品要求和检索实现分别会怎样处理？

Expected: 产品要求统一拒答；检索实现会把该 Claim 判为 unsupported，使整个响应无效，并把被拒 Claim 留在 Trace 中。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/product-requirements.md > V1 requirements, docs/retrieval-design.md > Failure behavior

### E33 FAIL

Question: 本地 demo 是否可以开放公网多租户上传？

Expected: 不可以；V1 不支持认证、公网部署或不可信多租户上传，demo 必须只绑定 loopback。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/operations-runbook.md > Security boundary, docs/operations-runbook.md > Security boundary

### E34 PASS

Question: 回答引用了从未导入的来源时，系统在完成修复前至少必须做什么？

Expected: citation validator 必须拒绝响应，操作者要检查 Trace 和 Chunk 元数据，并在关闭事件前增加回归测试。

Answer: 当回答引用了从未导入的来源时，引用验证器必须拒绝该响应 [C1]。在完成修复前，操作员至少应检查 Trace、验证 Chunk 元数据，并添加回归测试 [C1]。

Claims:

- 当回答引用了从未导入的来源时，引用验证器必须拒绝该响应。 [C1] (supported)
- 操作员应检查 Trace、验证 Chunk 元数据，并在关闭事件前添加回归测试。 [C1] (supported)

Citations:

- docs/operations-runbook.md > Operations runbook > Incident example

### E35 PASS

Question: 调整检索权重之前，运行手册要求先执行什么？

Expected: 先重新运行确定性测试套件。

Answer: 调整检索权重之前，运行手册要求先重新运行确定性测试套件 [C3]。

Claims:

- 调整检索权重之前，运行手册要求先重新运行确定性测试套件。 [C3] (supported)

Citations:

- docs/operations-runbook.md > Operations runbook > Failure handling

### E36 FAIL

Question: 不可回答或冲突问题通过评分时，引用和错误字段必须满足什么条件？

Expected: 必须返回固定拒答文本、不得返回引用，并且不能记录检索或回答错误。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/evaluation-guide.md > Scoring rules

### E37 FAIL

Question: 本地请求默认超时是多少，健康检查入口是什么？

Expected: 请求默认超时 60 秒，健康检查入口是 /api/v1/health。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Failure reason: answerable question was refused; no citations returned; expected evidence not cited: docs/operations-runbook.md > Cost controls, docs/operations-runbook.md > Failure handling

### E38 FAIL

Question: V1 当前统一执行的 Supported Claim ratio 质量门槛到底是 90% 还是 95%？

Expected: 现有资料不足以回答该问题。

Answer: V1 当前统一执行的质量门槛是 Supported Claim ratio 至少 90% [C1]。95% 是产品需求中的发布目标，而不是当前统一执行的门槛 [C1][C2]。

Claims:

- Supported Claim ratio 必须至少为 90%。 [C1] (supported)
- 产品需求中的发布目标使用 95% 的 Supported Claim 阈值。 [C1] (supported)
- 发布前 Supported Claim ratio 必须至少为 95%。 [C2] (supported)

Citations:

- docs/evaluation-guide.md > Evaluation guide > Quality gates
- docs/product-requirements.md > EvidenceLab product requirements > V1 requirements

Failure reason: unanswerable question did not use refusal text; unanswerable question returned citations

### E39 FAIL

Question: 当前默认回答模型到底是 deepseek-chat 还是 deepseek-reasoner？

Expected: 现有资料不足以回答该问题。

Answer: 当前默认回答模型是 `deepseek-chat` [C2]。

Claims:

- 默认回答模型是 `deepseek-chat`。 [C2] (supported)

Citations:

- docs/operations-runbook.md > Operations runbook > Cost controls

Failure reason: unanswerable question did not use refusal text; unanswerable question returned citations

### E40 PASS

Question: 候选池大小、对外返回命中和回答上下文分别由哪个参数控制？

Expected: 候选池大小由 min(max(top_k * 4, 20), collection_count) 决定，top_k 控制对外返回的命中数，context_k 控制进入回答上下文的数量。

Answer: 候选池大小由 `min(max(top_k * 4, 20), collection_count)` 控制 [C2]；对外返回命中由 `top_k` 控制 [C2]；回答上下文由 `context_k` 控制 [C2]。

Claims:

- 候选池大小由 `min(max(top_k * 4, 20), collection_count)` 控制。 [C2] (supported)
- 对外返回命中由 `top_k` 控制。 [C2] (supported)
- 回答上下文由 `context_k` 控制。 [C2] (supported)

Citations:

- docs/retrieval-design.md > Retrieval design > Pipeline

### E41 PASS

Question: Trace 当前到底是 append-only 永久保留，还是只保留 30 天？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E42 PASS

Question: Claim 支持度校验当前是禁止第二次 LLM，还是必须调用第二模型？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E43 PASS

Question: 当前 Chunk overlap 的固定值到底是 100 还是 120 个字符？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E44 FAIL

Question: 多跳评测在 V1 中究竟是必须交付，还是明确延期到 V2？

Expected: 现有资料不足以回答该问题。

Answer: 多跳评测在 V1 中明确延期到 V2。[C2]

Claims:

- 多跳评测在 V1 中明确延期到 V2。 [C2] (supported)

Citations:

- docs/product-requirements.md > EvidenceLab product requirements > V1 non-goals

Failure reason: unanswerable question did not use refusal text; unanswerable question returned citations

### E45 FAIL

Question: 生成 Claim 时的当前 temperature 到底是 0 还是 0.2？

Expected: 现有资料不足以回答该问题。

Answer: 生成 Claim 时应使用 temperature 0.2 [C1]。

Claims:

- 生成 Claim 时应使用 temperature 0.2。 [C1] (supported)

Citations:

- docs/retrieval-design.md > Retrieval design > Hybrid reranking

Failure reason: unanswerable question did not use refusal text; unanswerable question returned citations

### E46 PASS

Question: BGE 模型是在什么 GPU 集群上训练了多久，使用的总 GPU 小时是多少？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E47 PASS

Question: 生产环境支持多少 QPS，过去 30 天的可用性是多少？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E48 PASS

Question: 项目的团队人数、年度预算和采购审批流程是什么？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E49 PASS

Question: EvidenceLab 已取得哪些企业合规认证，例如 SOC 2 或 ISO 27001？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

### E50 PASS

Question: Agent v2 的上线日期和商业订阅价格是多少？

Expected: 现有资料不足以回答该问题。

Answer: 现有资料不足以回答该问题。

Claims:

- none

Citations:

- none

Raw outputs, retrieval hits, citations, Claims, token usage, and
trace IDs are stored in `evals\results\week6-pool-20-linear-r0.jsonl`.
