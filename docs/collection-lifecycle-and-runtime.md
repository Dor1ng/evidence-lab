# 集合索引、文档生命周期与并发运行时（任务 04–06）

本文档记录 EvidenceLab 任务 04（SQLite FTS5/BM25 集合索引）、任务 05（知识库管理与文档生命周期）和任务 06（并发、缓存、异步 LLM 与 SSE）的实现约定。它是新增文档，不修改冻结的六份语料，因此固定语料哈希保持不变。评测命令与产物索引见 `evals/README.md`，三份验收报告见 `evals/reports/task04-*.md`、`task05-*.md`、`task06-*.md`。

## 1. 范围与兼容性原则

- 检索质量口径不变：固定 68 Chunk 语料、固定 dev/test 切分、相同 context_k / candidate_pool_size / 重排与门控配置。任务 04 只替换词法召回与元数据访问路径，不修改向量召回归一化、CE/linear/RRF 融合、证据门控和 Trace 字段语义。
- 旧数据不被破坏：迁移只做**增量补全**（新增映射表、全文索引和 Chroma `active` 元数据）。旧 Chunk/文档/Trace 行不删除；迁移前的 Chroma 行保留，版本切换时旧行标为 `active=False` 而不是从向量库删除。
- 默认向后兼容：`retrieval_index_mode=auto` 仅在集合已有映射且 FTS 表存在时走 FTS；未迁移集合仍走 legacy 全量扫描，显式 `fts` 且未迁移时会报错提示先迁移。`/api/v1/retrieve`、`/api/v1/answer`、`/api/v1/traces/{id}` 的原有字段不变，只新增字段。
- 问答应答仍必须通过 Claim/引用校验；SSE 只发送通过校验的完整 `AnswerResponse`，模型原始文本从不进入前端。
- 真实 DeepSeek 调用在任务 04–06 中未新增（除历史任务 02 已有记录）；SSE/异步客户端、并发和故障路径使用模拟 LLM 验证，报告明确区分模拟与真实。

## 2. 数据模型

### 2.1 SQLite 表

| 表 | 作用 | 关键列 / 约束 |
|---|---|---|
| `collections` | 逻辑知识库 | `name`(PK), `description`, `metadata_json` |
| `collection_documents` | 集合内逻辑文档版本 | `collection`, `document_id`, `logical_path`, `version_number`, `is_active`；部分唯一索引 `idx_collection_documents_one_active` 保证同集合同路径只有一个 active |
| `collection_chunks` | 集合-Chunk 多对多映射 | `collection`, `chunk_id`, `document_id`, `is_active`；用于集合作用域召回、删除/回滚和引用计数 |
| `document_contents` | 从 Chunk 偏移重建的完整文档正文 | `document_id`(PK), `text`, `metadata_json` |
| `chunks` | 全局 Chunk（沿用） | 新增 `provenance_json`；`start_char/end_char` 语义不变 |
| `document`/`documents` | 全局文档（沿用） | 一个内容版本一行；同路径新内容产生新 `document_id` |
| `import_jobs` / `import_job_files` | 后台导入任务及逐文件状态 | 指纹去重、`retry_of`、`staging_dir`、逐文件 `status/attempts/message` |
| `schema_migrations` | 迁移版本记录 | `version`, `applied_at`, `description` |
| `retrieval_traces` | 历史 Trace（沿用） | 新增 `timings_ms`；任务 05 删除文档/知识库不删除 Trace |
| `chunks_fts_<hash16>` | 每集合一张 FTS5 虚表 | `body`, `heading`, `chunk_id UNINDEXED`；`tokenize='unicode61 remove_diacritics 2'` |
| `experiment_runs` | 评测运行记录（沿用） | 任务 04 新增配置字段写入 `config_json` |

FTS 表名由集合名 SHA-256 前 16 位派生（`app/lexical_index.py`），不会因集合名中的特殊字符产生 SQL 标识符问题。正文和标题入库前使用共享分词函数预分词：英文做小写与轻量词干，CJK 生成整段 + 2/3-gram 词元，使 FTS5 默认分词器可以直接匹配中英文混合查询；标题以独立列参与 BM25，`bm25(table, 1.0, heading_weight)` 取负后转为越大越好的正分。

### 2.2 集合映射不变量

- 每个集合中活跃 Chunk 数 = `collection_chunks.is_active=1` 的 Chunk 数 = FTS 表行数 = Chroma 中 `metadata.active == True` 的成员数（迁移工具和 `--verify` 检查）。
- 同一 `(collection, logical_path)` 至多一个 active 文档版本；旧版本保留在 `collection_documents` 中（`is_active=0`），其 Chunk 仍在 `chunks` 和 Chroma 中但 `active=False`，FTS 表只索引 active Chunk。
- 删除文档默认只解除当前集合的关联并删除/标记当前集合的向量；共享 Chunk 若仍被其他集合同一版本引用则保留；历史 Trace 始终保留。

## 3. 检索：FTS 路径与兼容

### 3.1 后端选择

`app/retrieval.py::_resolve_lexical_backend`：

1. `legacy` 仍扫描正文。已映射集合的两路召回都按 SQLite 活动成员过滤，只有未迁移集合才直接使用 Chroma 成员。
2. `fts`：要求集合映射与 FTS 表存在；缺失时自动重建 FTS 或报错。
3. `auto`（默认）：若集合已映射且 FTS 表存在 → FTS；否则 legacy，并在 Trace `backend_fallback_reason` 记录原因。

FTS 路径不再调用 `list_chunk_ids()` / `list_chunks_with_documents()`；向量召回使用 Chroma `where={"active": true}`，并在需要时按集合活跃数过采样，再用批量 `get_chunks_with_documents_by_ids` 只取候选元数据。Trace 记录 `retrieval_index_mode`、`lexical_backend`、`fts_table`、`collection_mapping_used`、`candidate_metadata_batch`、`vector_active_filter`、`vector_overfetch_count`、`collection_active_chunks` 等字段。

### 3.2 排序：coverage 默认，纯 BM25 作为分析臂

纯 BM25 在 dev 上 Recall@5 为 24/36，低于 legacy 的 31/36，原因是固定语料的 Claim 级证据常需正文+标题覆盖而非单列词频。因此默认 `fts_ranking_mode=coverage`：

1. SQLite FTS5 BM25 取 `fts_shortlist_size=200` 个候选（不足则全取）；
2. 对候选复用原有正文/标题覆盖评分（与 legacy 词法评分一致的等权覆盖），按覆盖分重排；
3. 后续 RRF/linear/CE/门控/上下文选择保持原逻辑。

`fts_ranking_mode=bm25` 保留纯 BM25 顺序，仅用于对比与失败分析（报告列为失败臂，不作为默认）。dev 上两种后端在 linear 与 CE 下召回、MRR、nDCG 完全一致（31/36 vs 31/36；CE 30/36 vs 30/36），仅延迟与元数据访问路径不同；真实数据计数见任务 04 报告。

### 3.3 门控兼容

门控分数来自 selected hits 的原始 CE/向量分数，与词法后端无关。任务 04 在迁移后的 `.runtime/week5-v1` 上重新跑了 score-only 全量扫描（dev + 8 条 OOD，无 LLM 调用），自动切点与旧阈值一致；43 条 dev+OOD 的原始分数新旧扫描 `max_abs_diff=0.0`。因此 CE `0.08/0.50`、vector `0.50/0.55` 经重新评估后继续成立；冻结 test 的 score-only 校验与任务 02 的完整运行决策一致（CE 仅拒 E19、无假拒；vector 无拒答）。未为本任务重复付费调用 LLM 做完整门控 arm，报告已明确标注。

## 4. 文档生命周期与版本

### 4.1 入库流程

`app/ingestion.py` 对同一 `(collection, logical_path)`：

1. 读取并规范化相对路径；加载（PDF/DOCX/MD/TXT）、分块、计算内容哈希；
2. 当前活动版本与文件哈希相同时，检查该版本的向量 ID。完整返回 `skipped`，缺失则用已存片段增量补向量并复核，返回 `repaired` 和修复片段数。两种情况都不新增版本。
3. 新内容 → 新 `document_id`，先写入全局 `documents/chunks/document_contents` 与 Chroma 向量，向量元数据 `active=False`；FTS 与映射在切换时统一写入；
4. 切换：在 SQLite 事务中把旧版本 `collection_documents.is_active=0`、新旧 Chunk 的 `collection_chunks.is_active` 切换、更新 FTS 行，并写 `schema_migrations`/审计字段；随后把 Chroma 新向量 `active=True`、旧向量 `active=False`；
5. 任一步失败 → 补偿：删除新向量/新 FTS 行、恢复旧映射与旧向量 active、删除新建的未引用全局行；若补偿也失败则抛 `IngestError`，由运维用迁移/重建工具恢复。

`IngestResponse` 新增 `document_id`、`logical_path`、`version`、`previous_document_id`、`message`，`status` 为 `ok|updated|skipped`；旧字段保留。因为一次新版本会产生新的全局 `document_id`，`POST /api/v1/ingest` 对同一文件重复上传会返回 skipped，不会产生重复知识。

### 4.2 删除、重索引、回滚

- `delete_document`：要求 `?confirm=true`；移除当前集合对该文档的映射/FTS/向量（共享引用时保留全局 Chunk），保留历史 Trace；返回移除版本数、解除 Chunk 数、向量数及 `traces_preserved=true`。
- `reindex_document`：从保存的完整正文重建当前版本的 Chunk/FTS/向量，保持 `document_id`/版本号；用于索引版本升级或 FTS 重建。重建前后做映射校验，失败则保留旧数据。
- **历史版本恢复（操作员回滚）**：`POST /api/v1/knowledge-bases/{collection}/documents/{document_id}/restore`，`document_id` 为要恢复的历史版本；服务调用 `activate_document_version` 把 active 指针、映射/FTS 切到该版本，再切换 Chroma active 标志；**当前版本和所有历史版本记录都保留**（仅 active 标志变化），之后仍可再恢复回来。若 Chroma 切换失败，补偿切回原 active 版本。命令行等价入口：`scripts/restore_document_version.py --collection ... --document-id ... [--apply]`（默认 dry-run）。UI 不默认暴露该按钮，避免误操作；文档详情会列出全部版本供运维确认 `document_id`。
- `rollback_document_version`：用于**入库中途失败**的补偿（删除尚未发布成功的新映射、恢复旧版本，失败后旧版可查）；与操作员恢复不同，它只用于未完成切换的新版本。
- 任务 04 迁移工具 `--rollback` 可回滚新增映射/FTS/元数据（见第 9 节），与文档版本回滚是两套独立操作。
- 知识库删除需 `confirm=true`，禁止删除 default。有排队或运行中导入时先等待任务结束。先写入 SQLite 的 `pending_collection_deletions`，再删除 Chroma，最后在事务中清除集合映射、FTS 表及待删除记录。保留全局历史和 Trace。遇到异常会保留错误信息并阻止检索与导入，排除原因后再次确认删除即可重试。

### 4.3 文档格式与来源

- Markdown/TXT、PDF（`pypdf`）、DOCX（`python-docx`）由 `app/loader.py` 加载，统一转成带分隔符的纯文本再按字符分块。
- PDF：按页提取，`loader=pdf-pypdf-v1`，`provenance_kind=pdf_pages`，Chunk 保存 1 起始页范围；加密/损坏/扫描件/超页数/超时分别返回明确错误；扫描 PDF 提示需要 OCR，不伪造文本。
- DOCX：按非空段落提取，`loader=docx-python-docx-v1`，`provenance_kind=docx_paragraphs`，保存 0 起始非空段落索引与样式；不解析表格（报告中列为限制）。
- 限制：`EVIDENCELAB_MAX_UPLOAD_BYTES`（默认 50 MiB）、`EVIDENCELAB_PDF_MAX_PAGES`（默认 200）、`EVIDENCELAB_DOCUMENT_PROCESSING_TIMEOUT_SECONDS`（默认 30 s）；超限在加载阶段转为 400/413 和可读错误。
- 引用与 Chunk 预览新增 `provenance`（`kind/segments/pages/paragraphs/primary`），`/traces` 与 `AnswerResponse.citations` 透传；位置定位接口按 Chunk 起止字符和来源片段返回 `char_start/char_end/provenance`，前端可高亮对应片段。

### 4.4 后台导入任务

`POST /api/v1/knowledge-bases/{collection}/import-jobs` 接收多文件上传；服务把文件安全落盘到 `import_staging_dir`，在 `import_jobs` 建任务（指纹用于 queued/running 去重，同集合已有活动任务且文件指纹相同 → 返回已有任务），由有界 `ThreadPoolExecutor` 后台执行。逐文件状态 `pending|running|ok|skipped|failed`；任务状态 `queued|running|completed|partial|failed|interrupted`。失败文件可 `retry`（仅重试非成功文件，复制 staging，记录 `retry_of`）。启动时 `recover_and_resume` 把头一天中断的 running 任务标为 interrupted，并恢复仍可读的 staging 文件续跑；缺失 staging 的文件标失败并给出原因。导入不阻塞问答，进度通过轮询任务接口获得；`EVIDENCELAB_IMPORT_JOB_WORKERS` 控制并发。

## 5. Web 管理界面

`app/static/` 的纯 HTML/CSS/JS 页面提供：知识库切换/新建/删除（确认对话框）、分页文档列表、文档详情（版本、完整正文、Chunk 列表）、Chunk 定位与高亮、文档删除/重索引、多文件/目录导入、任务进度与失败重试、答案引用与来源定位、SSE 阶段进度与校验后答案渲染。切换知识库会清空旧答案/旧 Claim/旧 Trace 并取消在途请求；SSE 不可用时对 `/api/v1/answer` 做 JSON 回退；非法/部分/未校验响应不渲染。浏览器验证使用临时 CDP 驱动（真实后端 51 项、SSE 专项 12 项），脚本与临时数据不属于仓库交付；截图证据保存于 `evals/results/task05/ui/`。

## 6. 并发、缓存与 SSE

### 6.1 线程与模型

- 检索/生成默认通过 `BoundedRequestPool` 在工作线程执行（`request_worker_threads=4`）；容量为 `workers + request_queue_limit`（默认 4 + 32 = 36）；`request_queue_timeout_seconds` 限制**准入槽等待**，容量耗尽或准入等待超时返回 429。已准入的请求仍可能在工作线程的 executor 队列中等待；`timings_ms.queue` 从准入开始计时到工作线程真正开始执行，包含这段 executor backlog（而不仅是准入等待），`AnswerResponse.latency_ms`/`timings_ms.total` 也包含它。`request_execution_mode=inline` 仅用于任务 06 的 before 对照，不建议生产使用。
- **同步 SQLite 访问**在工作线程中执行；连接按调用创建（`check_same_thread=False`），WAL + `busy_timeout=30000`，写操作用进程内 `RLock` 串行化。
- 嵌入模型与重排模型各只有一份实例：嵌入用 `LazyEmbedder` + `CachedEmbedder` 包装；CE 用 `get_cached_reranker` 进程级缓存。`InferenceLimiter` 用信号量分别限制嵌入（默认 2）与重排（默认 1）并发，避免 10/20 并发把 CPU/显存压垮；`/api/v1/runtime/metrics` 暴露等待/活跃计数。
- 调用方取消后，`cancelled` 记录取消次数，`inflight` 统计仍未完成的执行器任务。已运行的线程实际结束后才归还容量，尚未启动且成功取消的任务可直接归还。
- 请求线程池、推理并发和 LLM 并发（`llm_max_concurrency=8`，用于 SSE 异步调用）共同构成有界执行；不存在每请求新建线程/无界 `create_task` 扇出。

### 6.2 查询嵌入缓存与 single-flight

`app/embedding_cache.py`：LRU（`embedding_cache_max_entries=256`），key 由 `embedding_model/model_version + embedding_preprocess_version + 实际送模型的 expanded query` 组成；缓存命中只记录元数据。并发相同 key 通过 per-key `Event` 合并为一次计算（`coalesced` 计数），失败时唤醒等待者且不缓存错误。`embedding_cache_enabled=false` 可完全关闭用于对照。Trace 的 `config.query_embedding_cache` 记录 `cache_hit/coalesced/key`（不记录原文），`timings_ms` 记录 `query_embedding` 与 `embedding_wait`。

### 6.3 异步 LLM 客户端

`app/llm_async.py::AsyncDeepSeekClient` 使用共享 `httpx.AsyncClient` 连接池（`llm_async_max_connections`/`..._keepalive_connections`），复用连接；关闭 SDK 自带重试（`max_retries=0`），本类只保留一个有界重试循环：总预算 `llm_total_deadline_seconds=90`，每次尝试超时取 `min(request_timeout_seconds, remaining)`，最多 `llm_max_retries` 次重试，指数退避但不超过剩余预算；4xx（除 429）不重试。这样不会出现 SDK 重试 × 外层重试的重复调用与成本放大。同步 `DeepSeekClient` 保持不变，`/api/v1/answer` 仍走同步客户端（在 worker 中执行）；注入同步客户端时 SSE 自动回退到该客户端，注入带 `acomplete` 的异步客户端时 SSE 直接使用异步客户端。

### 6.4 SSE 协议

`POST /api/v1/answer/stream`，JSON `{query, collection, top_k}`，响应 `text/event-stream`。事件均带单调递增 `sequence`：

- `progress`：`{type:"stage", stage, status, elapsed_ms?, trace_id?, ...}`。阶段顺序：`queue` → `retrieve`/`embedding`/`vector`/`bm25`（legacy 为 `lexical`）/`merge`/`rerank`/`context` → `gate` → `generate` → `validate` → `persist` → `cancelled`（仅取消）。
- `answer`：完整、已校验的 `AnswerResponse`（与 `/api/v1/answer` 同构，含 `answer_id/trace_id/claims/citations/timings_ms`）。
- `error`：`{detail, trace_id}`；`done`：`{trace_id, answer_id?, cancelled}`，作为最后一帧。
- 检索阶段先持久化 Trace（`persist_retrieval=true`），因此客户端断开后仍可用已收到的 `trace_id` 查询 `GET /api/v1/traces/{id}`；生成后取消会写入 `request_cancelled` 并保留零 token 的空答案 Trace。连接断开/取消由 `request.is_disconnected()` 与取消事件触发，后台任务有上限等待后回收；`sse_heartbeat_seconds` 发送 `: ping` 注释保活。
- 提前拒答（空上下文/门控拒绝/校验失败）也以完整 `answer` 事件返回固定拒答文本，不调用/不泄漏未校验内容。

### 6.5 阶段耗时

`RetrievalTrace.timings_ms` 与 `AnswerResponse.timings_ms` 记录：`queue`、`query_embedding`、`embedding_wait`、`vector_recall`、`lexical_recall`、`candidate_merge`、`rerank`、`rerank_wait`、`context_selection`、`retrieval_total`、`evidence_gate`、`llm_generation`、`claim_validation`、`persistence`、`total`。旧 Trace 无该字段时反序列化为空 dict，旧字段语义不变。

## 7. API 一览（任务 04–06 新增/变更）

| 方法与路径 | 说明 |
|---|---|
| `GET /api/v1/knowledge-bases` | 列出集合及文档/Chunk 计数 |
| `POST /api/v1/knowledge-bases` | 新建空集合，body `{collection, description?}` |
| `DELETE /api/v1/knowledge-bases/{collection}?confirm=true` | 删除集合（`default` 禁止）；返回移除计数与 `traces_preserved` |
| `GET /api/v1/knowledge-bases/{collection}/documents?page&page_size&include_inactive` | 分页文档列表 |
| `GET /api/v1/knowledge-bases/{collection}/documents/{document_id}` | 文档详情（完整正文、Chunk、来源） |
| `GET /api/v1/knowledge-bases/{collection}/chunks/{chunk_id}/locate` | Chunk 字符/来源定位 |
| `DELETE /api/v1/knowledge-bases/{collection}/documents/{document_id}?confirm=true` | 删除当前集合文档，保留 Trace |
| `POST /api/v1/knowledge-bases/{collection}/documents/{document_id}/reindex` | 重建 Chunk/FTS/向量 |
| `POST /api/v1/knowledge-bases/{collection}/documents/{document_id}/restore` | 将保留的历史版本恢复为 active（操作员回滚；保留全部版本） |
| `POST /api/v1/knowledge-bases/{collection}/import-jobs` | 多文件后台导入，202 |
| `GET /api/v1/import-jobs/{job_id}` / `POST /api/v1/import-jobs/{job_id}/retry` | 任务查询/重试失败文件 |
| `GET /api/v1/knowledge-bases/{collection}/import-jobs?limit=` | 当前集合任务列表 |
| `GET /api/v1/knowledge-bases/{collection}/preview` | 旧版预览（兼容保留） |
| `POST /api/v1/answer/stream` | SSE 问答（见 6.4） |
| `GET /api/v1/runtime/metrics` | 线程池/推理限流/嵌入缓存/异步 LLM 状态 |
| `POST /api/v1/ingest` | 同步上传入库（现支持 PDF/DOCX；`status=ok|updated|skipped`） |
| `POST /api/v1/retrieve`、`POST /api/v1/answer`、`GET /api/v1/traces/{id}` | 既有接口，新增计时/缓存/映射 trace 字段 |

## 8. 配置

完整变量见 `.env.example`。新增分组：`EVIDENCELAB_RETRIEVAL_INDEX_MODE`、`EVIDENCELAB_FTS_SHORTLIST_SIZE`、`EVIDENCELAB_FTS_RANKING_MODE`；`EVIDENCELAB_MAX_UPLOAD_BYTES`、`EVIDENCELAB_PDF_MAX_PAGES`、`EVIDENCELAB_DOCUMENT_PROCESSING_TIMEOUT_SECONDS`、`EVIDENCELAB_IMPORT_STAGING_DIR`、`EVIDENCELAB_IMPORT_JOB_WORKERS`；`EVIDENCELAB_REQUEST_EXECUTION_MODE`、`EVIDENCELAB_REQUEST_WORKER_THREADS`、`EVIDENCELAB_REQUEST_QUEUE_LIMIT`、`EVIDENCELAB_REQUEST_QUEUE_TIMEOUT_SECONDS`、`EVIDENCELAB_EMBEDDING_MAX_CONCURRENCY`、`EVIDENCELAB_RERANKER_MAX_CONCURRENCY`、`EVIDENCELAB_EMBEDDING_CACHE_ENABLED`、`EVIDENCELAB_EMBEDDING_CACHE_MAX_ENTRIES`、`EVIDENCELAB_EMBEDDING_PREPROCESS_VERSION`、`EVIDENCELAB_LLM_ASYNC_ENABLED`、`EVIDENCELAB_LLM_TOTAL_DEADLINE_SECONDS`、`EVIDENCELAB_LLM_MAX_CONCURRENCY`、`EVIDENCELAB_LLM_ASYNC_MAX_CONNECTIONS`、`EVIDENCELAB_LLM_ASYNC_MAX_KEEPALIVE_CONNECTIONS`、`EVIDENCELAB_SSE_HEARTBEAT_SECONDS`。`.env` 未被修改。

## 9. 迁移、备份与回滚

```powershell
# 只读盘点
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --inventory
# 备份并应用（默认备份到 .runtime/backups/task04）
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --apply --backup-dir .runtime\backups\task04
# 校验（映射/FTS/Chroma active 一致性）
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --verify
# 回滚映射/FTS/Chroma active，不动原始 Chunk/文档/Trace
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --rollback
```

- 先在临时副本 `.runtime/migration-test` 验证 apply → verify → rollback → reapply → 幂等；再在 **备份后** 对真实 `data/chroma` 与 `data/evidence_lab.db` 应用。当前真实数据：`default` 3 文档/18 Chunk（17 active，1 条旧 README 版本 inactive）；`distributed-systems` 10 文档/85 Chunk（85 active）；验证缺失映射/重复 active/内容缺失均为 0，FTS 一致。`--apply --backup-dir` 会在改动前复制 SQLite 到 `.runtime/backups/task04/evidence_lab-<UTC>.db`；Chroma 的改动仅是新增 `active` 元数据（不删除向量），由 `--rollback` 恢复为全部 active 并删除映射/FTS。
- 若需完全回到迁移前：停服务 → 运行 `--rollback`（保留原 Chunk/文档/Trace；Chroma 向量全部恢复 active；`auto` 自动回退 legacy，显式 `fts` 会报未迁移）；如需连 SQLite 映射表外的新增列也回退，可在停服务后用 `.runtime/backups/task04/` 的 SQLite 备份替换（本次迁移不删除旧行，备份主要防误操作）。Chroma 未做整目录备份——`--apply` 只添加/修正 `active` 元数据，`--rollback` 可逆；若要整库快照请先手动复制 `data/chroma`。
- 任务 05 的删除/重索引/版本切换均在映射层做事务与补偿；真实数据迁移前后的 Trace 行数不变（`evals/results/task05/` 有快照），历史 Trace 可查。

## 10. 运行与验证

- 启动：`..\..\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765`；Web UI 在 `/`，OpenAPI 在 `/docs`。
- 语料：`evals/scripts/prepare_v1_corpus.py` 生成 `.runtime/week5-v1`，固定哈希见 `evals/README.md`；任务 04–06 未修改六份冻结文档。
- 测试：`pytest -q`（任务 06 新增 `test_embedding_cache.py`、`test_runtime_streaming.py`；任务 05 新增 loader/lifecycle/import/API/UI 测试；任务 04 新增 collection/migration 测试）；全量结果见最终交付说明与报告。
- 评测：quality/gate/benchmark/loadtest 命令见 `evals/README.md`；报告明确标注合成数据、模拟 LLM、真实 Embedding + 模拟 LLM 与真实 DeepSeek 的边界。

## 11. 已知限制

- 纯 BM25 排序在固定语料的 Claim 级证据上明显弱于覆盖重排，因此不作为默认；更换语料后应重新评估覆盖权重/短名单大小。
- 固定 dev 35 题、OOD 8 条；冻结 test 仅用于最终 score-only 校验；未做大规模真实用户查询调参。
- 任务 04 的 1k/10k/100k 为合成分块数据，不能替代真实语料质量评估；构建/查询内存与磁盘数据受本机影响，报告给出的是同机相对结论。
- 任务 06 压测使用模拟 LLM 延迟与模拟嵌入（另有真实 Embedding + 模拟 LLM 小规模臂）；未做真实 DeepSeek 高并发长稳测试。单机单进程，未覆盖多 worker/gunicorn 共享 SQLite/Chroma 的部署形态。
- 嵌入缓存为进程内、无跨进程共享/失效；多实例部署需接受各进程独立缓存。
- DOCX 不解析表格；PDF 仅文本层，扫描件提示 OCR 而不做 OCR；PDF 页码高亮为页级，非像素坐标。
- Chroma 的 `active` 元数据是**全局 Chunk 级**标志，而集合归属由 `collection_chunks` 决定。同一版本被多个集合共享时，删除/重索引/回滚会先保护其他集合的映射与历史引用；但跨库“同一文档版本同时 active、其中一个库更新/恢复”的极端场景下，全局 active 可能与另一库的期望不一致，需对该库执行 reindex 或按映射校验修复（当前未做逐库独立 active 层）。
- 删除/重索引等运维操作缺少独立的全局管理 API 认证/权限层（沿用当前本地单用户工作台假设）；默认知识库名称 `default` 受保护但其他集合名可由用户创建。
- 后台导入任务为单进程内存+SQLite 状态；进程崩溃恢复依赖 staging 文件仍在，不能跨机器恢复。
- SSE 断线时若 LLM 调用已开始，检索 Trace 已落库；取消后的终态可能停留在“检索完成、无答案”，不会回滚已发生的 LLM 费用（模拟 LLM 无费用）。
- 任务 04–06 未修改 `app/knowledge_bases.py` 等既有未跟踪文件；保留所有工作区历史改动。
