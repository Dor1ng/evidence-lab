# EvidenceLab 任务 04–06 最终交付说明

日期：2026-12-17（Asia/Shanghai）  
范围：仅任务 04（集合级 FTS5/BM25 检索与性能）、05（文档生命周期、格式扩展与知识库管理）、06（并发、异步 LLM、缓存与 SSE）；任务 07–11 未实施，任务 01–03 仅作回归基线，未改默认策略。  
三份正式报告：

- [`task04-bm25-performance.md`](task04-bm25-performance.md)
- [`task05-knowledge-management.md`](task05-knowledge-management.md)
- [`task06-concurrency-performance.md`](task06-concurrency-performance.md)

架构/API/迁移/限制的长期文档：[`docs/collection-lifecycle-and-runtime.md`](../../docs/collection-lifecycle-and-runtime.md)。

## 1. 完成状态

| 任务 | 状态 | 一句话结果 |
|---|---|---|
| 04 FTS5/BM25 集合索引与性能 | **完成** | 集合作用域 FTS5 召回 + BM25 shortlist + coverage 重排；dev 质量与 legacy 持平（31/36，MRR .6403，nDCG .6122）；合成 100k：p50 42.57s → 2.41s（17.66×）、QPS 0.0233 → 0.4117、查询峰值 729.4 → 202.0 MiB；迁移/live 校验/回滚完成 |
| 05 生命周期与知识库管理 | **完成** | 同路径同内容跳过、内容变化新版本、stage→active 切换与失败补偿、旧版保留/可查/可恢复；PDF/DOCX 页码/段落溯源；后台导入进度/重试/去重/崩溃恢复；Web UI 真实浏览器 51/51 + SSE 专项 12/12；真实库 `default`/`distributed-systems` 保留且通过校验 |
| 06 并发与可观测性 | **完成** | 有界 worker pool + 队列上限/超时、嵌入/重排独立限流、单实例模型加载、SQLite 线程安全、有界查询嵌入缓存 + single-flight、异步 LLM 连接池/总截止/有限重试、SSE 进度/校验后答案/断线 Trace、阶段耗时；5/10/20 并发下健康检查 p95 从 808/1329/1673ms 降到 8.6/12.9/20.4ms，c=20 QPS 5.88 → 17.21 |
| 07–11 | 未实施 | 按指令未触碰；A 项目未修改，47 项回归通过 |

未做/未测：真实 DeepSeek 付费调用（04–06 全程未调用；真实 LLM 仍由既有任务 02 历史实验覆盖）、100k 真实文档语料、多机/多 worker 部署、PDF OCR、DOCX 表格、完整 LLM gate 臂重跑。详见第 9 节与各报告。

## 2. 改动 / 新增文件

### 2.1 任务 04

- `app/lexical_index.py`（新）：FTS5 表名派生、中英文共享分词（英文轻量词干 + CJK 整段/2-3gram）、BM25 查询、建表/写入/删除。
- `app/migration.py`（新）：只读盘点、回填计划、apply、verify、rollback、完整正文重建。
- `scripts/migrate_collections.py`（新）：`--inventory/--apply/--verify/--rollback`。
- `app/metadata_store.py`：集合映射表、FTS 写入与查询、批量按 ID 取 Chunk/Document、版本激活/回滚、引用检查、导入任务、恢复/删除。
- `app/vector_store.py`：`active` 元数据、`set_active`、按 ID 删除、集合枚举。
- `app/retrieval.py`：集合作用域向量召回、FTS 词法候选、shortlist+coverage、批量元数据、trace 字段与阶段耗时、推理限流。
- `app/config.py`、`app/models.py`：`retrieval_index_mode`、`fts_shortlist_size`、`fts_ranking_mode`、Trace/Answer 新字段。
- `evals/run_eval.py`：新检索参数与配置记录；`evals/scripts/task04_benchmark.py`（新）。
- 测试：`tests/test_collection_index.py`（12）、`tests/test_task04_benchmark.py`（2）。
- 报告/原始数据：`evals/reports/task04-bm25-performance.md`、`evals/results/task04/{quality,gate,benchmark}/`。

### 2.2 任务 05

- `app/loader.py`：PDF（`pypdf`）/DOCX（`python-docx`）适配器、限制与错误码；`app/provenance.py`（新）：Chunk→页码/段落映射；`app/chunker.py`：保存 provenance。
- `app/ingestion.py`：staged 版本写入、active 切换、失败补偿、重复跳过、`IngestResponse` 扩展。
- `app/paths.py`（新）：安全相对路径；`app/knowledge_management.py`（新）：知识库/文档/定位/删除/重索引/历史版本恢复；`app/import_jobs.py`（新）：后台导入、去重、重试、崩溃恢复。
- `app/main.py`：知识库/文档/导入任务/恢复/SSE/运行时指标 API，统一接入有界执行；`app/models.py`：请求/响应模型。
- `app/static/{index.html,app.js,styles.css}`：知识库管理、文档分页/详情/定位/重索引/删除、导入进度与重试、版本列表、SSE 进度与回退。
- `requirements.txt`：`pypdf==6.21.4`、`python-docx==1.2.0`；`scripts/restore_document_version.py`（新）。
- 测试：`tests/test_lifecycle.py`（11）、`tests/test_import_jobs.py`（6）、`tests/test_loader_formats.py`（28）、`tests/test_api_knowledge.py`（3）、`tests/test_web_ui.py`（12）、`tests/test_loader.py`（10）、`tests/test_api_ingest.py`（6）。
- 报告/原始数据：`evals/reports/task05-knowledge-management.md`、`evals/results/task05/{ui,migration}/`。

### 2.3 任务 06

- `app/concurrency.py`（新）：`BoundedRequestPool`（有界工作线程 + 有限队列 + 准入超时 + 实际队列耗时）、`InferenceLimiter`（嵌入/重排独立信号量）、`NullLimiter`。
- `app/embedding_cache.py`（新）：LRU + single-flight；key = 模型版本 + 预处理版本 + 实际输入；`CachedEmbedder` 透传文档嵌入。
- `app/llm_async.py`（新）：`AsyncDeepSeekClient`，共享连接池、关闭 SDK 重试、外层有界重试、总截止时间、非重试 4xx 快速失败；同步 `app/llm.py` 不变。
- `app/answer.py`：`prepare`（检索+门控）/`finalize`（校验+引用+持久化）拆分、取消、上传/下载阶段计时、队列计入端到端、旧接口兼容。
- `app/streaming.py`（新）：SSE 编排，阶段进度、序列号、校验后 answer、error/done、断线/取消、心跳。
- `app/retrieval.py` / `app/embedder.py` / `app/config.py` / `app/main.py`：阶段计时、缓存元数据、模型单实例、`/api/v1/answer/stream`、`/api/v1/runtime/metrics`、请求池/限流/缓存/异步客户端接入。
- 测试：`tests/test_runtime_streaming.py`（9）、`tests/test_embedding_cache.py`（9）、`tests/test_concurrency_limits.py`（3）、`tests/test_sqlite_concurrency.py`（2）、`tests/test_task06_loadtest.py`（14）。
- 压测：`evals/scripts/task06_loadtest.py`（新）、`evals/results/task06/loadtest/`、`evals/reports/task06-concurrency-performance.md`。

### 2.4 文档 / 配置 / 数据

- `.env.example` 增加任务 04–06 配置；`evals/README.md` 增加命令/产物索引；`docs/collection-lifecycle-and-runtime.md` 新增（不进入冻结六文档语料）。
- 真实数据迁移：`data/evidence_lab.db`、`data/chroma/*` 新增映射/FTS/`active` 元数据（原行保留）；备份 `.runtime/backups/task04/evidence_lab-20261217T073806Z.db`。
- 兼容性测试更新：`tests/test_answer.py`、`test_api_ingest.py`、`test_config.py`、`test_eval_dataset.py`、`test_metadata_store.py`、`test_query.py`、`test_retrieval.py`、`test_run_eval.py`、`test_vector_store.py`、`test_web_ui.py` 等。
- 未修改 `.env`、密钥、简历、历史报告/冻结数据集、A 项目；无 git commit/push。

## 3. 数据库表 / 索引变化

| 变化 | 内容 |
|---|---|
| 新增表 | `collections`、`collection_documents`、`collection_chunks`、`document_contents`、`import_jobs`、`import_job_files`、`schema_migrations` |
| 新增虚表 | 每集合 `chunks_fts_<sha256(collection)[:16]>`，列 `(body, heading, chunk_id UNINDEXED)`，`unicode61 remove_diacritics 2`；真实库当前 `chunks_fts_37a8eec1ce19687d`（default）、`chunks_fts_79dc68e50b09f1c5`（distributed-systems） |
| 新增索引 | `idx_collection_documents_one_active`（部分唯一 active）、`idx_collection_documents_document`、`idx_collection_chunks_{active,chunk,document}`、`idx_import_jobs_{collection,status}`（既有索引保留） |
| 新增列 | `chunks.provenance_json`；`retrieval_traces.timings_ms`；Trace config 新检索字段；`document_contents` 保存完整正文 |
| Chroma | 向量 metadata 新增 `active`（true/false）；旧向量不删除；Chroma 集合名称/成员保留 |
| 约束/不变量 | 每集合每条 `logical_path` 仅一个 active 版本；active Chunk 数 = Chroma active 数 = FTS 行数；删除不删 Trace；共享 Chunk 按引用清理 |
| 真实库校验 | `default`：18 Chroma / 3 版本 / 17 active / 17 FTS 行 / consistent；`distributed-systems`：85 / 10 / 85 / 85 / consistent；缺失、多余、重复 active、内容缺失均为 0 |
| 保留核对 | 备份与 live：`retrieval_traces=93`、`documents=13`、`chunks=103`、`experiment_runs=0` 完全一致 |

## 4. 新增 API / 配置

新增/变更 API（完整表见 `docs/collection-lifecycle-and-runtime.md` §7）：

- 知识库：`GET/POST /api/v1/knowledge-bases`、`DELETE /api/v1/knowledge-bases/{collection}?confirm=true`（禁止 `default`）。
- 文档：`GET .../documents`（分页/可选 inactive）、`GET .../documents/{id}`（全文/Chunk/版本）、`GET .../chunks/{chunk_id}/locate`、`DELETE .../documents/{id}?confirm=true`、`POST .../documents/{id}/reindex`、`POST .../documents/{id}/restore`。
- 导入：`POST .../import-jobs`（202 多文件）、`GET /api/v1/import-jobs/{job_id}`、`POST /api/v1/import-jobs/{job_id}/retry`、`GET .../import-jobs`。
- 问答/运行时：`POST /api/v1/answer/stream`（SSE）、`GET /api/v1/runtime/metrics`；`/api/v1/retrieve`、`/api/v1/answer`、`/api/v1/traces/{id}`、`/api/v1/ingest` 兼容保留并扩展字段。

关键新增配置（全部在 `.env.example` 文档化）：`EVIDENCELAB_RETRIEVAL_INDEX_MODE`、`FTS_SHORTLIST_SIZE`、`FTS_RANKING_MODE`；`MAX_UPLOAD_BYTES`、`PDF_MAX_PAGES`、`DOCUMENT_PROCESSING_TIMEOUT_SECONDS`、`IMPORT_STAGING_DIR`、`IMPORT_JOB_WORKERS`；`REQUEST_EXECUTION_MODE`、`REQUEST_WORKER_THREADS`、`REQUEST_QUEUE_LIMIT`、`REQUEST_QUEUE_TIMEOUT_SECONDS`、`EMBEDDING_MAX_CONCURRENCY`、`RERANKER_MAX_CONCURRENCY`、`EMBEDDING_CACHE_ENABLED`、`EMBEDDING_CACHE_MAX_ENTRIES`、`EMBEDDING_PREPROCESS_VERSION`、`LLM_ASYNC_ENABLED`、`LLM_TOTAL_DEADLINE_SECONDS`、`LLM_MAX_CONCURRENCY`、`LLM_ASYNC_MAX_CONNECTIONS`、`LLM_ASYNC_MAX_KEEPALIVE_CONNECTIONS`、`SSE_HEARTBEAT_SECONDS`、`REQUEST_TIMEOUT_SECONDS`。

## 5. 架构前后对比

**任务 04 前（legacy）**：每次查询先 `VectorStore.list_chunk_ids()` 取全库 ID，再 `MetadataStore.list_chunks_with_documents()` 加载全库 Chunk（词法一次、`_build_hits` 再一次），在 Python 内做词法打分；数据库越大，单库查询越慢；无集合映射、无 FTS、无查询计划。

**任务 04 后（FTS）**：Chroma 向量召回带 `where={"active": true}`（必要时按 active 数过采样）→ 集合 FTS5 BM25 取 top-200 shortlist → 按 ID 批量回填正文/标题 → 既有 coverage 重排 → RRF/linear/CE → 门控 → 上下文。每查询 0 次全表扫描、0 次全量 ID 列举；调用计数与 EXPLAIN 见任务 04 报告 §7.2b/§8。

**任务 05 前**：同路径更新追加新 Chunk，新旧版本同时可被召回；无文档列表/定位/删除/重索引；无 PDF/DOCX；无后台导入；旧预览 `chunk_id` 不可靠（本次前已单独修复并保留回归测试）。

**任务 05 后**：入库 staged（全局行 + 向量 `active=False`）→ SQLite 事务切映射/FTS → Chroma active；旧版 inactive 但保留；失败补偿；删除默认解除当前库关联并保留 Trace；PDF/DOCX 带页码/段落 provenance；后台任务按文件记录进度/错误/重试/恢复；Web UI 全流程管理；操作员 `restore` 可回滚到历史版本且两版都保留。

**任务 06 前**：异步路由直接在事件循环执行同步检索/LLM，慢请求阻塞健康检查；无队列上限/并发限流；无缓存；LLM 仅同步 SDK 重试；无阶段耗时/SSE。

**任务 06 后**：路由 → 有界池（worker 4 / 容量 36 / 准入超时）→ 检索（嵌入/重排独立信号量、单模型实例、查询嵌入 LRU + single-flight）→ 异步或同步 LLM（连接池/总截止/有界重试）→ 校验 → 持久化 → SSE 进度/最终校验答案；数据库按调用建连 + WAL + 写锁；Trace 记录排队/向量化/召回/合并/重排/上下文/门控/生成/校验/持久化/总耗时；队列实际等待计入 `timings.queue` 与端到端延迟。`request_execution_mode=inline` 保留为压测 before 对照。

## 6. 真实指标表

> 口径声明：任务 04 第 6 节质量是**真实 dev 检索质量**；第 7 节是**合成分块性能**（FakeEmbedder 16 维合成向量，不是质量结论）。任务 06 主矩阵是**模拟 LLM（0.12s 固定延迟）+ 假嵌入（5ms miss）**，另有**真实 bge-small + 模拟 LLM**臂；**没有真实 DeepSeek 并发压测**。机器为非独占共享 Windows 主机：任务 04 基准窗口有后台游戏 `r5apex_dx12` 等（CPU 44–100%，100k 空闲内存最低约 0.84 GiB）；任务 06 canonical 窗口主要为 msedge 等（CPU 18–35%，空闲 5.1–5.5 GiB），更早首轮高负载未用于主表。绝对时间均含相应干扰。

### 6.1 任务 04：真实 dev 质量（35 题 / 36 期望证据 / 68 Chunks）

| Arm | 路径/排序 | Recall@5 | MRR@5 | nDCG@5 | 平均/p50/p95 ms |
|---|---|---:|---:|---:|---|
| `legacy-linear` | legacy 全扫描 + linear | 31/36 (.8611) | .6403 | .6122 | 48.1 / 48.8 / 57.3 |
| `fts-linear-coverage`（默认） | FTS5 coverage + linear | 31/36 (.8611) | .6403 | .6122 | 50.8 / 50.3 / 63.1 |
| `fts-bm25-linear`（失败臂） | 纯 BM25 + linear | 24/36 (.6667) | .5868 | .5454 | 142.4 / 121.8 / 256.6* |
| `legacy-vector-only` | 仅向量 | 15/36 (.4167) | .3646 | .3465 | 36.8 / 34.1 / 47.0 |
| `fts-vector-only` | 仅向量 | 15/36 (.4167) | .3646 | .3465 | 36.2 / 36.3 / 40.6 |
| `legacy-hybrid-merge` | RRF merge-only | 25/36 (.6944) | .6194 | .5845 | 55.8 / 54.7 / 66.7 |
| `fts-hybrid-merge` | RRF merge-only | 25/36 (.6944) | .6194 | .5845 | 66.1 / 54.1 / 164.6 |
| `legacy-ce` | legacy + CE | 30/36 (.8333) | .8333 | .7185 | 5337.5 / 5374.2 / 5965.0 |
| `fts-ce` | FTS5 coverage + CE | 30/36 (.8333) | .8333 | .7185 | 5376.4 / 5395.1 / 6047.0 |

\* `fts-bm25-linear` 因补齐配置在 16:15 重跑；IR 与 top-5 逐题与旧 run 完全一致（35/35），延迟窗口不同（游戏/压测负载），不与其它 arm 的 15:17–15:28 延迟直接比较。所有 arm fallback=0；CE 35/35 `effective=cross_encoder`。默认 FTS coverage 与 legacy linear 的 top-5 对 34/35 题完全一致，质量零回退；小语料 FTS 固定开销约 +2.6ms。

### 6.2 任务 04：合成性能（1k/10k/100k，FakeEmbedder，同机共享窗口）

| Chunks | 后端 | 构建 `index_write` s | 映射+FTS s | 构建峰值 MiB | SQLite MiB | 总磁盘 MiB | 查询 p50 ms | 查询 p95 ms | QPS | 查询峰值 MiB | target top-5 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | legacy | 3.52 | 0.00 | 111.2 | 0.74 | 4.66 | 474.66 | 654.73 | 1.9863 | 102.9 | 10/10 |
| 1,000 | fts | 3.50 | 0.33 | 111.2 | 2.34 | 6.26 | 122.40 | 185.40 | 7.7139 | 99.7 | 10/10 |
| 10,000 | legacy | 24.20 | 0.00 | 120.4 | 5.92 | 34.44 | 6446.18 | 7740.16 | 0.1541 | 165.0 | 10/10 |
| 10,000 | fts | 30.55 | 4.46 | 143.9 | 22.05 | 50.60 | 392.76 | 446.92 | 2.5313 | 113.6 | 10/10 |
| 100,000 | legacy | 421.40 | 0.00 | 163.6 | 57.82 | 334.12 | 42565.01 | 45734.36 | 0.0233 | 729.4 | 5/5 |
| 100,000 | fts | 421.67 | 37.92 | 441.5 | 214.19 | 490.48 | 2410.78 | 2522.90 | 0.4117 | 202.0 | 5/5 |

- 100k p50 加速 **17.66×**、p95 **18.13×**、QPS **17.67×**；headline 100k mean legacy 42833.84ms / FTS 2429.13ms；warmup legacy 46163.5ms / FTS 8554.7ms。
- 100k 构建 `index_write` 表面几乎持平（+0.27s）是 Chroma 写入同窗口波动（legacy 395.01s vs FTS 359.17s）抵消了映射/FTS 的 37.92s；不能解读为“映射/FTS 免费”。100k 映射+FTS 约占 legacy `index_write` 的 9.0%；SQLite 磁盘 +156.37 MiB（+270.4%），总盘 +46.8%；CJK 2/3-gram FTS 额外约 1.60–1.65 KiB/Chunk。
- 调用计数：100k 每查询 legacy `list_chunks_with_documents` 2 次 + `list_chunk_ids` 1 次；FTS 两者均 0，`fts_search` 1 次、批量回读 2 次、`count_active_chunks` 1 次；EXPLAIN 见报告 §8。
- 合成 100k 查询用 5 个 measured（1 次 warmup）；1k/10k 用 10 个；target top-5 为机制校验，不是质量指标。n=5 时 p95 退化为 max。

### 6.3 任务 04：拒答阈值兼容（无 LLM 重跑）

- 重新评估（非直接沿用）：auto cutpoints 与旧扫描完全一致（CE `0.0762175098`、vector `0.4948272407`）；冻结零误杀点保持 CE `0.08/0.50`、vector `0.50/0.55`；CE 的 OOD 8/8、topic 5/7、dev false 0/24、模型调用 30/43；vector 的 OOD 7/8、topic 3/7、dev false 0/24、调用 33/43。
- 新 FTS 扫描与旧 legacy 扫描：每个来源 43/43 组分数 `max_abs_diff=0.0`（dev+OOD）；因此阈值未变是因为分数/命中未变，不是盲复用。
- 冻结 test score-only 校验：CE 仅拒 E19（score 0.002554，unanswerable），false 0/9；vector 拒 0，false 0/9；与任务 02 完整运行决策一致（CE test 15 次调用→14；vector 15→15）。
- 完整 LLM gate 臂**未重跑**；不声称 token/成本变化。原始：`evals/results/task04/gate/`。

### 6.4 任务 05：功能与真实数据验证

| 验证 | 结果 | 证据 |
|---|---|---|
| 任务 05 本体测试 | 76 项通过；全量 R 436 通过 | §7；`tests/test_lifecycle.py` 等 |
| 真实后端浏览器验收 | **51/51**，浏览器错误 0 | `evals/results/task05/ui/real-backend-check.log`；截图 r01–r06 |
| SSE 真实浏览器专项（模拟 0.9s LLM） | **12/12**，浏览器错误 0；进度/答案/Claim/引用/Trace/无原始泄漏/清空 | `evals/results/task05/ui/sse-check.log`；sse-01/02 |
| 开发期 mock UI 检查 | 202/202（5 条预期 409/404 网络错误；非真实后端最终验收） | `evals/results/task05/ui/mock-backend-check-dev.log` |
| 真实库迁移校验 | `default` 18/3/17/17 consistent；`distributed-systems` 85/10/85/85 consistent；missing/extra/dup/content=0 | `evals/results/task05/migration/verify-live.json` |
| 迁移前后保留 | traces 93 → 93；documents 13 → 13；chunks 103 → 103；experiment_runs 0 → 0 | `preservation-check.json` |
| 历史版本恢复 dry-run | `default/README.md` v1/v2 目标识别；未切换 | `restore-dry-run-live.json` |
| 文档生命周期 | 同内容 skipped、新内容 updated、旧版 inactive/可定位、切换失败回滚、两版可互切、删除保留 Trace、共享 Chunk 保护 | `tests/test_lifecycle.py` 11 项、`test_api_knowledge.py` 3 项 |
| PDF/DOCX/OCR/限制 | 28 项格式测试 + API 测试：页码/段落 provenance、扫描件 OCR 提示、损坏/加密/超页/超时/大小、定位与引用 | `test_loader_formats.py`、`test_api_ingest.py` |
| 导入任务 | 进度/成功/跳过/失败/部分、重试、指纹去重、崩溃恢复、staging 缺失 | `test_import_jobs.py` 6 项；真实浏览器导入 2 文件成功 2 |

### 6.5 任务 06：模拟下游延迟压测（before/after；canonical 重跑，451/451 自检通过）

配置：模拟 LLM 固定 0.12s；假嵌入 miss 5ms；重复查询暖缓存；每并发级 20 个 measured（+冷启动 1 + 预热 2）；c=1/5/10/20；健康探针每 25ms。`inline-cacheoff` 为同代码库 before 对照，`pool-cacheon` 为 after。canonical 窗口（16:19–16:22）后台为 msedge 等、CPU 18–35%、空闲 5.1–5.5 GiB；首轮 16:09–16:14 曾遇 `r5apex_dx12` 高负载，未用于本表。

| 并发 | inline QPS | inline p50/p95 ms | inline health p50/p95 ms | pool-cacheoff QPS | pool-cacheoff p50/p95 | pool-cacheon QPS | pool-cacheon p50/p95 | pool-cacheon health p50/p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.82 | 171.6 / 175.9 | 140.4 / 146.1 | 5.79 | 172.3 / 175.4 | 5.96 | 167.3 / 170.9 | 3.5 / 5.6 |
| 5 | 5.97 | 832.9 / 1008.6 | 634.8 / 808.7 | 15.90 | 278.9 / 346.6 | 18.08 | 236.4 / 318.2 | 4.4 / 8.6 |
| 10 | 5.83 | 1353.0 / 2750.2 | 849.0 / 1328.7 | 16.82 | 506.6 / 578.3 | 18.39 | 459.0 / 609.1 | 3.6 / 12.9 |
| 20 | 5.88 | 1712.1 / 3227.2 | 646.0 / 1673.0 | 16.07 | 747.2 / 1219.3 | 17.21 | 692.8 / 1112.2 | 4.1 / 20.4 |

- warm/miss/SSE 全部 0 错误；c=20 QPS 提升 **2.93×**（17.21/5.88）；c=5 3.03×、c=10 3.15×；c=20 健康 p95 1673.0 → 20.4ms（**82×** 降低）。
- 队列：c=10 pool-cacheon `queue` 均值 225.8ms、c=20 422.2ms，已计入 `timings.queue` 与服务端总耗时；`client_minus_server` 均值 c=10 39.1ms / c=20 97.6ms（尾部第二次 trace 写、响应序列化、HTTP/客户端调度）；inline 因在事件循环串行执行，client 端残余 1283/1936ms。`queue_timeout` 只限制准入槽等待；容量=workers+queue_limit=36；已准入请求仍可能在 executor 排队（已计入 queue）。
- 缓存：pool-cacheon 83 请求 = 1 miss + 82 hit（measured hit 100%，总体 98.8%）；`query_embedding` 均值 hit 0.12–0.15ms vs miss 5.4–5.8ms；miss 臂 hit 0%；coalesce：5 个并发同 query → 1 次 owner miss + 1 coalesced + 3 hit，embedding 调用 1 次，5/5 成功。
- 冷/热：fake 臂 cold 211.5ms（pool-cacheon）vs 暖 p50 167.3ms；真实嵌入臂 cold 239.5ms；各臂分开进程测峰值内存/CPU。
- 队列满：`pool-queuefull` 4 并发 → 2×200 + 2×429，健康 p50 3.56 / p95 4.37ms；2 个被接纳请求的 `timings.queue` 分别为 2.4ms 与 377.5ms（端到端 405.6ms / 747.1ms），2 个 429 在准入等待约 0.2s 后快速失败（247.2/246.5ms）；超时/队列满路径符合“有界+快速失败”。
- SSE 并发：5 条流 5/5 成功；每流 26 个事件、sequence 连续、无未校验文本、answer+done 完整；健康 p50 5.0 / p95 34.0ms。
- 真实 Embedding + 模拟 LLM：bge-small 单实例加载（`load_count=1`，冷加载 13.76s/13.15s，峰值 ~648.7MB）；c=1 QPS 5.93（p50 168.9ms，health p95 5.8ms）、c=5 QPS 15.39（p50 246.8ms/p95 497.6ms，health p95 11.3ms）；miss c=5 QPS 13.61（p50 290.0ms）；`query_embedding` 冷 24.81ms、暖命中 mean 0.12ms（p50 0.10–0.11ms）、真实 miss c5 均值 54.09ms。
- 超时/取消/校验失败：由 `tests/test_embedding_cache.py`（总截止、有限重试、4xx 不重试）、`tests/test_runtime_streaming.py`（SSE 取消/断线、未校验不泄漏、LLM 失败、队列满、健康）与 `tests/test_lifecycle.py`/`test_answer.py`（校验失败固定拒答）覆盖；未在负载矩阵中另设 LLM 超时臂。
- 口径：单机单进程、非独占、客户端与服务端同进程（真实嵌入臂 worker）；未做多 worker/长稳/重复实验置信区间；`request_execution_mode=inline` 是 before 对照，不用于生产。

## 7. 两个项目测试结果

| 项目 | 命令（venv） | 结果 | 日志 |
|---|---|---|---|
| R `projects/evidence-lab` | `EVIDENCELAB_RUN_SLOW=1`、`HF_HUB_OFFLINE=1`、`HF_HOME=E:\LearningForOffer\.cache\huggingface`；`..\..\venv\Scripts\python.exe -m pytest -q -o addopts=''` | **436 passed, 1 warning in 111.98s**（0 failed, 0 skipped） | `evals/results/final/pytest-evidence-lab.log` |
| A `projects/evidence-research-agent` | `..\..\venv\Scripts\python.exe -m pytest -q -o addopts=''` | **47 passed, 1 warning in 3.92s**（A 未修改） | `evals/results/final/pytest-evidence-research-agent.log` |

基线：整理时 R 325 / A 47；R 净增 111 项全部通过。任务 04–06 相关新测试：`test_collection_index` 12、`test_lifecycle` 11、`test_import_jobs` 6、`test_loader_formats` 28、`test_api_knowledge` 3、`test_web_ui` 12、`test_runtime_streaming` 9、`test_embedding_cache` 9、`test_concurrency_limits` 3、`test_sqlite_concurrency` 2、`test_task06_loadtest` 14、`test_task04_benchmark` 2，以及改写的 `test_api_ingest` 6、`test_loader` 10 等。任务 04 基准自测 2 passed；任务 06 负载工作器自检 451/451；浏览器验收 51/51 + 12/12。

## 8. 迁移 / 回滚说明

**任务 04 检索映射迁移**

```powershell
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --inventory
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --apply --backup-dir .runtime\backups\task04
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --verify
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --rollback
```

- 临时副本 `.runtime/migration-test`：apply → verify → rollback → reapply/幂等闭环通过（`test_collection_index.py` 覆盖）。
- live：先备份 SQLite（`evidence_lab-20261217T073806Z.db`），再 apply；`--verify` 通过（见 §6.4）；备份与 live 的 traces/documents/chunks 完全一致（93/13/103）。
- 回滚：`--rollback` 将 Chroma 向量恢复为全 active、删除 mapping/FTS 行，保留全局文档/Chunk/正文/Trace；`auto` 随后回退 legacy；显式 `fts` 会报未迁移。**Chroma 目录没有整目录备份**：apply 仅新增/修正 `active` 元数据，rollback 是其逆操作；若需整库快照，请在 apply 前手动复制 `data/chroma`。
- 任务 04 迁移不删除任何旧行；`default` 的 README v1 作为 inactive 版本保留，v2 为 active。

**任务 05 文档版本回滚**

- 入库中途失败：自动补偿 `rollback_document_version`，回退未完成发布的新版；测试注入 Chroma `set_active` 失败/嵌入失败，旧版继续可查、FTS/映射一致，随后可重试成功。
- 操作员恢复历史版本：`POST /api/v1/knowledge-bases/{collection}/documents/{document_id}/restore` 或 `scripts/restore_document_version.py --collection ... --document-id ... [--apply]`（默认 dry-run）。使用 `activate_document_version` 切换 active 指针/FTS/Chroma，**保留全部版本**，可再次切回；Chroma 失败时补偿切回原 active。测试 `test_restore_previous_version_keeps_both_versions_and_trace` 与 API 测试覆盖两版互切、旧版可查、FTS 一致、新旧不同时进入回答。
- 任务 04 `--rollback` 与任务 05 文档版本恢复是两套独立操作；前者回退索引迁移，后者回退单个逻辑文档的 active 版本。

**任务 06 回退**

- 配置开关即可回退：`EVIDENCELAB_REQUEST_EXECUTION_MODE=inline`（before 对照，不建议生产）、`EVIDENCELAB_EMBEDDING_CACHE_ENABLED=false`、`EVIDENCELAB_RETRIEVAL_INDEX_MODE=legacy`、`EVIDENCELAB_LLM_ASYNC_ENABLED=false`（SSE 回退同步客户端，注入同步客户端时自动回退）；无新增数据库破坏性迁移；旧 `/api/v1/answer` JSON 路径保留。
- SSE 失败时前端回退 `/api/v1/answer`；后端无需回滚数据。

## 9. 剩余问题与限制

1. **模拟边界**：任务 06 主矩阵为模拟 LLM + 假嵌入；真实嵌入臂仍是模拟 LLM；**未做真实 DeepSeek 高并发压测/长稳**；未测量真实 API 超时/限流/费用。任务 04 合成 100k 为假向量、固定主题，不是真实语义/语料结论。
2. **共享机器**：任务 04 基准窗口有后台游戏 `r5apex_dx12` 等（CPU 44–100%，100k 空闲内存最低约 0.84 GiB），绝对构建/查询时间含干扰；legacy/FTS 同窗口串行对照，相对加速比有参考意义；100k 仅 5 个 measured、p95=max。任务 06 canonical 窗口为 msedge 等（CPU 18–35%，空闲 5.1–5.5 GiB），首轮高负载未用于主表；两任务都未做多次重复/置信区间。BM25 补跑延迟窗口不同，不与其它质量臂延迟直接比较。
3. **FTS 代价**：100k 映射+FTS 直接 37.92s、SQLite 214.19 MiB（总盘 +46.8%）、构建峰值 441.5 MiB（vs legacy 163.6 MiB）；100k 下 Chroma 写入仍占 85–94%；FTS 只索引 CJK 2/3-gram 与英文轻量词干，未做同义词/停用词/分词器调参；shortlist 固定 200，未扫描。
4. **质量口径**：dev 35 题、24 题含期望证据（36 条）；test 15 题仅做最终 score-only gate 校验；每 arm 单遍；CE CPU ~5.3s/query；retrieval-only，不含回答 LLM/token/成本；CE fallback=0 未触发；完整 LLM gate 臂未重跑；无显著性检验。
5. **文档格式**：DOCX 不解析表格/图片/页眉页脚；PDF 仅文本层，扫描件提示 OCR 而不做 OCR；PDF 定位为页级（非像素坐标）；超时是处理阶段超时，未对内存峰值做独立硬限制；上传限制默认 50 MiB/200 页/30s。
6. **共享 Chunk 与 Chroma active**：Chroma `active` 是全局 Chunk 级，集合归属由映射决定；删除已按引用保护，历史版本恢复保留全部映射；但“同一版本被多个库共享、跨库切换 active”的极端场景下，另一库的向量 active 过滤可能不一致，需要 reindex/映射校验；未实现逐库独立 active 层。
7. **导入任务**：单进程线程 + SQLite 状态；无 Redis/Celery；崩溃恢复依赖 staging 文件仍在同一机器；多 worker 部署需外部队列/租约；无“全局清理孤立 Chunk”运维接口（`chunk_reference_report`/`--verify` 可用）。
8. **权限/UI**：无认证授权层（本地单用户工作台假设）；`default` 保护是名称规则；历史版本恢复仅在 API/CLI，未在 UI 放默认按钮；浏览器验证使用临时 headless Chrome/CDP 脚本，未纳入仓库持续自动化（仓库以 `test_web_ui.py`/`test_runtime_streaming.py` 契约回归）；开发期 mock 202/202 与真实后端 51/51、SSE 12/12 为不同阶段证据。
9. **并发语义**：`queue_timeout_seconds` 仅限制准入槽等待，已准入请求仍可能在 executor 排队；`queue` 耗时已计入服务端 total，`client_minus_server` 仍有 ~40–100ms 尾部（二次 trace 写/序列化/HTTP/客户端调度）；SSE 断线时检索 Trace 先落库，已开始的 LLM 费用不会回滚；缓存为进程内 LRU，无跨进程共享/失效；单机单进程，未覆盖多 worker/gunicorn。
10. **数据/权限边界**：真实库已迁移且校验通过，但未做 live `--rollback`/live 历史版本恢复切换（只在临时副本/干跑/单元测试验证）；Chroma 未整目录备份；`data/evidence_lab.db` 备份仅 SQLite；任务 07–11 未做。

## 10. 启动方式与使用说明

```powershell
# 从 projects/evidence-lab 启动；真实问答需在 .env 配置 EVIDENCELAB_LLM_API_KEY（本任务未修改 .env）
..\..\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765
# Web UI: http://127.0.0.1:8765/    OpenAPI: http://127.0.0.1:8765/docs
# 健康检查 / 运行时指标
Invoke-RestMethod http://127.0.0.1:8765/api/v1/health
Invoke-RestMethod http://127.0.0.1:8765/api/v1/runtime/metrics
```

- 环境：Python 3.11 + `..\..\venv`；模型缓存 `E:\LearningForOffer\.cache\huggingface`；离线评测/测试设 `HF_HOME`、`HF_HUB_OFFLINE=1`；不调用真实 API 即可运行 UI 管理、检索、迁移、测试与模拟压测。
- 语料/评测：固定六文档 68 Chunk 语料见 `evals/README.md`（哈希 `544175790591239057f25180e6d125fc483d94d5bdfc8386697c3638e3ee8c2b` 未变）；`.runtime/week5-v1` 为 dev 质量库，真实 `default`/`distributed-systems` 为线上库。
- 常用命令：迁移/校验/回滚（§8）；`evals/scripts/task04_benchmark.py --run|--quality-only`；`evals/scripts/task06_loadtest.py --list|--smoke|--run`；`scripts/restore_document_version.py`；测试与报告命令见 `evals/README.md` 与三份报告。
- 任务 06 对照：`EVIDENCELAB_REQUEST_EXECUTION_MODE=inline` + `EMBEDDING_CACHE_ENABLED=false` 复现 before；默认 `pool` + 缓存开启为 after；`EVIDENCELAB_LLM_ASYNC_ENABLED=false` 关闭 SSE 异步客户端。压测会等待其它重任务结束，按 `evals/results/task06/loadtest/` 的 `commands.txt` 复现。
- 任务 05 使用：UI 新建知识库 → 选择目录导入（后台任务进度/重试）→ 文档分页/详情/Chunk 定位/重索引/删除 → 历史版本恢复用 API/CLI → 问答（SSE；不支持时自动回退 JSON）→ Trace。

## 11. 面试讲述要点与可能追问

### 11.1 5 分钟讲述主线

1. **问题**：旧实现每次查询加载全库 Chunk 并取全库 Chroma ID；文档更新会追加旧版+新版；异步路由直接执行同步推理与网络请求，健康检查被拖慢；没有量化数据。
2. **检索（04）**：先建 collection↔document↔chunk 映射与每集合 FTS5；FTS5 只做有界 BM25 shortlist，再用既有正文/标题覆盖重排，所以**质量不降**而成本不再随库大小线性增长；用真实 dev 质量 + 合成 1k/10k/100k 证明，同时诚实报告磁盘/构建代价与 100k 的 Chroma 写入瓶颈、共享机器干扰。
3. **生命周期（05）**：内容哈希定版本，先 stage 后事务切 active，Chroma 单独切换并有补偿；删除只解除当前库关联并保留 Trace；PDF/DOCX provenance、后台任务、Web 管理、真实浏览器验收；最后用真实库校验/备份/保留计数证明没有破坏历史数据。
4. **并发（06）**：有界池 + 队列上限/超时 + 嵌入/重排独立信号量 + 单实例模型 + 查询嵌入 LRU/single-flight + 异步 LLM 总截止/重试预算 + SSE 只发校验结果。压测显示 c=20 健康 p95 从 1673ms 降到 20ms、QPS 提升约 3×；同时报告模型加载 13.8s、真实嵌入仍用模拟 LLM、超时/取消/队列满/校验失败的覆盖边界。
5. **可复现性**：每个数字对应命令和原始文件；已知限制/未测项单独列；不把合成指标当质量、不把模拟当真实 API。

### 11.2 可能追问（简要答法）

| 追问 | 回答要点 |
|---|---|
| 为什么用 FTS5 而不是向量/ES/trigram？ | 需求是消除全量扫描、保持轻量无外部服务；SQLite 已有、FTS5 可用；CJK 2/3-gram + 英文词干解决中文检索；向量仍由 Chroma 负责语义，FTS 补词法/专名/短查询；ES/Redis/Celery 被约束排除。 |
| 纯 BM25 为什么 24/36，而 coverage 31/36？ | 固定语料的 Claim 级证据常需正文+标题覆盖、而非单列词频；纯 BM25 作为失败/分析臂保留，不静默当默认；coverage 复用旧词法评分，所以与 legacy 命中一致。 |
| 少了全表扫描如何保证不丢候选？ | 向量 `where active=true` + 按 active 数过采样；FTS BM25 shortlist 200；两者合并后仅按 ID 批量取原文；调用计数/EXPLAIN 验证 0 次全表与 0 次全量 ID 列表；`auto` 对未迁移集合回退 legacy。 |
| 100k 构建为什么几乎没变慢？ | 表面 index_write +0.27s 是 Chroma 写入同窗口波动（FTS 少 35.84s）抵消映射 37.92s；必须看 `mapping_fts_seconds` 与分阶段；磁盘 +46.8%、峰值 +278MB 是真实代价；Chroma 写入仍占 85–94%。 |
| 共享机器/5 个查询可信吗？ | 相对加速比同窗口串行对照；绝对数含后台负载；100k p95=max、n=5；报告列出 monitor 与限制；不用于质量结论；需独占机器/更多重复才算生产容量规划。 |
| 旧版可查但不会进入回答，怎么做到？ | `collection_documents.is_active` + `collection_chunks.is_active` + FTS 表行 + Chroma `active` 四层一致；旧版映射保留但 active=0；FTS/向量查询只看 active；删除/恢复有补偿与校验；测试覆盖新旧互切、FTS/向量/FTS 一致。 |
| 跨库共享 Chunk 删除会不会误删别的库？ | 共享行按引用保留，删除只解除当前集合映射；测试 `test_delete_document_preserves_other_kb_and_history`；Chroma active 全局的极端共享版本切换边界已在限制中说明。 |
| 切换失败如何回滚？ | 先写全局行/向量 active=false；SQLite 事务切映射/FTS；Chroma 切换失败则 `rollback_document_version` + 恢复旧 active/删新向量；注入失败测试覆盖；操作员恢复用 `restore` 保留两版。 |
| 为什么不用 Celery/Redis 做导入？ | 约束明确不用；单进程有界线程 + SQLite 状态 + staging + 启动恢复满足本地工作台；多 worker 部署是已知未测，需外部队列/租约。 |
| 为什么 SSE 不直接流 token？ | 需求是进度 + 最终校验通过结果；流 token 会暴露未校验内容；先持久化检索 Trace，断线可按 trace 查；`answer` 事件是完整 `AnswerResponse`；校验失败也走固定拒答。 |
| 队列满/超时/取消怎么处理？ | 容量 workers+queue_limit=36，准入超时 429；`timings.queue` 含准入+executor 等待；取消检查点保存 `request_cancelled` Trace、零 token；SSE 断线保留检索 Trace；测试覆盖。 |
| 缓存 key 为什么包含实际输入/预处理/模型？ | expanded query 才是实际送模型输入；模型版本来自本地快照 commit/名称；预处理版本显式；防止换模型/换扩展复用旧向量；single-flight 避免并发重复调用；失败不缓存。 |
| 异步 LLM 的重试会不会放大成本？ | SDK retries=0，外层只一个有界循环：max_retries + 总 deadline；4xx（除 429）不重试；每次 timeout=min(request, remaining)；测试覆盖重试、4xx、总截止；同步 `/answer` 仍走原客户端。 |
| 真实模型测了吗？ | 真实 bge-small 嵌入 + 模拟 LLM 测了（加载 13.8s、c1/c5 QPS、miss、峰值 648MB、单实例 load_count=1）；真实 DeepSeek 04–06 未调用，不伪造；任务 02 有历史真实调用记录；SSE/异步客户端用假异步客户端测试。 |
| 权限/安全有什么？ | 本地单用户工作台假设；路径规范化防逃逸、上传大小/页数/超时、删除/恢复需确认、`default` 禁止删除；无认证授权，不能直接公网暴露；错误信息不含密钥。 |
| 下一步做什么？ | 07–11 未实施；若要生产化：独占机器重复压测/多 worker 共享存储、真实 LLM 超时/限流压测、FTS shortlist/分词/磁盘调参、共享 Chunk active 分层、Chroma 整目录备份、导入队列租约、权限与审计。 |

## 12. 交付物索引

- 报告：`evals/reports/task04-bm25-performance.md`、`task05-knowledge-management.md`、`task06-concurrency-performance.md`、本文件。
- 测试日志：`evals/results/final/pytest-evidence-lab.log`、`pytest-evidence-research-agent.log`。
- 任务 04：`evals/results/task04/{quality,gate,benchmark}/`；脚本 `evals/scripts/task04_benchmark.py`、`scripts/migrate_collections.py`。
- 任务 05：`evals/results/task05/{ui,migration}/`；脚本 `scripts/restore_document_version.py`。
- 任务 06：`evals/results/task06/loadtest/`（`summary.json`、`per_request.{jsonl,csv}`、`health_probes.jsonl`、`machine_load.json`、`workers/`、`commands.txt`）；脚本 `evals/scripts/task06_loadtest.py`。
- 文档：`docs/collection-lifecycle-and-runtime.md`、`evals/README.md`、`.env.example`。
