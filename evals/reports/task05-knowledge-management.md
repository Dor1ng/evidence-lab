# 任务 05：知识库管理与文档生命周期验收报告

日期：2026-12-17（Asia/Shanghai）  
项目：`projects/evidence-lab`（任务 04–06 同一工作区，未触碰任务 07–11）  
相关实现：`app/ingestion.py`、`app/loader.py`、`app/provenance.py`、`app/knowledge_management.py`、`app/import_jobs.py`、`app/paths.py`、`app/metadata_store.py`、`app/main.py`、`app/static/*`  
相关文档：`docs/collection-lifecycle-and-runtime.md`、`evals/README.md`

## 1. 交付结论

| 验收项 | 状态 | 证据 |
|---|---|---|
| 同路径同内容跳过、改内容生成新版本、失败回滚/补偿、历史版本恢复 | 已完成 | `tests/test_lifecycle.py`（11 项，含恢复旧版并保留两版）、`test_api_knowledge.py`（含 `restore` 路由）；`scripts/restore_document_version.py` |
| 知识库/文档创建、删除、重索引、批量导入、分页、全文、Chunk、引用定位 | 已完成 | `tests/test_lifecycle.py`、`test_api_knowledge.py`、`test_web_ui.py`；真实浏览器 51/51 |
| PDF/DOCX 解析与页码/段落溯源；扫描 PDF 提示 OCR | 已完成 | `tests/test_loader_formats.py`（28 项）、`test_loader.py`（10 项）、`test_api_ingest.py`（6 项） |
| 大小/页数/超时限制；导入任务进度、失败重试、去重、崩溃恢复 | 已完成 | 同上；`tests/test_import_jobs.py`（6 项）；`app/import_jobs.py` |
| Web UI 管理界面（含二次确认、失败重试、引用定位、SSE 进度） | 已完成 | 真实后端浏览器验收 51/51；SSE 专项 12/12；截图 `evals/results/task05/ui/` |
| 跨库补偿、历史 Trace/共享数据保留、不破坏 `default`/`distributed-systems` | 已完成 | 真实库迁移校验 `evals/results/task05/migration/verify-live.json`；迁移前后 Trace/文档/Chunk 行数一致（93/13/103，`preservation-check.json`） |
| 真实数据保护与迁移 | 已完成 | SQLite 备份 `.runtime/backups/task04/`；真实库 active/FTS/Chroma 一致；固定 68 语料哈希未变 |
| 两个项目回归 | 已完成 | 本报告第 7 节与最终交付说明（R/A 两项目全量 pytest） |

未完成/明确不做：真实 DeepSeek 付费调用（本任务不依赖）；任务 07–11；PDF OCR 识别本身（仅提示）；DOCX 表格解析；多机/多 worker 部署下的导入任务恢复。详见第 9 节。

## 2. 实现概要

### 2.1 生命周期与版本

- 逻辑标识：`collection + logical_path`；内容标识：`document_id` + 内容哈希。同一路径相同内容重复入库返回 `skipped`；内容变化生成新 `document_id` 与 `version_number`，旧版本保留但 `is_active=0`。
- 写入顺序（staging → switch）：先写全局文档/Chunk/正文与 Chroma 向量（`active=False`）；再在 SQLite 事务中切换 `collection_documents`、`collection_chunks` 与 FTS 行；最后切换 Chroma `active`。任何一步失败触发补偿：删除新向量/FTS/未引用全局行，恢复旧映射与旧向量 active；补偿失败显式抛 `IngestError`，不吞错。
- 返回：`POST /api/v1/ingest` 保留旧字段并新增 `document_id/logical_path/version/previous_document_id/message`，`status ∈ {ok, updated, skipped}`；旧调用方不受影响。
- 重索引：从 `document_contents` 重建当前版本 Chunk/FTS/向量；删除：默认仅解除当前集合映射并移除当前集合向量，共享 Chunk 按引用保留，历史 Trace 永久保留；知识库删除：禁止 `default`，`?confirm=true` 且二次确认，返回移除计数与 `traces_preserved`。
- 历史版本恢复（操作员回滚）：`POST /api/v1/knowledge-bases/{collection}/documents/{document_id}/restore` 或 `scripts/restore_document_version.py --collection ... --document-id ... [--apply]`。恢复目标为保留的历史版本：调用 `activate_document_version` 切换 active 指针/FTS，再切换 Chroma active；**两版映射都保留**，可再次切回；Chroma 失败时补偿切回原 active 版本。与入库失败补偿（`rollback_document_version`，回退未完成发布的新版本）是两条路径。

### 2.2 跨库一致性与补偿

| 阶段 | SQLite | Chroma | FTS5 | 失败处理 |
|---|---|---|---|---|
| 1. stage | 写新 documents/chunks/document_contents，新映射行暂不激活 | upsert 新向量 `active=False` | 暂不写 | 删除已写全局行/向量 |
| 2. switch | 事务：旧 active→0，新 active→1，旧 Chunk 映射→0，新映射→1；更新 FTS | 尚未切换 | 写新 active 行、删旧行 | 事务回滚；重新按旧映射重建 FTS |
| 3. activate vectors | 映射已生效 | 新向量 active=True，旧向量 active=False | 已一致 | 恢复旧映射/旧 active，删除新向量与新 FTS 行 |
| 4. post-check | 通过 | 通过 | 通过 | 记录 `IngestError`；运维可用 `--verify`/`--rollback`/重索引恢复 |

FTS 表按集合隔离；`collection_chunks` 是同一 Chunk 被多集合引用的依据。删除文档时若 Chunk 仍被其他集合或同集合旧版本引用，只解除当前关联；共享 Chunk 的最终清理由引用计数决定，避免误删其他知识库证据。历史 Trace 与 `retrieval_traces` 行不因删除文档/知识库而删除；`delete_collection` 显式返回 `traces_preserved=true`。

### 2.3 PDF / DOCX / 限制

- PDF：`pypdf` 逐页提取，页码 1 起始；`provenance.kind=pdf_pages`，Chunk 记录页范围与 primary 页；加密、损坏、扫描件（无文本层）、超页数、超时返回稳定错误码与中文消息；扫描件明确提示需 OCR，不做伪文本。
- DOCX：`python-docx` 提取非空段落（保留样式名），段落索引 0 起始；`provenance.kind=docx_paragraphs`；不解析表格。
- MD/TXT 保持原有行为并接入同一 provenance；`Chunk.provenance_json` 持久化，Chunk 预览、`Citation`、`/traces` 透传；`locate` 接口返回字符区间与来源片段，前端按 Chunk 高亮。
- 限制：上传大小默认 50 MiB；PDF 默认最多 200 页；单文档处理超时默认 30 s；超限返回 400/413 和可读错误，不进入索引。任务 05 的导入任务对每个文件单独记录失败原因与重试次数，单文件失败不阻断其他文件。

### 2.4 后台导入任务

`POST /api/v1/knowledge-bases/{collection}/import-jobs`（multipart 多文件，202）→ staging 落盘 → `import_jobs` + `import_job_files` → 有界 `ThreadPoolExecutor` 后台执行。支持：

- 去重：同集合存在 queued/running 且指纹相同的活动任务时复用，不重复启动；
- 逐文件状态：`pending/running/ok/skipped/failed`，任务聚合 `completed/partial/failed`；消息包含跳过/失败原因；
- 重试：仅重跑 failed/pending 文件，复制 staging 并记录 `retry_of` 与尝试次数；
- 崩溃恢复：启动时把遗留 running 任务置为 `interrupted`，staging 仍可读的文件继续，缺失文件标记失败并说明原因；
- 安全：文件名经 `safe_relative_path` 规范化并拒绝路径逃逸；未知扩展名/超大小提前拒绝；集合不存在时按需创建空集合（但拒绝未迁移的 legacy Chroma 集合混写）。

任务 05 的导入为单进程后台线程 + SQLite 状态；进程退出后由 `recover_and_resume` 恢复（同一机器、同一 data 目录）。不跨机器恢复。

### 2.5 API 与 Web UI

新增接口、请求/响应字段和配置见 `docs/collection-lifecycle-and-runtime.md` 第 7–8 节。Web UI（`app/static/`）覆盖：

- 知识库切换/新建/删除（名称规则、`default` 保护、二次确认、删除后清除旧答案并刷新）；
- 分页文档列表、文档详情（版本、完整正文、Chunk）、Chunk 定位高亮、删除/重索引；
- 目录/多文件导入、进度条、逐文件失败列表、重试、成功/部分/失败/中断状态；
- 引用证据定位（页码/段落/字符区间）；
- SSE 阶段进度与已校验答案渲染；SSE 404/405/5xx/中断时回退 JSON 接口；旧答案/旧引用/旧 Trace 在切换知识库时清空，在途响应按 generation 丢弃。

## 3. 数据库与文件变更

| 变更 | 说明 |
|---|---|
| 新增表 | `collections`、`collection_documents`、`collection_chunks`、`document_contents`、`import_jobs`、`import_job_files`、`schema_migrations`；每集合 `chunks_fts_<hash16>` FTS5 虚表 |
| 新增索引 | `idx_collection_documents_one_active`（部分唯一：同集合同路径仅一个 active）、`idx_collection_documents_document`、`idx_collection_chunks_*`、`idx_import_jobs_*` |
| 既有表新增列 | `chunks.provenance_json`；`retrieval_traces.timings_ms` / 配置中的新索引字段（向后兼容读取旧行） |
| Chroma 元数据 | 向量新增 `active`（true/false）；旧向量不删除；查询可带 `where={"active": true}` |
| 文件 | PDF/DOCX 依赖 `pypdf==6.21.4`、`python-docx==1.2.0` 加入 `requirements.txt` 并安装；导入 staging 默认 `.runtime/import_staging`；无数据库文件格式破坏性重写 |

DDL 迁移是幂等的（`CREATE TABLE IF NOT EXISTS` / `ALTER TABLE` 检查列），旧库启动即可自动补齐；FTS 映射由 `scripts/migrate_collections.py` 显式补全。当前真实库：`default` 18 Chunk（3 文档，17 active，旧 README 版本 1 条 inactive）、`distributed-systems` 85 Chunk（10 文档，85 active），`--verify` 全部 `ok`，缺失映射/重复 active/内容缺失均为 0。

## 4. 验证：自动化测试

任务 05 相关测试（均通过；全量结果见最终交付）：

| 测试文件 | 数量 | 覆盖 |
|---|---:|---|
| `tests/test_lifecycle.py` | 11 | 同内容跳过、新版本切换、旧版本 inactive、失败回滚/补偿、历史版本恢复（两版均保留、可再切回）、删除/重索引、跨集合共享 Chunk、Trace 保留、`default` 保护、版本查询 |
| `tests/test_import_jobs.py` | 6 | 任务进度/聚合、失败重试、指纹去重、崩溃恢复、staging 缺失、部分成功 |
| `tests/test_loader.py` | 10 | 既有 MD/TXT 行为保持 |
| `tests/test_loader_formats.py` | 28 | PDF 页码、扫描/加密/损坏/超页/超时、DOCX 段落/样式、大小/依赖/空文档、provenance |
| `tests/test_api_ingest.py` | 6 | 同步上传旧格式兼容、PDF/DOCX API、错误码 400/413/422、重复上传 skipped |
| `tests/test_api_knowledge.py` | 3 | 知识库/文档/定位/删除/重索引/恢复版本 API、403/404/409/确认参数 |
| `tests/test_web_ui.py` | 12 | 静态资源、SSE 协议解析、回退、校验后渲染、管理界面元素与安全约束 |
| 任务 04/06 交叉相关 | 35 | `test_collection_index.py`（12）、`test_runtime_streaming.py`（9）、`test_embedding_cache.py`（9）、`test_concurrency_limits.py`（3）、`test_sqlite_concurrency.py`（2） |

合计相关测试 111 项（任务 05 本体 76 项）；真实后端浏览器验收与 SSE 专项见下节。

## 5. 验证：真实浏览器验收

使用临时 CDP 驱动（headless Chrome，真实 FastAPI 后端，隔离临时 data 目录；脚本与临时数据不属于仓库交付；截图与日志归档于 `evals/results/task05/ui/`）。

### 5.1 知识库管理（真实后端 + 真实 Embedding）

`real-backend-check.log`：**PASS 51 / FAIL 0**，浏览器错误 0。覆盖：

- 初始空库状态：`没有生效中的文档`、`第 1 / 1 页 · 共 0 个文档`、分页可见、`default` 删除禁用；
- 新建 `ui-real-kb`：创建状态、切换选中、删除按钮启用、导入目标同步、无错误；
- 后台导入 2 个真实文件：进度 100%、成功 2/跳过 0/失败 0、任务完成、文档 2/片段 2、文档行/来源/版本/状态；
- 文档详情：真实 Chunk ID/文本、版本、文档 ID、定位高亮与字符偏移、重索引成功（v1，1 个片段）；
- 删除文档：确认框含 `docs/beta.txt`、状态含移除版本/解除片段/移除向量与“历史 Trace 保留”；
- 删除知识库：确认框含 `ui-real-kb`、最终状态含移除数量与“历史 Trace 保留”、列表/服务端均移除、自动回到 `default`；
- Q&A：无资料时固定拒答、Trace 可查、进度清空、提交恢复、无未校验文本、无页内错误。

本轮过程中发现并修复了 3 个真实浏览器竞态（详见第 8 节）；修复后从 45/51 → 46/51 → **51/51**。

### 5.2 SSE 专项（真实后端 + 模拟延迟 LLM，不调用真实 DeepSeek）

`sse-check.log`：**PASS 12 / FAIL 0**，浏览器错误 0。使用 0.9 s 延迟的模拟 LLM、真实 Ingest/检索/校验/持久化与真实 SSE 端点：

- 生成中进度条可见、阶段 chip 实时出现（观测到 `queue:completed, retrieve:started, embedding:completed, vector:started` 等）；
- 最终渲染 `SSE 实时答案 [C1]`，Claim 1 条、引用 1 条、Trace 可读；
- 无错误面板、无原始未校验文本；
- 完成后进度清空、阶段 chips 清空、提交按钮恢复；
- 截图 `sse-01-progress.png`、`sse-02-answer.png`。

### 5.3 开发期 mock 后端检查

UI 开发阶段使用临时 mock 后端完成 202 项交互检查（`mock-backend-check-dev.log`，PASS 202/FAIL 0；5 条浏览器网络错误均为测试有意触发的 409/404 负例）。最终验收以真实后端 51 项 + SSE 12 项为准。

## 6. 真实数据保护与迁移核对

| 集合 | Chroma Chunk | 文档版本 | active Chunk | FTS 行数 | 缺失映射 | 重复 active | 内容缺失 | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `default` | 18 | 3 | 17 | 17 | 0 | 0 | 0 | ok（旧 README 版本 inactive，保留可追溯） |
| `distributed-systems` | 85 | 10 | 85 | 85 | 0 | 0 | 0 | ok |

- 校验快照：`evals/results/task05/migration/verify-live.json`、`inventory-live.json`；备份 `.runtime/backups/task04/evidence_lab-*.db`。`restore-document` 干跑（不切换）在真实库上验证了 `default/README.md` 的 v1/v2 版本列表与目标识别，未改动数据：`evals/results/task05/migration/restore-dry-run-live.json`。
- 迁移不删除任何旧文档/Chunk/Trace。以应用前 SQLite 备份（`.runtime/backups/task04/evidence_lab-20261217T073806Z.db`）与迁移后真实库对比：`retrieval_traces=93`、`documents=13`、`chunks=103`、`experiment_runs=0`，前后完全一致（`evals/results/task05/migration/preservation-check.json`）。`default`、`distributed-systems` 名称、文档内容、历史 Trace 均保留；`default` 仍是默认库且禁止删除。
- 固定六文档语料未被任务 04–06 修改，语料哈希仍为 `544175790591239057f25180e6d125fc483d94d5bdfc8386697c3638e3ee8c2b`。

## 7. 回归与兼容性

- 任务 05 修改后的兼容性测试：`test_api_ingest.py` 旧上传格式、`test_loader.py` 旧 MD/TXT、`test_web_ui.py` 旧预览/回退路径均通过；`/api/v1/retrieve`、`/api/v1/answer`、`/api/v1/traces/{id}` 字段保持向后兼容（新增字段可选）。
- 任务 04 的 `retrieval_index_mode=auto/legacy/fts` 与任务 05 的映射协同：旧未迁移集合走 legacy，迁移后走集合作用域 FTS；新集合自动建映射；显式 `fts` 未迁移会报错并提示先迁移。
- 两个项目全量 pytest（2026-12-17 本机，`EVIDENCELAB_RUN_SLOW=1`、`HF_HUB_OFFLINE=1`）：
  - R（`projects/evidence-lab`）：**436 passed, 1 warning in 111.98s**；日志 `evals/results/final/pytest-evidence-lab.log`。
  - A（`projects/evidence-research-agent`）：**47 passed, 1 warning in 3.92s**（未修改 A 代码）；日志 `evals/results/final/pytest-evidence-research-agent.log`。
  - 相对整理时基线（R 325 / A 47），R 新增 111 项全部通过，A 基线保持 47；无失败、无跳过。

## 8. 发现的问题与修复记录

| 问题 | 影响 | 修复 |
|---|---|---|
| `_build_citation` 未复制 `chunk.provenance` | PDF/DOCX 引用丢失页码/段落 | 复制 `provenance=hit.chunk.provenance`；`test_loader_formats` 回归 |
| 旧 PDF API 测试断言 `unsupported document extension` | 与新格式支持冲突 | 将不支持用例改为 `.xyz`，新增损坏 PDF/扫描件用例；旧错误语义保留 |
| `test_api_ingest` 中占位导入 typo | 测试收集失败 | 替换为真实测试模块 |
| 浏览器：新建/切换后，select 值在预览完成前变化 | 自动化与键盘用户看到“已选中但仍在加载”；空库/分页断言竞态 | `updateKnowledgeBaseOptions` 延迟写 `select.value` 至预览渲染后；空库先渲染再同步 |
| 浏览器：删除知识库后状态仍停在“正在删除…” | 刷新期间读到中间状态 | 最终状态在刷新前写入；选择值等预览完成后再更新 |
| 浏览器：初始加载 `knowledgeSummary` 提前显示 `0 个文档` | 预览未就绪即被判定为空 | 加载中只显示占位，预览渲染后写 summary；空库分页在渲染时同步显示 |
| 任务 05 删除/重索引异常路径 | 可能留下半状态 | 事务 + 补偿；`IngestError`；`--verify` 可查；测试覆盖 |

以上浏览器修复均在真实后端 51 项验收中复验；修复后无浏览器错误。

## 9. 限制与剩余风险

1. DOCX 表格、图片、页眉页脚不解析；PDF 仅文本层，扫描件只提示 OCR，不自动 OCR；PDF 溯源为页级而非坐标级。
2. 后台导入任务为单进程；多 worker 部署需改为外部队列/数据库租约（当前约束明确不用 Redis/Celery）；崩溃恢复依赖 staging 文件仍在。
3. 文件处理超时为加载阶段超时；超大 PDF/DOCX 之外的内存峰值未做独立硬限制（有上传大小与页数上限）。
4. 文档删除默认作用于“当前集合关联”；跨集合共享 Chunk 的回收依赖引用计数，当前不提供“全局清理孤立 Chunk”的独立运维接口（可用 `--verify`/迁移工具核对）。
5. 版本回滚分两层：失败补偿用 `rollback_document_version`（回退未完成发布的新版本）；操作员恢复历史版本用 `POST .../documents/{document_id}/restore` 或 `scripts/restore_document_version.py`（保留全部版本、可再切回，Chroma 失败有补偿）。未在 Web UI 默认放“恢复旧版本”按钮，避免误操作；文档详情列出版本供确认。另：Chroma `active` 标志是全局的，若同一文档版本被多个知识库共享并跨库切换 active，极端情况下其他库的向量 active 过滤需以映射为准/重建；删除路径已按引用保护，更新/恢复的共享版本边界见第 9 节。
6. 无认证/授权层，沿用本地单用户工作台假设；`default` 保护是名称规则，不替代权限控制。
7. 历史 Trace 不随文档删除而删除，符合“保留历史”的要求；Trace 中仍会展示已删除 Chunk 的引用快照，这是审计预期而非错误。
8. 浏览器验收使用 headless Chrome + 临时 CDP 脚本，未纳入仓库自动化；仓库内以 `test_web_ui.py`、`test_runtime_streaming.py` 与 OpenAPI 契约测试作为持续回归。
9. 真实 DeepSeek 未在任务 05 验收中调用；Q&A 真实生成路径由任务 02 历史真实实验与任务 06 模拟/异步测试覆盖；本轮 SSE 真实浏览器使用模拟延迟 LLM。

## 10. 复现与使用

```powershell
# 启动（Web UI: http://127.0.0.1:8765/，OpenAPI: /docs）
..\..\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765

# 任务 05 相关测试
..\..\venv\Scripts\python.exe -m pytest tests\test_lifecycle.py tests\test_import_jobs.py `
  tests\test_loader.py tests\test_loader_formats.py tests\test_api_ingest.py `
  tests\test_api_knowledge.py tests\test_web_ui.py -q

# 迁移盘点/校验（只读）
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --inventory
..\..\venv\Scripts\python.exe scripts\migrate_collections.py --verify
```

配置项见 `.env.example`：`EVIDENCELAB_MAX_UPLOAD_BYTES`、`EVIDENCELAB_PDF_MAX_PAGES`、`EVIDENCELAB_DOCUMENT_PROCESSING_TIMEOUT_SECONDS`、`EVIDENCELAB_IMPORT_JOB_WORKERS`、`EVIDENCELAB_IMPORT_STAGING_DIR`；任务 05 的接口与数据模型见 `docs/collection-lifecycle-and-runtime.md`。归档证据：`evals/results/task05/ui/`（截图/日志）、`evals/results/task05/migration/`（真实库校验快照）。
