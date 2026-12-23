# 任务 04：FTS5/BM25 检索性能与质量报告

**日期**：2026-12-17（Asia/Shanghai）  
**代码版本**：`projects/evidence-lab`，`git rev-parse HEAD` = `07ed1bc77aeda58d8827fbfb321341b0ae7f8884`（任务 04 改动位于未提交 worktree；本任务未做 commit/checkout/reset）。  
**写作用域**：`evals/scripts/task04_benchmark.py`、`evals/results/task04/benchmark/`、`evals/reports/task04-bm25-performance.md`、`tests/test_task04_benchmark.py`。未修改 `app/*`、`docs/*`、`evals/results/task04/quality/`、`evals/results/task04/gate/`、`data/*`、`.runtime/week5-v1`。  
**数据边界**：第 6 节是**真实 dev 质量语料**（6 文档 / 68 chunks / 35 dev 题）；第 7 节是**合成性能语料**（1k/10k/100k chunks、FakeEmbedder、已知查询）。两者严格分开，合成结果不用于任何质量结论。

## 0. 结论摘要（TL;DR）

1. **质量保持**：默认两阶段 FTS（BM25 shortlist 200 + 等权 body/heading coverage 重排）与 legacy 全扫描在真实 dev 上指标**完全相同**：Recall@5 `31/36`、MRR@5 `0.640278`、nDCG@5 `0.612180`；24/35 题的 top-5 chunk 列表完全一致，且**没有任何一题**的证据覆盖数下降。纯 BM25（`fts_ranking_mode=bm25`）只有 `24/36`（MRR `0.586806`、nDCG `0.545447`），损失集中在 E27、E30、E31、E35、E37；coverage 二阶段是保住质量的关键，不是可选装饰。BM25 分析臂已按正确 flags 重跑补齐配置，IR 指标与 top-5 逐题不变（§6.5）。
2. **规模收益**：合成性能语料 1k 时 FTS 已快于 legacy（p50 `122.40ms` vs `474.66ms`，`3.88×`）；10k 时 p50 `392.76ms` vs `6446.18ms`（`16.41×`）、QPS `2.5313` vs `0.1541`；100k 时 legacy p50 42565.01ms、FTS 2410.78ms（17.66×），QPS 0.0233 vs 0.4117（17.67×）；legacy 查询峰值 729.4 MiB、FTS 202.0 MiB。legacy 每查询实际做 2 次 `list_chunks_with_documents` + 1 次 `list_chunk_ids`，FTS 均为 0，只做 BM25 MATCH + 2 次按 ID 批量读取。
3. **构建/磁盘代价**：FTS 增量是映射 + FTS 阶段。10k：`replace_collection_mapping` `4.46s`，`index_write` `24.20s → 30.55s`（`+6.35s`，`+26.2%`）；SQLite `5.92 → 22.05 MiB`（`+16.13 MiB`），总磁盘 `34.44 → 50.60 MiB`（`+46.9%`）；Chroma 基本不变（`28.52 → 28.54 MiB`）。100k 时 legacy/FTS 构建 `index_write` 分别为 421.40s / 421.67s；100k 映射+FTS 直接耗时 `37.92s`，但同窗口 Chroma 写入波动（legacy 395.01s vs FTS 359.17s）使总 `index_write` 几乎持平（`+0.27s`），**不能**解读为"映射/FTS 免费"；100k 磁盘：legacy 334.12 MiB → FTS 490.48 MiB。CJK 2/3-gram 倒排索引使 FTS 额外约 `1.60–1.65 KiB/chunk`。
4. **小语料与查询计划**：68-chunk 真实质量语料上，FTS coverage 平均 `50.78ms` 比 legacy `48.14ms` 高约 `2.64ms`（`+5.5%`）——语料太小时全扫描很便宜，FTS 的固定开销反而占优；1k 合成语料开始反转。EXPLAIN 证实：FTS `MATCH` 走 `VIRTUAL TABLE INDEX`（无 `chunks` 全表扫描），按 ID 批量回填走 3 个索引 `SEARCH`；legacy 对照为 `SCAN c` + 临时 B-tree。
5. **兼容性**：root 在 dev+OOD 上**重新评估**了拒答阈值（非盲复用）：auto 切点与冻结零误杀点均不变；legacy 与 FTS 扫描的 43/43 组分数 `max_abs_diff = 0.0`；冻结 test 仅做 score-only 验证，与 task02 全量决策一致；**task04 未重跑完整 LLM gate 臂，不声称 token/cost 变化**。详见第 10 节。
6. **迁移/完整性/回滚**：迁移工具 `scripts/migrate_collections.py`（inventory/apply/verify/rollback）+ `app/migration.py` 已在临时副本与 live 数据验证：`default` 18/3/18/17/17、`distributed-systems` 85/10/85/85/85，`consistent=true`，缺失/多余/重复/内容不一致均为 0；备份与 live 的 traces=93/docs=13/chunks=103 完全一致；回滚为"Chroma active 元数据 + mapping/FTS 写入"的逆操作（**Chroma 目录未整体备份**）。详见第 11 节。

> **共享机器口径（重要）**：全部时间数字来自一台**非独占**的 Windows 机器，测量期间存在非项目后台负载（游戏 `r5apex_dx12`、浏览器、音乐/通讯等）；未做 CPU 绑核/独占；legacy/FTS 与 9 个质量 arm 均在**同一串行窗口**内测量。绝对时间包含干扰、100k 可能触发换页；原始数字全部保留，未删除/未重算。详见 §1.2 与 `machine-load-monitor.log`。

## 1. 实验环境

### 1.1 硬件与软件（`environment.json`）

| 项目 | 值 |
| --- | --- |
| 操作系统 | Windows 10.0.26300（`Windows-10-10.0.26300-SP0`） |
| CPU | 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz，16 逻辑处理器 |
| 内存 | 总计 15.81 GiB；任务开始时可用 1.64 GiB |
| 磁盘 | `E:\LearningForOffer\projects\evidence-lab` 所在卷 350.0 GiB，可用 150.25 GiB |
| Python | 3.11.9（CPython，`E:\LearningForOffer\venv\Scripts\python.exe`） |
| SQLite / FTS5 | 3.45.1 / `fts5_available=True` |
| 关键包 | chromadb `1.5.9`、numpy `2.4.6`、pydantic `2.13.5`、pydantic-settings `2.15.0`、sentence-transformers `5.7.0`、pytest `9.1.1` |
| 代码 | HEAD `07ed1bc77aeda58d8827fbfb321341b0ae7f8884`，工作区有任务 04 未提交改动 |
| 加速器 | 无 GPU（CPU-only；合成基准不需要模型，真实 CE 臂在 CPU 上运行 `BAAI/bge-reranker-base`） |

### 1.2 共享机器与后台负载（精确口径）

- 机器为**单机、非独占**。测量期间 PID `652`（`r5apex_dx12`，非本项目、用户侧进程，开始于 `15:33:33`）持续运行；本任务**未** kill/suspend 任何非项目进程，也未做 CPU 绑核或优先级隔离。
- `environment.json` 在 `2026-12-17T15:46:56.726871+08:00` 记录开始时可用物理内存 **1.64 GiB**。
- 独立的 `machine-load-monitor.log` 每 10s 采样空闲物理内存、系统 CPU 负载、游戏进程累计 CPU 秒、本任务 Python 进程数/总工作集；采样覆盖 15:48:29–16:10:13：空闲物理内存最低 0.84 GiB，CPU 负载 44%–100%。
- 整个串行窗口内游戏进程约消耗 **3.65 个 CPU 核**（按首末快照的 `game_cpu_s` 差/墙钟折算），CPU 负载多数时间在 80%–100%；系统可用物理内存多数时间在 1–2 GiB。
- **按规模窗口的内存快照**（monitor 日志；`free` 单位 GiB）：

| 规模 | 窗口（本地时间） | 窗口前空闲 | 窗口后空闲 | 窗口内最低空闲 | CPU 负载 | 游戏进程约合核数 |
| --- | --- | --- | --- | --- | --- | --- |
| 1000 | 15:47:35–15:48:10 | 1.64 | 1.63 | 1.63 | — | — |
| 10000 | 15:48:10–15:50:43 | 1.64 | 1.7 | 0.93 | 82–100% | 4.08 |
| 100000 | 15:50:43–16:09:52 | 1.45 | 1.57 | 0.84 | 44–100% | 3.59 |

- 备注：monitor 首个采样在 `15:48:29`，1k 窗口早于该时刻，其"窗口前"取 `environment.json` 的开始时空闲内存、"窗口后"取 monitor 首个采样；CPU/游戏核数列对 1k 记为 `—`。
- 影响：① 绝对构建/查询时间包含后台干扰，100k 的 SQLite/FTS/Chroma 写入与 legacy 全扫描均可能受 CPU 竞争与换页影响；② legacy 与 FTS 在同一串行窗口内交替测量，相对加速比仍具参考价值，但不应与"独占机器"数字直接比较；③ 质量臂延迟同理（§6.5），因此性能结论只使用第 7 节合成基准，质量结论只使用第 6 节指标，两者不交叉引用延迟。
- 本任务未观察到 OOM/超时/worker 失败；100k 未发生被丢弃或静默重试。

### 1.3 代码与数据快照

- 工作区 HEAD `07ed1bc77aeda58d8827fbfb321341b0ae7f8884`；任务 04 的 `app/retrieval.py`、`app/metadata_store.py`、`app/lexical_index.py`、`app/config.py`、`evals/run_eval.py` 等改动在 worktree 中（未 commit）；本报告不修改这些文件。
- 真实质量语料：`.runtime/week5-v1`（collection `week5-v1`，6 文档 / 68 chunks）在基准中**只读**；合成基准使用独立 `.runtime/task04-bench/{size}-{backend}`，不触碰 `data/chroma`、`data/evidence_lab.db`、`.runtime/week5-v1`、quality/gate 结果。
- live 数据状态：`data/evidence_lab.db` + `data/chroma` 已由 root 完成迁移与 `--verify`（`default`、`distributed-systems` 两个集合；见 §11）；本任务基准未对这些 live 数据执行 apply/rollback，也未修改其内容。
- 真实 CE 臂（`legacy-ce`/`fts-ce`）由 root 运行：`rerank_mode=cross_encoder`、`rerank_model=BAAI/bge-reranker-base`、`rerank_device=cpu`、`rerank_local_files_only=true`、`rerank_fallback=linear`；`HF_HOME=E:\LearningForOffer\.cache\huggingface`。合成基准不使用 HF 缓存/不加载任何模型。
- 质量 JSONL 的逐文件 sha256、字节数、mtime 记录在 `quality-metrics.json` 的 `arms[*].file_sha256` 等字段；问题集 sha256 `e9fb653426d8f644f67f389b18e045d80be6340bb5b9e5a5dc7bb37fabb89c8e`。

## 2. 数据与语料（合成 vs 真实严格分开）

### 2.1 真实 dev 质量语料（仅第 6 节使用）

- 语料：`.runtime/week5-v1`，6 文档 / **68 chunks**，collection `week5-v1`；Week 5 冻结快照，`evals/results/task04/quality/` 下 9 个 JSONL 由 root 生成（`evaluation_mode=retrieval`，无回答 LLM 调用）。
- 问题集：`evals/datasets/questions.jsonl` 共 **50** 题；9 个 arm 运行的是冻结 **dev split 35 题**（`evals/splits.json`），其中 **24** 题含 `expected_sources`（共 **36** 条 expected evidence），另 **11** 题无期望证据（`evaluate_retrieval` 跳过）；**15 道 test 题未运行**。
- 评测调用：`evals.retrieval_metrics.evaluate_retrieval(questions, results, k=5, hits_field="candidate_hits")`。该函数要求 question ID 与 result ID 完全一致，因此传入的是"有结果的全部 35 道 dev 题"；`quality-metrics.json` 明确记录 `question_count=50`、`evaluated_question_count=24`、`skipped_question_ids`（11 个）、`test` 未运行。**没有**把 15 道 test 题用空结果补齐（那会改变 Recall 分母）。
- 指标口径：Recall@5 = 命中的 expected evidence / 36；MRR@5 = 首个覆盖命中排名的倒数均值（24 道有效题）；nDCG@5 = 首次覆盖二值相关标签的 nDCG。逐题明细在 `quality-metrics.json` 的 `arms[*].per_question`。

### 2.2 合成性能语料（仅第 7 节使用）

- 规格：`corpus_spec=task04-synthetic-v2`、确定性、`seed=20260404`、无随机状态；每 chunk 为中文/英文混合技术文本（实测 121–138 字符，均值约 131），每 chunk 含唯一 marker token `benchNNNNNNN`，标题路径含主题与 marker；每文档生成到一份 JSONL，构建时流式读取。
- 规模与形状：

| chunks | 文档数 | chunks/文档 | 总 chunks | 查询数 | 语料生成 s | 语料 JSONL MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 1000 | 100 | 10 | 1000 | 10 | 0.047 | 0.59 |
| 10000 | 200 | 50 | 10000 | 10 | 0.358 | 5.62 |
| 100000 | 1000 | 100 | 100000 | 5 | 3.847 | 55.94 |

- 查询：每个查询对应一个确定性目标 chunk（`targets = i*size//count`），查询文本由"共享中文技术词 + 目标主题中英文 + 目标唯一 token + 日志复制/一致性"组成；全部 measured 查询互不相同，另加 1 条独立的 warmup 查询（不属于 measured）。示例：

- 1000：`分布式 共识算法 consensus bench0000000 日志复制 一致性` → target `bench-chunk-0000000`（共 10 个查询）
- 10000：`分布式 共识算法 consensus bench0000000 日志复制 一致性` → target `bench-chunk-0000000`（共 10 个查询）
- 100000：`分布式 共识算法 consensus bench0000000 日志复制 一致性` → target `bench-chunk-0000000`（共 5 个查询）

- 嵌入：**合成、确定性 fake hash 向量**，维度 **16**（Chroma HNSW cosine）；chunk 向量 = `sha256(spec|embedding|chunk_id|text)` 归一化；查询向量为常量派生的固定向量（`FakeEmbedder.embed_query` 恒返回同一向量）；不加载模型、不调用 API、不需要 HF 缓存。16 维仅为降低 100k 写入成本，向量无语义、不用于质量判断。
- 每个查询只做一次 warmup 后进入 measured；`persist=False`（不写 trace，worker 校验 `traces.before == traces.after` 且 `written=0`）。

## 3. 实现方案与对照设计

### 3.1 索引结构与查询路径（任务 04 设计）

- **集合映射**：`collection_documents` / `collection_chunks` 记录 collection→document/chunk 的活跃成员；`retrieval_index_mode=legacy` 完全不使用映射；`fts` 要求集合已迁移（否则报错，不静默回退）；`auto` 仅在映射与 FTS 表均存在时走 FTS，否则回退 legacy 并记录 `backend_fallback_reason`。
- **每集合 FTS5**：表名 `chunks_fts_<sha256(collection)[:16]>`，`body, heading, chunk_id UNINDEXED`，`tokenize='unicode61 remove_diacritics 2'`；只索引活跃 chunk。表本身是集合隔离边界（跨集合不可能命中）。
- **分词**：索引与查询共用 `app.query.query_terms`（英文标识符整体保留 + 简单复数归一；CJK 连续串索引整串 + 2/3-gram），索引存空白分隔 token 串；FTS 查询由 token 生成安全 OR 表达式。
- **BM25**：`-bm25(table, 1.0, 0.2)`（body 权重 1.0、heading 权重 0.2），降序 + chunk_id 升序稳定排序；取 `fts_shortlist_size=200`。
- **coverage 二阶段（默认）**：对 BM25 top-200 shortlist 按 ID 批量回填 chunk 文本/标题后，计算既有等权 body/heading coverage 分数（heading 权重 0.2），再取前 `candidate_pool_size=20`；`fts_ranking_mode=bm25` 则直接使用 BM25 顺序（对照/失败分析）。
- **向量路径**：查询向量 + Chroma HNSW cosine top-20；FTS 模式用 `where={"active": true}` 快路径，且在映射活跃数/Chroma 数不一致时退回有界 overfetch + SQLite 映射过滤（不 list 全量 ID）；legacy 模式仍走原路径。
- **合并与重排**：`rerank_mode=linear`（0.5 向量 + 0.5 词法，min-max 归一化），`candidate_pool_size=20`、`top_k=5`、`context_k=5`、`source_diversity_penalty=0.05`、`context_dedup_enabled=true`；无证据门（`evidence_gate_enabled=false`）。
- **legacy 对照**：`retrieval_index_mode=legacy` 强制旧路径；该路径每次查询先 `VectorStore.list_chunk_ids()` 拿到全部 Chroma ID，再 `MetadataStore.list_chunks_with_documents()` 全表加载做词法打分；`_build_hits` 在未传 `records` 时会再次全表加载。因此 legacy 每查询 **2 次全表扫描 + 1 次全量 ID 列表**（计数见 7.2b），这是任务 04 要消除的成本。

### 3.2 构建对照与口径

- **legacy 构建**：`save_document_and_chunks`（documents/chunks 写 SQLite）+ Chroma 向量（`ids/embeddings/documents/metadatas` 与 `VectorStore.upsert_chunks` 完全一致）；无 collection 映射、无 FTS。
- **FTS 构建**：与 legacy 完全相同的 SQLite 文档/chunk 与 Chroma 向量，然后在全部写入完成后调用 `MetadataStore.replace_collection_mapping(collection, records)`（写入 `collection_documents`/`collection_chunks` 并构建 FTS5 表；`records` 使用轻量 `_MappingChunk` 视图，避免为 100k 再物化一遍 pydantic Chunk）。
- **Chroma 写入器**：按任务要求"分批构建"，直接 `collection.upsert` 每批 **500 chunks**（两端一致）；构建校验从 Chroma 抽样回读首/中/末 3 个 chunk，比对 documents、metadata、embeddings 均一致（`verification.chroma_payload.ok`）。生产 ingestion 是逐文档 `upsert_chunks`；本基准构建时间是索引写入吞吐，不是生产导入端到端时间。
- **时间口径**：`index_write_seconds` 从读取缓存语料开始到全部写入/映射完成，**不含**语料生成与 store/Chroma client 启动（`setup_seconds` 单列）；`sqlite_write_seconds`/`chroma_upsert_seconds`/`mapping_fts_seconds` 为各阶段调用计时之和（含解析/构造与 fake embedding 生成；不严格相加等于 wall）；`generation_seconds` 单列且不计入。两后端读取同一份缓存语料。
- **验证**：构建 worker 校验文档/chunk/向量计数、映射活跃文档/chunk 数、FTS 行数与活跃数一致、Chroma 抽样 payload；任一失败则 `status=verification_failed` 并保留 raw。
- **配置**：`retrieval_index_mode` 显式 `legacy`/`fts`（绝不 auto）；`fts_ranking_mode=coverage`、`fts_shortlist_size=200`、`rerank_mode=linear`、`candidate_pool_size=20`、`top_k=5`、`context_k=5`、`lexical_heading_weight=0.2`、`rerank_vector_weight=0.5`、`rerank_lexical_weight=0.5`、`evidence_gate_enabled=false`。完整配置见 `summary.json` 的 `config` 与各 worker `settings`。

### 3.3 查询 worker、计数器与查询计划

- **子进程隔离**：`--run` 串行启动 6 个 build + 6 个 query worker（每个 size×backend 各一个），`--build`/`--query` 也可单独运行；峰值工作集（psapi `PeakWorkingSetSize`，进程生命周期口径，含导入/Chroma 启动/warmup）归属该 worker。
- **计数器**：`CountingMetadataStore`/`CountingVectorStore` 仅在本基准进程内包裹 app 类（不修改 app），逐查询记录 `list_chunks_with_documents`、`get_chunks_with_documents_by_ids`、`fts_search`、`count_active_chunks`、`rebuild_fts`、`vector.search`、`vector.list_chunk_ids`、`vector.count` 增量；并校验 trace 的 `lexical_backend`、`collection_mapping_used`、`backend_fallback_reason`、`fts_ranking_mode/shortlist`、`fts_table` 是否符合预期（不符则 `verification_ok=false`）。
- **EXPLAIN QUERY PLAN**：在构建后的实际 runtime DB 上对 4 类 SQL 执行 `EXPLAIN QUERY PLAN` 并保存原文：FTS MATCH（BM25 top-200）、按 ID 批量回填（`_CHUNK_DOCUMENT_SELECT` + `collection_chunks` 连接，20 个 ID）、legacy 全表扫描（与 `list_chunks_with_documents` 同 SQL）、`count_active_chunks`。另计算派生布尔（是否 VIRTUAL TABLE INDEX、是否出现 `SCAN c/chunks`、批量回填是否全 SEARCH、legacy 是否全扫描/TEMP B-TREE）。

### 3.4 内存与磁盘口径

- **峰值内存**：`evals.retrieval_metrics.measure_peak_memory` → Windows `psapi.PeakWorkingSetSize`（作用域 `process_lifetime`，在隔离子进程中采集；包含 Python 导入、Chroma client/HNSW 加载、warmup/构建阶段）；未做增量 RSS 拆分；非独占机器上可能因换页而与独占环境不同。
- **磁盘**：构建完成后对 SQLite 执行 `PRAGMA wal_checkpoint(TRUNCATE)`，再统计 `evidence_lab.db` + `-wal` + `-shm`、`chroma/` 递归、整个 runtime 目录；FTS 增量 = 同语料 FTS runtime SQLite 总量 − legacy runtime SQLite 总量（两端 documents/chunks 相同；`dbstat` 不可用，未做逐表物理页拆分）。Chroma 侧 delta 仅作写入噪声参考。

## 4. 指标定义

| 指标 | 定义 |
| --- | --- |
| `index_write_seconds` | 缓存语料读取 + SQLite 文档/chunk 写入 + Chroma 批量向量写入 +（FTS）映射/FTS 构建的墙钟；**不含**语料生成与 store 启动；两端同口径 |
| `generation_seconds` | 合成语料流式生成 + JSONL 哈希的墙钟；单列，不计入构建对比 |
| `mapping_fts_seconds` | 仅 FTS 端：`replace_collection_mapping` 调用墙钟（含 mapping 行 + FTS tokenization/写入） |
| 查询延迟 | `RetrievalService.retrieve(query, persist=False)` 的 `perf_counter` 墙钟（ms），含 fake query embedding、Chroma 查询、词法、合并、重排、上下文选择；不含 trace 落库与结果写盘；warmup 1 次不计入统计 |
| p50 / p95 | nearest-rank 百分位（与 `build_v1_report.percentile` 同式，`ceil(p*n)-1`）；n=5/10 时 p95 等于最大值，仅作尾部参考 |
| QPS | `measured 查询数 / sum(measured 延迟秒)`；不含 warmup 与写盘 |
| 峰值工作集 | psapi `PeakWorkingSetSize`（worker 进程生命周期）；单位 MiB |
| 磁盘 | SQLite（db+wal+shm，checkpoint 后）、Chroma 递归、runtime 总计；`bytes/chunk`；FTS 增量（同语料差分） |
| Recall@5 / MRR@5 / nDCG@5 | 真实质量：`evaluate_retrieval(k=5, hits_field="candidate_hits")`，覆盖标签为"首个命中即覆盖"二值；分母/均值见 §2.1 |
| CE fallback 计数 | 一行满足 `rerank_fallback=true` 或 `rerank.fallback=true` 或 `effective_rerank_mode != requested` 即计 1；另记录 `scorer.loaded` 与 `effective_modes` |
| target top-5 | 合成冒烟：已知 target chunk 是否进入 `candidate_hits` 前 5；非质量指标 |

## 5. 复现命令、运行记录与产物

### 5.1 命令（从 `projects/evidence-lab` 运行）

```powershell
# 环境说明
..\..\venv\Scripts\python.exe evals\scripts\task04_benchmark.py --help
# 仅重算真实质量表（不跑重 CPU 基准）
..\..\venv\Scripts\python.exe evals\scripts\task04_benchmark.py --quality-only
# 完整串行基准：1k/10k/100k × legacy/fts + 质量表 + 查询计划
..\..\venv\Scripts\python.exe evals\scripts\task04_benchmark.py --run
# 单 worker（调试/复现单点；--build 会重置该 size-backend 的 runtime）
..\..\venv\Scripts\python.exe evals\scripts\task04_benchmark.py --build --size 1000 --backend legacy
..\..\venv\Scripts\python.exe evals\scripts\task04_benchmark.py --query --size 1000 --backend fts --queries 10
# 重跑纯 BM25 分析臂，补齐 fts_ranking_mode=bm25 / fts_shortlist_size=200 配置
# （在 task06 负载矩阵结束后单独运行；不要与其它重任务并发）
..\..\venv\Scripts\python.exe evals\run_eval.py --data-dir .runtime\week5-v1 --collection week5-v1 --split dev --retrieval-only --context-k 5 --candidate-pool-size 20 --repeat-index 0 --rerank-mode linear --retrieval-index-mode fts --fts-ranking-mode bm25 --experiment-name task04-quality-fts-bm25-linear --output evals\results\task04\quality\fts-bm25-linear.jsonl
# 重算质量表（读取 9 个 JSONL；不跑合成基准）
..\..\venv\Scripts\python.exe evals\scripts\task04_benchmark.py --quality-only
# 单元/端到端测试（100 chunks、5 查询、临时 runtime/output，无模型/API）
..\..\venv\Scripts\python.exe -m pytest tests\test_task04_benchmark.py -q
```

- `--run` 默认在开始重 CPU 工作前等待 9 个质量 JSONL 全部存在且文件大小稳定 `--quality-stability-seconds=30` 秒；本次运行质量文件已由 root 完成，脚本仍执行了稳定性等待（`summary.quality_wait`）。
- `--run` 默认查询数：1k/10k 各 10 个 measured、100k 5 个 measured（另各 1 个 warmup）；可用 `--queries 10` 或 `--queries 10 10 5` 覆盖。100k 用 5 个是任务允许的最小值，原因是 legacy 每查询需全量扫描 100k chunks；详见 §13。
- 本次实际运行（本地时间）：开始 `2026-12-17 15:46:56`，结束 `2026-12-17 16:09:53`，总耗时 `1376.37s`（约 `22.9 min`）；`summary.status = ok`；命令见 `summary.command`。稳定性等待实际 `32.07s`（`stability_confirmed=True`）。
- 完整命令/退出码/stdout/stderr 见 `logs/{size}-{backend}-{build|query}.log`；原始 worker JSON 见 `raw/`。

### 5.2 产物

| 文件 | 内容 | 大小 |
| --- | --- | --- |
| `summary.json` | 总摘要：环境、配置、构建/查询/质量/对比/失败 | 0.18 MiB |
| `environment.json` | 环境快照（OS/CPU/RAM/SQLite/包版本等） | 0.00 MiB |
| `quality-metrics.json` | 9 个真实质量 arm 的 Recall/MRR/nDCG、延迟、fallback、逐题明细、文件 sha256 | 0.28 MiB |
| `query-plans.json` | 3 个规模 × 4 类 SQL 的实际 EXPLAIN QUERY PLAN | 0.02 MiB |
| `build.jsonl` | 6 个构建 worker 的汇总行 | 0.03 MiB |
| `query.jsonl` | 全部 warmup+measured 查询行（含计数器、target rank） | 0.10 MiB |
| `queries.json` | 各规模查询、目标 chunk、warmup query | 0.01 MiB |
| `raw/` | 18 个 worker 原始 JSON/JSONL（每个 size×backend 的 build/query） | — |
| `logs/` | 12 个 worker stdout/stderr 日志 | — |
| `machine-load-monitor.log` | 10s 采样的空闲内存/CPU/游戏进程 CPU/本任务 Python 进程（共享机器口径） | 0.01 MiB |
| `pre-rerun-fts-bm25-linear.jsonl` | 重跑前 BM25 arm 备份（审计对照，不参与指标） | 2.55 MiB |
| `quality-bm25-rerun.json` | BM25 arm 重跑前后指标/延迟/top-5 一致性/配置对照 | 0.00 MiB |
| `quality-bm25-rerun.log` | BM25 arm 重跑（`evals/run_eval.py`）的 stdout/结果路径 | 0.01 MiB |
| `migration-preservation-recheck.json` | 基准与重跑后 `data/evidence_lab.db` vs 备份的只读复核；`.runtime/week5-v1` 质量库计数 | 0.00 MiB |

- 质量原始输入（只读）：`evals/results/task04/quality/*.jsonl`（9 个，逐文件 sha256/bytes/mtime 见 `quality-metrics.json`）；gate 原始输入（只读）：`evals/results/task04/gate/`（见 §10）；迁移/完整性/回滚原始数据（只读，root 提供）：`evals/results/task05/migration/{verify-live,inventory-live,preservation-check}.json` 与 `.runtime/backups/task04/evidence_lab-20261217T073806Z.db`（见 §11）。
- 测试：`tests/test_task04_benchmark.py` — 2 passed; 2026-12-17 16:11:50 Asia/Shanghai（`pytest tests/test_task04_benchmark.py -q`，exit=0，约 33.6s；`-qq` 仅输出 `.. [100%]`）。测试使用 pytest `tmp_path` 下的 runtime/output，校验 100 chunks 的 summary/raw 形状、legacy/FTS 调用计数、EXPLAIN 派生事实、`persist=False` 无 trace，以及 `data/`、`quality/`、`.runtime/week5-v1` 的树哈希在测试前后不变。

## 6. 真实 dev 质量结果（35 dev 题 / 36 expected evidence / 68 chunks）

### 6.1 总表

| Arm | 路径/排序 | Recall@5 | MRR@5 | nDCG@5 | 平均 / p50 / p95 (ms) | CE fallback |
| --- | --- | --- | --- | --- | --- | --- |
| `legacy-linear` | legacy 全扫描 + linear | 31/36 (0.8611) | 0.6403 | 0.6122 | 48.1 / 48.8 / 57.3 | 0/35 |
| `fts-linear-coverage` | FTS5 coverage + linear（默认） | 31/36 (0.8611) | 0.6403 | 0.6122 | 50.8 / 50.3 / 63.1 | 0/35 |
| `fts-bm25-linear` | FTS5 纯 BM25 + linear | 24/36 (0.6667) | 0.5868 | 0.5454 | 142.4 / 121.8 / 256.6 | 0/35 |
| `legacy-vector-only` | legacy 仅向量（关闭词法） | 15/36 (0.4167) | 0.3646 | 0.3465 | 36.8 / 34.1 / 47.0 | 0/35 |
| `fts-vector-only` | FTS 路径仅向量（关闭词法） | 15/36 (0.4167) | 0.3646 | 0.3465 | 36.2 / 36.3 / 40.6 | 0/35 |
| `legacy-hybrid-merge` | legacy merge-only（无重排） | 25/36 (0.6944) | 0.6194 | 0.5845 | 55.8 / 54.7 / 66.7 | 0/35 |
| `fts-hybrid-merge` | FTS merge-only（无重排） | 25/36 (0.6944) | 0.6194 | 0.5845 | 66.1 / 54.1 / 164.6 | 0/35 |
| `legacy-ce` | legacy + cross-encoder | 30/36 (0.8333) | 0.8333 | 0.7185 | 5337.5 / 5374.2 / 5965.0 | 0/35 |
| `fts-ce` | FTS5 coverage + cross-encoder | 30/36 (0.8333) | 0.8333 | 0.7185 | 5376.4 / 5395.1 / 6047.0 | 0/35 |

> 延迟为 `result.latency_ms`（`evaluation_mode=retrieval`；含真实 embedding 模型 CPU 推理 + Chroma + 词法/重排 + 上下文选择；不含回答 LLM）。**时间窗口**：除 `fts-bm25-linear` 外的 8 个 arm 原始文件生成于 15:17–15:28（后台游戏 15:33:33 启动前）；`fts-bm25-linear` 因补齐配置于 16:15 重跑（游戏运行中、CPU 高负载，task06 loadtest 刚于 16:14:54 结束），其延迟均值 142.4ms 不可与其它 arm 的 36–66ms（或 CE 的 5.3s）直接比较；IR 指标与 top-5 列表与重跑前完全一致（§6.5、`quality-bm25-rerun.json`）。每次 arm 仅运行 1 遍；延迟绝对值只作同窗口相对参考。CE 两 arm 的 `effective_rerank_mode=cross_encoder` 均为 35/35、`scorer.loaded=true` 35/35、`fallback_total=0`。
>
> **快照说明**：`evals/results/task04/benchmark/summary.json` 内嵌的 `quality` 字段是 15:47（BM25 重跑前）的快照；本表与 `quality-metrics.json` 为 16:15 重跑后的当前值（IR 指标不变；仅 BM25 的 config 与延迟更新）。

### 6.2 默认 FTS coverage：质量保持（对照 legacy linear）

- 指标完全一致：Recall@5 `31/36`、MRR `0.640278`、nDCG `0.612180`；`dRecall=+0.0000`、`dMRR=+0.0000`、`dNDCG=+0.0000`；`lost=[]`、`gained=[]`。
- 24/35 题 top-5 chunk ID 列表完全相同；其余 11 题排序/候选有差异，但 36 条 expected evidence 的覆盖数逐题相同（无任何一题下降）。这支持"coverage 重排在 FTS shortlist 上复现 legacy 词法排序效果"的结论，但注意两者并非逐 chunk 等价。
- 平均延迟 `48.14ms` → `50.78ms`（`+2.64ms`，`+5.5%`）；p50 `48.83` → `50.33ms`，p95 `57.29` → `63.13ms`。68-chunk 下全扫描极便宜，FTS 的固定开销（FTS MATCH + 200 shortlist 回填 + coverage 重算 + 映射计数）略大于节省；这**不**与 1k+ 合成结果矛盾（见 §7.4）。

### 6.3 纯 BM25 的失败（`fts_ranking_mode=bm25`）

- 纯 BM25 仅 `24/36`（`0.6667`），MRR `0.586806`、nDCG `0.545447`；相对 legacy linear：`dRecall=-0.1944`、`dMRR=-0.0535`、`dNDCG=-0.0667`；丢失 5 题、无新增题；top-5 列表仅 4/35 相同。
- 逐题差异：

| 题号 | 查询 | legacy linear 覆盖 | 纯 BM25 覆盖 | legacy 首个相关 rank | BM25 首个相关 rank |
| --- | --- | --- | --- | --- | --- |
| E27 | 为什么模型返回的字符范围不能直接成为引用，应用如何处理它？ | 2/2 | 0/2 | 5 | — |
| E30 | 有证据问题和冲突问题在评分时的通过条件分别是什么？ | 2/2 | 0/2 | 4 | — |
| E31 | 文档互相冲突时，产品政策和评测规则分别要求什么？ | 2/2 | 1/2 | 1 | 1 |
| E35 | 调整检索权重之前，运行手册要求先执行什么？ | 1/1 | 0/1 | 2 | — |
| E37 | 本地请求默认超时是多少，健康检查入口是什么？ | 1/2 | 0/2 | 2 | — |

- 典型例子（top-5 的 `source lex=` 为 `candidate_hits[*].metadata.lexical_score`）：
  - **E27**（"模型返回的字符范围不能直接成为引用…"）：legacy top-5：operations-runbook.md lex=0.285；product-requirements.md lex=0.285；architecture.md lex=0.285；operations-runbook.md lex=0.285；retrieval-design.md lex=0.285。纯 BM25 top-5：operations-runbook.md lex=1.127；retrieval-design.md lex=0.000；README.md lex=8.720；product-requirements.md lex=1.238；architecture.md lex=0.000。期望的 `docs/retrieval-design.md > Claim mapping` 片段在 legacy 排第 5，但在纯 BM25 中被挤出前 5；README 片段 BM25 原始分 8.72 却排第 3（且 `lexical_score` 远大于 coverage 的 [0,1] 区间）。
  - **E30**（"有证据问题和冲突问题在评分时的通过条件…"）：legacy top-5：product-requirements.md lex=0.240；evaluation-guide.md lex=0.192；architecture.md lex=0.192；evaluation-guide.md lex=0.192；retrieval-design.md lex=0.000。纯 BM25 top-5：product-requirements.md lex=2.977；evaluation-guide.md lex=1.742；retrieval-design.md lex=0.000；README.md lex=4.686；architecture.md lex=2.181。期望的两条 `evaluation-guide.md > Scoring rules`（同一 heading 的两条 expected evidence）legacy 覆盖 2/2、BM25 0/2；legacy 的 rank 4 正是 Scoring rules 片段，BM25 前 5 中没有任何 Scoring rules 片段，反而 README 片段 BM25=4.69 进入前 5。
  - **E37**（"本地请求默认超时是多少，健康检查入口是什么？"）：legacy top-5：README.md lex=0.153；operations-runbook.md lex=0.573；architecture.md lex=0.358；evaluation-guide.md lex=0.000；architecture.md lex=0.000。纯 BM25 top-5：README.md lex=12.459；architecture.md lex=0.000；evaluation-guide.md lex=0.000；evaluation-guide.md lex=0.000；README.md lex=7.869。README 片段 BM25=12.46 排名第 1；期望的 `operations-runbook.md` 片段从 legacy rank 2 跌出前 5。
- 原因分析：① FTS5 BM25 使用长度归一化与词频/逆文档频率，短 README/产品文档片段、稀有 n-gram（如"CJK 2/3-gram"组合）会得到很高的原始分（本例 3–12 量级），长且多术语覆盖的技术片段被压低；② `fts_ranking_mode=bm25` 直接用 BM25 顺序截断到 `candidate_pool_size=20`，coverage 高但 BM25 排名 >20 的目标没有机会进入合并/重排；③ 进入 linear 重排后，BM25 原始分经 min-max 归一化，单个高分离群值压缩其余词法分，使分数落入 [0,1] 的 vector 项相对权重上升，进一步放大排序偏移。这些失效模式是纯 BM25 在"中文 n-gram + 混合中英文 + 短文档"语料上的典型表现，而非实现错误。
- 结论：`fts_ranking_mode=coverage` 作为默认值是必要的；BM25 短名单负责"召回候选"，coverage 负责"与既有质量口径对齐"。若要进一步省成本，可研究更小的 shortlist 或代价更低的覆盖近似，但本任务未做该扫描（见 §13）。

### 6.4 merge-only、vector-only 与 cross-encoder

- **vector-only**：`legacy-vector-only` 与 `fts-vector-only` 均 `15/36`（MRR `0.3646`、nDCG `0.3465`），相对 legacy linear 丢 11 题（E03/E08/E13/E16/E21/E23/E27/E30/E31/E33/E37）；词法召回是质量主贡献。
- **hybrid merge-only（`rerank_mode=none`）**：两端均 `25/36`（MRR `0.6194`、nDCG `0.5845`），丢 E08/E27/E30/E37；线性重排再补回 6 条证据。
- **cross-encoder（CE）**：两端均 `30/36`、MRR `0.833333`、nDCG `0.718503`；相对 legacy linear：`dRecall=-0.0278`（E12/E13 各 2→1，E28 0→1）、`dMRR=+0.1931`、`dNDCG=+0.1063`。CE 排序更靠前（MRR/nDCG 明显提升），但 Recall 略降 1 条证据。
- `legacy-ce` 与 `fts-ce` 的 top-5 chunk 列表 **35/35 完全一致**，指标与 fallback（0）均相同；平均延迟 `5337.54ms` vs `5376.44ms`（p95 `5965.02` vs `6046.99ms`）——小语料下 FTS 的固定开销在 5s 级 CE 延迟面前可忽略。CE 在 CPU 上约 5.3s/query，比 linear 高两个数量级；本任务**未**测回答 LLM 的 token/cost，也未做成本-质量权衡结论（质量仅 retrieval-only）。
- fallback：9 个 arm 的 `fallback_total` 均为 **0**；CE arm 中 `rerank.fallback=false`、`effective_rerank_mode=cross_encoder`（35/35）、`scorer.loaded=true`（35/35）。因此本次数据**没有**覆盖 CE 失败回退到 linear 的质量路径，只能确认回退配置为 `rerank_fallback=linear`；需要专门注入失败场景验证（未测项）。

### 6.5 质量延迟的可解释性与注意事项

- 68-chunk 语料 + 真实 embedding 模型时，legacy 全扫描成本很小（68 行），FTS 的 `fts_search`、200 shortlist 回填、coverage 重算和 `count_active_chunks` 固定开销约 2–3ms；FTS coverage 平均延迟 +2.64ms 符合预期。
- `fts-hybrid-merge` p95 `164.6ms`（max `178.1ms`）明显高于 legacy merge-only 的 `66.7ms`（max `73.4ms`），而中位数 54.1ms 与 legacy 54.7ms 接近；`legacy-vector-only` 也有 max `121.0ms`。这些是单遍、非独占、小样本下的尾部噪声/后台干扰，不能据此得出"FTS 尾延迟更差"的结论；尾延迟需在独占环境重复测量（未测）。
- **纯 BM25 分析臂的配置补齐（重跑）**：最早生成的 `fts-bm25-linear.jsonl` 缺少 `fts_ranking_mode`/`fts_shortlist_size` 字段（`experiment_name=task04-quality-fts-linear`）。按 root 指令，在 task06 负载矩阵结束后**单独重跑**该 arm（命令见 §5.1：`--retrieval-index-mode fts --fts-ranking-mode bm25 --experiment-name task04-quality-fts-bm25-linear`，其余 flags 与其它质量臂一致：`--split dev --retrieval-only --context-k 5 --candidate-pool-size 20 --repeat-index 0 --rerank-mode linear`）。重跑后 `experiment_config` 已记录 `retrieval_index_mode=fts`、`fts_ranking_mode=bm25`、`fts_shortlist_size=200`、`experiment_name=task04-quality-fts-bm25-linear`；重跑前后 **IR 指标与 top-5 chunk 列表逐题一致**：24/36、MRR `0.586806`、nDCG `0.545447`；35/35 题的 top-5 chunk 列表哈希相同；`raw_candidates[*].metadata.lexical_score` 最大值同为 19.5098（BM25 原始分）。**延迟不可跨窗口比较**：旧 run 在 15:17（游戏启动前）均值 38.58ms / p50 37.64ms / p95 43.62ms，重跑在 16:15（游戏活跃、CPU 约 96%、task06 loadtest 刚结束）均值 142.39ms / p50 121.85ms / p95 256.56ms；IR 指标不受影响。重跑前旧文件备份为 `evals/results/task04/benchmark/pre-rerun-fts-bm25-linear.jsonl`，对照记录在 `quality-bm25-rerun.json`；其余 8 个 arm 未改动。该 arm 仍作为**失败/分析臂**保留，不作为默认。

## 7. 合成性能结果（1k / 10k / 100k；FakeEmbedder；单机共享窗口）

### 7.1 构建（`index_write` 不含合成语料生成与 store 启动；Chroma 500/批）

| chunks | 后端 | index_write s | SQLite 写入 s | Chroma 写入 s | 映射+FTS s | Chroma 批数 | 峰值工作集 MiB | 校验 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | legacy | 3.52 | 1.26 | 2.19 | 0.00 | 2 | 111.2 | ok |
| 1000 | fts | 3.50 | 1.11 | 2.00 | 0.33 | 2 | 111.2 | ok |
| 10000 | legacy | 24.20 | 2.57 | 21.31 | 0.00 | 20 | 120.4 | ok |
| 10000 | fts | 30.55 | 2.91 | 22.81 | 4.46 | 20 | 143.9 | ok |
| 100000 | legacy | 421.40 | 21.80 | 395.01 | 0.00 | 200 | 163.6 | ok |
| 100000 | fts | 421.67 | 20.34 | 359.17 | 37.92 | 200 | 441.5 | ok |

- Chroma 写入是两端构建的主要成本（10k：legacy 21.31s / FTS 22.81s；100k：legacy 395.01s / FTS 359.17s），两端使用同一批量写入器（500 chunk/批，`ids/embeddings/documents/metadatas` 与 `VectorStore.upsert_chunks` 一致，构建校验抽样回读首/中/末 3 个 chunk，文档/元数据/向量均一致）。
- 映射+FTS 直接计时：1k 0.33s、10k 4.46s、100k 37.92s；对应的 `index_write` 增量分别为 -0.02s（-0.7%）、+6.35s（+26.2%）、+0.27s（+0.1%）。
- **100k 的 `index_write` 几乎持平不能解读为"映射/FTS 免费"**：映射+FTS 直接耗时 37.92s（约为 legacy `index_write` 的 9.0%），但同窗口 Chroma 写入 FTS 比 legacy 少 35.84s（-35.84s，共享机器竞争/波动），几乎完全抵消了映射成本；因此构建增量应看 `mapping_fts_seconds` 与分阶段时间，而不是只看总 `index_write` 差值。10k 的 +6.35s（+26.2%）更接近纯增量（映射 4.46s + SQLite/Chroma 小波动）。
- 1k 时 FTS 构建略快/持平属于噪声（映射 0.33s 被 Chroma/SQLite 波动掩盖）；映射+FTS 绝对成本随 N 增长（0.33s → 4.46s → 37.92s），构建时间主要由 Chroma 写入（10k 约 85%–94%、100k 约 85%–94%）主导。
- 合成语料生成耗时 1k 0.047s、10k 0.358s、100k 3.847s，**不计入**`index_write`；两个后端读取同一份缓存语料文件。
- 口径提醒：生产 ingestion 逐文档调用 `VectorStore.upsert_chunks`；本基准为满足任务 04 的"分批构建"要求并控制 100k 构建时间，使用批量 `collection.upsert`。因此构建时间是**索引写入吞吐**对比，不等于生产导入端到端时间；legacy/FTS 使用同一写入器，差异可归于映射+FTS 阶段（并叠加Chroma 写入的共享机器波动）。

### 7.2 查询（每 size 先 1 次 warmup；`persist=False`；measured 数 1k/10k=10、100k=5）

**7.2a 延迟、吞吐与峰值内存**

| chunks | 后端 | measured n | warmup ms | 平均 ms | p50 ms | p95 ms | QPS | 峰值工作集 MiB | target top-5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | legacy | 10 | 817.4 | 503.44 | 474.66 | 654.73 | 1.9863 | 102.9 | 10/10 |
| 1000 | fts | 10 | 292.2 | 129.64 | 122.40 | 185.40 | 7.7139 | 99.7 | 10/10 |
| 10000 | legacy | 10 | 5611.7 | 6489.02 | 6446.18 | 7740.16 | 0.1541 | 165.0 | 10/10 |
| 10000 | fts | 10 | 784.2 | 395.06 | 392.76 | 446.92 | 2.5313 | 113.6 | 10/10 |
| 100000 | legacy | 5 | 46163.5 | 42833.84 | 42565.01 | 45734.36 | 0.0233 | 729.4 | 5/5 |
| 100000 | fts | 5 | 8554.7 | 2429.13 | 2410.78 | 2522.90 | 0.4117 | 202.0 | 5/5 |

**7.2b 每查询调用计数（measured 合计；用于证明 legacy 全扫描 / FTS 不 list 全量 ID）**

| chunks | 后端 | `list_chunks_with_documents` | `list_chunk_ids` | `fts_search` | 按 ID 批量读取 | `count_active_chunks` | `vector.search` | `vector.count` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | legacy | 20 | 10 | 0 | 0 | 0 | 10 | 20 |
| 1000 | fts | 0 | 0 | 10 | 20 | 10 | 10 | 20 |
| 10000 | legacy | 20 | 10 | 0 | 0 | 0 | 10 | 20 |
| 10000 | fts | 0 | 0 | 10 | 20 | 10 | 10 | 20 |
| 100000 | legacy | 10 | 5 | 0 | 0 | 0 | 5 | 10 |
| 100000 | fts | 0 | 0 | 5 | 10 | 5 | 5 | 10 |

**7.2c legacy vs FTS 对比**

| chunks | legacy p50 ms | FTS p50 ms | p50 加速 | legacy p95 ms | FTS p95 ms | p95 加速 | legacy QPS | FTS QPS | 吞吐比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 474.66 | 122.40 | 3.88× | 654.73 | 185.40 | 3.53× | 1.9863 | 7.7139 | 3.88× |
| 10000 | 6446.18 | 392.76 | 16.41× | 7740.16 | 446.92 | 17.32× | 0.1541 | 2.5313 | 16.43× |
| 100000 | 42565.01 | 2410.78 | 17.66× | 45734.36 | 2522.90 | 18.13× | 0.0233 | 0.4117 | 17.67× |

- **1000**：legacy p50 474.66ms / p95 654.73ms / QPS 1.9863，峰值 102.9 MiB；FTS p50 122.40ms / p95 185.40ms / QPS 7.7139，峰值 99.7 MiB。p50 加速 3.88×，p95 加速 3.53×，吞吐比 3.88×。
- **10000**：legacy p50 6446.18ms / p95 7740.16ms / QPS 0.1541，峰值 165.0 MiB；FTS p50 392.76ms / p95 446.92ms / QPS 2.5313，峰值 113.6 MiB。p50 加速 16.41×，p95 加速 17.32×，吞吐比 16.43×。
- **100000**：legacy p50 42565.01ms / p95 45734.36ms / QPS 0.0233，峰值 729.4 MiB；FTS p50 2410.78ms / p95 2522.90ms / QPS 0.4117，峰值 202.0 MiB。p50 加速 17.66×，p95 加速 18.13×，吞吐比 17.67×。

- **warmup / 冷启动**：100k FTS 的 warmup 为 `8.55s`，而 measured 均值 `2.43s`；legacy 100k warmup `46.16s`、measured 均值 `42.83s`；10k FTS 也是 warmup `784ms` vs measured 均值 `395ms`。首次查询包含 FTS/HNSW/页缓存冷启动，warmup 不计入统计；冷启动场景需单独测量（未测）。
- **调用计数**（measured 合计，见 7.2b）：legacy 每查询 `list_chunks_with_documents` 2 次（`_lexical_candidates` 与 `_build_hits` 各 1 次）且 `list_chunk_ids` 1 次；FTS 两者均为 0，改为每查询 1 次 `fts_search`、1 次 `count_active_chunks`、2 次按 ID 批量读取（shortlist ≤200 行 + 候选 ≤40 行）。
- **target 冒烟**：每个规模/后端的全部 measured 查询都把已知 target chunk 排进 top-5；target rank 对比：1000（10 个查询的 target rank 序列完全一致）；10000（10 个查询的 target rank 序列完全一致）；100000（5 个查询的 target rank 序列完全一致）。这是合成语料的机制校验（唯一 marker token），不是质量指标。
- legacy 的 2 次全表加载与 1 次全量 ID 列表解释了其随规模近似线性（甚至超线性）增长；FTS 的 BM25 查询与 shortlist 上限 200 使词法部分基本与总 chunk 数解耦，随规模增长主要来自 Chroma HNSW 查询与数据库页缓存。
- 3 次 1k/10k/100k 测量与本机后台负载叠加（见 §1.2）；绝对延迟包含干扰，p50/p95 均采用 nearest-rank（n=10 或 5 时 p95 等于最大值，分辨率有限，p50/均值更稳定），未做多次重复与置信区间。

### 7.3 磁盘

**7.3a 绝对值（MiB；checkpoint 后）**

| chunks | 后端 | SQLite MiB | Chroma MiB | 总 MiB | 总 B/chunk | SQLite B/chunk | Chroma B/chunk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | legacy | 0.74 | 3.91 | 4.66 | 4883 | 778 | 4105 |
| 1000 | fts | 2.34 | 3.91 | 6.26 | 6562 | 2458 | 4105 |
| 10000 | legacy | 5.92 | 28.52 | 34.44 | 3611 | 621 | 2991 |
| 10000 | fts | 22.05 | 28.54 | 50.60 | 5305 | 2312 | 2993 |
| 100000 | legacy | 57.82 | 276.29 | 334.12 | 3503 | 606 | 2897 |
| 100000 | fts | 214.19 | 276.29 | 490.48 | 5143 | 2246 | 2897 |

**7.3b FTS 增量（同语料 FTS − legacy）**

| chunks | SQLite 增量 MiB（相对 legacy SQLite） | Chroma 增量 MiB（相对 legacy Chroma） | 总增量 MiB（相对 legacy 总） | 映射+FTS 额外 B/chunk | index_write 增量 s |
| --- | --- | --- | --- | --- | --- |
| 1000 | 1.60 (215.8%) | 0.00 (+0.00%) | 1.60 (34.4%) | 1679 | -0.02 |
| 10000 | 16.13 (272.6%) | 0.02 (+0.08%) | 16.16 (46.9%) | 1692 | +6.35 |
| 100000 | 156.36 (270.4%) | -0.00 (-0.00%) | 156.36 (46.8%) | 1640 | +0.27 |

- 两端运行时的 documents/chunks 与 Chroma 向量完全相同；FTS 多出的 SQLite 空间即 `collection_documents` + `collection_chunks` + FTS5 影子表（`_data/_idx/_content/_docsize/_config`）+ collection 行。SQLite 增量：1k 1.60 MiB、10k 16.13 MiB、100k 156.36 MiB；折算 `1.60–1.65 KiB/chunk`（本合成语料下：1k 1679 B、10k 1692 B、100k 1640 B/chunk）。
- Chroma 目录在两端几乎相同（10k：28.52 vs 28.54 MiB；100k 见 7.3a），说明 FTS 改造没有改变向量存储；总磁盘增幅来自 SQLite 侧。
- Chroma 是总磁盘的大头（10k：legacy 83% / FTS 56%；100k：legacy 83% / FTS 56%）；FTS 的增量在总盘占比上约为 34%（1k）到 47%（10k）、100k 见 7.3b。
- `dbstat` 虚拟表在当前 SQLite 构建中不可用（`no such module: dbstat`），因此映射/FTS 的拆分采用"同语料 legacy vs FTS 的 SQLite 差值"，而非逐表物理页统计；WAL 在测量前执行 `PRAGMA wal_checkpoint(TRUNCATE)`。

### 7.4 综合解读：小语料、构建开销与规模收益

- **小语料（68 chunks，真实质量）**：legacy 全扫描 68 行代价极低（且真实 embedding 推理约 35–40ms 占主导），FTS 的固定开销使平均延迟 +2.6ms；coverage 重排保持了与 legacy 相同的质量。**小语料上不应期待 FTS 延迟收益**。
- **1k 合成**：legacy 每次查询 2×1000 行全表加载 + 1000 个 Chroma ID 列表 + 全量词法打分，p50 已达 ~475ms；FTS p50 ~122ms（3.88×）。此时仍能感到 shortlist 200 + coverage 重排的固定成本，但全扫描成本已超过它。
- **10k 合成**：legacy p50 ~6.45s（2 次全表加载各 ~1.5–1.9s + 词法打分 ~2.8s + 全量 ID 列表），FTS ~393ms（BM25 + 200 shortlist 回填 + 重排）；p50 加速 16.41×，吞吐比 16.43×；峰值内存 legacy 165.0 MiB vs FTS 113.6 MiB。
- **100k 合成**：100k 时 legacy p50 42565.01ms、FTS 2410.78ms（17.66×），QPS 0.0233 vs 0.4117（17.67×）；legacy 查询峰值 729.4 MiB、FTS 202.0 MiB。legacy 的全表加载/全量 ID 列表/全量词法打分随 N 增长；FTS 的 BM25 + 固定 200 shortlist 基本与 N 解耦，仅 Chroma 查询、BM25 索引页缓存与按 ID 回填随规模缓变。磁盘上 FTS 多出约 1.60–1.65 KiB/chunk 的 SQLite 空间，Chroma 不变；总盘增幅见 7.3b。
- **构建开销**：映射+FTS 的绝对成本随 N 增长（1k 0.33s → 10k 4.46s → 100k 37.92s，约占 legacy `index_write` 的 9.4% / 18.4% / 9.0%）；相对 `index_write` 的增量在 10k 为 +26.2%，100k 表面仅 +0.1% 是因为同窗口 Chroma 写入波动（-35.84s）抵消了映射成本（见 7.1 与 §9）；**判断映射/FTS 构建代价应看 `mapping_fts_seconds`，不能只看 `index_write` 差值**。若未来把 Chroma 写入改为批量/异步或减少文档存储，FTS 的相对构建占比会上升，需要结合写入吞吐与磁盘预算权衡。
- **为什么 100k 查询数用 5 个**：任务要求 measured ≥5 且查询互不相同；legacy 100k 每查询是完整双扫描 + 全量 Chroma ID 列表（约几十秒），10 个 measured 会把单次 benchmark 拉长到不可接受且更易受后台干扰。1k/10k 用 10 个，100k 用 5 个，并保留 1 次 warmup；p50/QPS 仍可比较，p95 在 n=5 时退化为 max（见 §4、§13）。

## 8. 查询计划（EXPLAIN QUERY PLAN 原文）

在构建后的 runtime DB 上实际执行（`query-plans.json`；示例查询为各规模第一个查询，BM25 shortlist 200；批量回填取 20 个活跃 chunk ID）。3 个规模的计划原文**逐行一致**（`all_same_plans=True`）；下表为 `100000` 的原文，1000/10000 的原文同样保存在 `query-plans.json`：

| chunks | 语句 | 实际计划（原文） |
| --- | --- | --- |
| 100000 | FTS `MATCH`（BM25，top 200） | `SCAN chunks_fts_7e69661fbb03f7aa VIRTUAL TABLE INDEX 0:M3`<br>`USE TEMP B-TREE FOR ORDER BY` |
| 100000 | 按 ID 批量回填候选（20 个 ID） | `SEARCH cc USING INDEX idx_collection_chunks_active (collection=? AND is_active=?)`<br>`SEARCH c USING INDEX sqlite_autoindex_chunks_1 (chunk_id=?)`<br>`SEARCH d USING INDEX sqlite_autoindex_documents_1 (document_id=?)` |
| 100000 | legacy 全表扫描（对照） | `SCAN c USING INDEX sqlite_autoindex_chunks_2`<br>`SEARCH d USING INDEX sqlite_autoindex_documents_1 (document_id=?)`<br>`USE TEMP B-TREE FOR ORDER BY` |
| 100000 | `count_active_chunks` | `SEARCH collection_chunks USING COVERING INDEX idx_collection_chunks_active (collection=? AND is_active=?)` |

- 派生事实（3 个规模一致：`True`）：`fts_match_uses_virtual_table_index=True`、`fts_match_scans_chunks_table=False`；`batch_fetch_uses_index_search=True`、`batch_fetch_scans_chunks_table=False`；`legacy_full_scan_scans_chunks_table=True`、`legacy_full_scan_uses_temp_btree=True`。
- 解读：
  - **FTS MATCH**：`SCAN chunks_fts_7e69661fbb03f7aa VIRTUAL TABLE INDEX 0:M3` 是 FTS5 倒排索引访问（M3 为 BM25 排序模式），不触碰 `chunks` 表；随后的 `USE TEMP B-TREE FOR ORDER BY` 仅对命中的候选做 top-200 排序，成本受倒排命中集限制（本例查询共享中文词导致命中较多，仍是 FTS 内部结果集，不是全表扫描）。
  - **按 ID 批量回填**：`SEARCH cc USING INDEX idx_collection_chunks_active (collection=? AND is_active=?)` 先按集合+活跃过滤，再 `SEARCH c USING INDEX sqlite_autoindex_chunks_1 (chunk_id=?)` 主键查 chunk、`SEARCH d USING INDEX sqlite_autoindex_documents_1 (document_id=?)` 主键查文档；无 `SCAN`。这替代了 legacy 的全表 join。
  - **legacy 对照**：`SCAN c USING INDEX sqlite_autoindex_chunks_2` 是按 `(document_id, ordinal)` 索引的**全索引扫描**（无 WHERE，读取全部行），随后按 `document_id` 查文档并 `USE TEMP B-TREE FOR ORDER BY d.source, c.ordinal, c.chunk_id`；这正是每次查询的 2 次全表加载的来源。
  - **`count_active_chunks`**：`SEARCH collection_chunks USING COVERING INDEX idx_collection_chunks_active (collection=? AND is_active=?)`，覆盖索引计数，不读表体。
- 计划与 SQLite 3.45.1 的查询优化器选择一致；`ANALYZE` 未运行（新库无统计信息），但所有计划均符合预期索引路径。计划原文亦保存在 `query-plans.json`。

## 9. 失败案例与原因分析

### 9.1 真实质量

- **纯 BM25**：见 §6.3；5 题丢证据（E27/E30/E31/E35/E37），无新增；根因是 BM25 长度归一化/稀有 n-gram 分数与"top-20 截断 + linear min-max 归一化"的叠加。coverage 二阶段把 Recall 从 24/36 拉回 31/36，MRR/nDCG 也完全恢复。
- **merge-only（无重排）**：丢 E08/E27/E30/E37（25/36）；说明仅靠 RRF/merge 排序不足以替代线性重排的归一化融合。
- **vector-only**：丢 11 题（15/36）；词法召回缺失是主因。
- **CE**：E12/E13 各丢 1 条证据，E28 新增 1 条；MRR/nDCG 大幅提升；属于"召回略降、排序显著变好"的取舍，非实现错误。CE fallback 0，未触发回退路径。
- **延迟噪声**：`fts-hybrid-merge` p95 164.6ms / `legacy-vector-only` max 121.0ms 为单遍小样本+后台负载下的尾部，不代表稳定差异；不据此下结论。
- **BM25 分析臂配置补齐**：`fts-bm25-linear` 此前缺 FTS 配置字段，已按 §5.1 命令单独重跑补齐（`fts_ranking_mode=bm25`、`fts_shortlist_size=200`、`experiment_name=task04-quality-fts-bm25-linear`）；重跑前后 IR 指标与 top-5 chunk 列表逐题一致（24/36、MRR 0.586806、nDCG 0.545447；35/35 相同）；其延迟在 16:15 共享负载窗口测得（均值 142.4ms），不与其它 arm 的 15:17–15:28 窗口延迟直接比较，详见 §6.5；该 arm 仍作为失败/分析臂保留。

### 9.2 基准运行失败/异常

基准运行本身没有失败；以下为质量与机制层面的失败案例。

- 本次 1k/10k/100k × legacy/fts 的 6 个 build worker 与 6 个 query worker **全部成功**（`summary.status = ok`），无超时、无 OOM、无重试；每个 worker 的退出码、命令、stdout/stderr 在 `logs/` 与 `summary.json` 中可查。

### 9.3 机制层面的观察（非 bug；未修改 app）

- **legacy 双全表扫描**：`RetrievalService.retrieve` 的 legacy 分支在 `_lexical_candidates` 调用 `list_chunks_with_documents()`，随后 `_build_hits(..., records=None)` 再次调用同一方法；FTS 分支通过 `records` 只加载候选。这解释了 legacy 每查询 2 次 `list_chunks_with_documents`（7.2b）。这是任务 04 要解决的核心成本，不是功能缺陷；如果未来保留 legacy 路径，可以只做一次全表加载或复用 records（本任务不改 app）。
- **FTS coverage 两次批量回填**：shortlist 覆盖重排时一次（≤200 行），合并后候选回填再一次（≤40 行）；后者与前者有重叠。当前实现正确且成本低（10k 每次批量读 ~0.02–0.14s），但仍有合并/缓存优化空间；本任务未改 app。
- **legacy `list_chunk_ids`**：`VectorStore.list_chunk_ids()` 通过 `collection.get(include=[])` 拉全量 ID；FTS 路径完全不调用它（计数为 0），由 SQLite 映射作为候选权威。
- **FTS 表名固定哈希**：`chunks_fts_<sha256(collection)[:16]>` 在不同 runtime 中同名（同一 collection），不会互相影响（每个 runtime 独立 SQLite/Chroma）；跨集合隔离由表名边界保证。
- **合成目标命中**：1k/10k/100k 的所有 measured 查询 target 都在 top-5；legacy 与 FTS 的 target rank 序列一致（1000（10 个查询的 target rank 序列完全一致）；10000（10 个查询的 target rank 序列完全一致）；100000（5 个查询的 target rank 序列完全一致）），说明两条路径在本合成语料上都能召回已知目标；但这不是质量结论。

## 10. 拒答阈值重校准/兼容性（root 提供；task04 未修改 gate 代码/阈值）

> 以下事实与路径由 root 在 gate 重校准完成后提供；本任务未修改 `app/evidence_gate.py`、`evals/gate_calibration.py` 或 gate 阈值配置，也未写入 `evals/results/task04/gate/`。本节取代早先的占位说明。

- **输入与口径**：新 FTS 后端的 score-only 扫描使用 `fts-linear-coverage.jsonl`（vector 分源）与 `fts-ce.jsonl`（CE 分源），并在已迁移的 `.runtime/week5-v1` 上用 FTS 做 OOD probe 检索；**无 LLM 调用**。产物：`evals/results/task04/gate/gate-scan-summary.json`、`gate-scan.md`、`gate-scan-cross_encoder.json`、`gate-scan-vector.json`、`gate-records-cross_encoder.jsonl`、`gate-records-vector.jsonl`、`gate-probes-cross_encoder.jsonl`、`gate-probes-vector.jsonl`、`test-vector.jsonl`、`test-ce.jsonl`。
- **重新评估，非盲复用**：auto cutpoints 与旧扫描**完全相同**——CE `0.0762175098`、vector `0.4948272407`；冻结零误杀点保持 CE `0.08/0.50`（OOD 8/8、topic 5/7、dev false 0/24、calls 30/43）与 vector `0.50/0.55`（OOD 7/8、topic 3/7、dev false 0/24、calls 33/43）。
- **旧 legacy 扫描 vs 新 FTS 扫描**：每个来源 43/43 组分数，`max_abs_diff = 0.0`（dev + OOD）。即阈值虽经重新评估，结果不变，因为 FTS coverage 路径保持了所选 hits 与 raw scores；这不是"直接沿用旧阈值"。
- **冻结 test 的 score-only 验证**（无 LLM，使用 `test-vector.jsonl`/`test-ce.jsonl`）：CE gate 仅拒答 E19（score `0.002554`，unanswerable），false 0/9；vector gate 拒答 0 题，false 0/9。与 task02 全量运行决策一致（旧全量：CE test 15 次调用→14 次；vector 15→15）。
- **未重跑项**：任务 04 **没有**重跑完整 LLM gate 臂；因此本报告**不声称**新后端下 token/成本/调用次数有实测变化（相关数字仅可参考 task02 全量运行，或标注为"未重跑/估计"）；冻结 test 的 score-only 验证不等价于完整 LLM 回答链路的端到端复验。若需要，应在 root 的统一 gate 兼容性章节补跑并记录。
- **结论**：FTS 后端与现有 gate 阈值/决策兼容；无阈值重校准或 gate 行为变更；拒答阈值仍为冻结配置，默认 `evidence_gate_enabled=false`。

## 11. 迁移、完整性与回滚（root 提供；task04 基准未执行迁移）

> 本节事实由 root 在任务 05 的迁移/完整性验证中提供；原始证据位于 `evals/results/task05/migration/` 与 `.runtime/backups/task04/`。task04 基准只读使用迁移后的 `data/evidence_lab.db`/`data/chroma` 与 `.runtime/week5-v1`，**未**执行迁移/回滚，也未修改 live 数据；本基准的合成 runtime 在独立 `.runtime/task04-bench/`。

### 11.1 工具、命令与测试

- 实现：`app/migration.py`；CLI：`scripts/migrate_collections.py --inventory | --apply [--backup-dir] | --verify | --rollback`。
- 测试：`tests/test_collection_index.py::test_migration_plan_apply_verify_rollback_and_idempotence`、`tests/test_collection_index.py::test_read_only_inventory_does_not_create_mapping_tables`。
- 临时副本验证：在 `.runtime/migration-test` 上依次执行 apply → verify → rollback → 再次 apply/幂等，全部通过（由上述测试覆盖；另有早前手工运行记录）。
- `--inventory` 为只读，不创建 mapping/FTS 表（由 `test_read_only_inventory_does_not_create_mapping_tables` 验证）。

### 11.2 Live apply 与完整性验证

- 执行前将 SQLite 备份到 `.runtime/backups/task04/evidence_lab-20261217T073806Z.db`；对 `data/evidence_lab.db` + `data/chroma` 执行 apply。**注意：Chroma 目录未整体备份**（见 §11.3）。
- `--verify` 快照：`evals/results/task05/migration/verify-live.json`、`inventory-live.json`。
- 验证结果：

| collection | chroma_chunks | mapped_documents | mapped_chunks | active_chunks | fts_rows | consistent |
| --- | --- | --- | --- | --- | --- | --- |
| `default` | 18 | 3 | 18 | 17 | 17 | true |
| `distributed-systems` | 85 | 10 | 85 | 85 | 85 | true |

- `default` 的 `chroma_chunks=18`、`mapped_chunks=18` 而 `active_chunks=17`（`verify-live.json` 中 `inactive_chunks=1`）：存在 1 个非活跃/历史成员，映射与 FTS 只统计活跃 chunk，故 `active_chunks=fts_rows=17`、`consistent=true`。
- 完整性检查：`missing_in_mapping`、`extra_in_mapping`、`duplicate_active_paths`、`content_missing` 全部为 `[]`（0 项）。
- FTS 表名：`default` → `chunks_fts_37a8eec1ce19687d`；`distributed-systems` → `chunks_fts_79dc68e50b09f1c5`。本基准的合成 collection `task04-bench` 使用另一表名 `chunks_fts_7e69661fbb03f7aa`——每集合独立表名即隔离边界（§3.1、§8）。
- 保护性校验：备份 DB 与 live `data/evidence_lab.db` 计数一致——`retrieval_traces=93`、`documents=13`、`chunks=103`、`experiment_runs=0`（`evals/results/task05/migration/preservation-check.json`）；迁移未丢失全局文档/chunk/trace。该检查是**迁移后快照**（`preservation-check.json` 生成于 15:51）。本次 task04 基准与 BM25 重跑结束后已做只读复核（`migration-preservation-recheck.json`）：`data/evidence_lab.db` 仍为 93/13/103/0（与备份一致），集合 `default`/`distributed-systems` 与两张 FTS 表仍在；task04 基准只写 `.runtime/task04-bench/`。`.runtime/week5-v1` 是**独立的质量运行库**（6 docs / 68 chunks；截至 16:17 只读复核 traces=381、experiment_runs=12，随质量/评测运行正常增长），不属于该保护性校验对象；本次 BM25 重跑向它追加 35 条 trace 与 1 次 experiment_run，属于预期行为（复核时间与计数见 `migration-preservation-recheck.json` 的 `generated_at_utc`）。

### 11.3 回滚语义与边界（诚实说明）

- `--rollback`：把 Chroma 中所有向量重新置为 `active=true`，删除 mapping/FTS 行；**保留**全局 `documents`/`chunks`/`document_contents`/`retrieval_traces`。回滚后 `retrieval_index_mode=auto` 会因集合未迁移而回退 legacy（`backend_fallback_reason=collection_not_migrated`）；显式 `fts` 在重新迁移前会报错（不静默回退）。
- **Chroma 未整体备份**：apply 对 Chroma 的改动仅为 `active` 元数据（供 `_vector_search_scoped` 快路径过滤），rollback 是它的逆操作（重置 active 并清空 mapping/FTS）；SQLite 备份是 apply 前的数据库。若 Chroma 发生非 `active` 元数据类损坏（文档/向量数据损坏），该 SQLite 备份**不能**恢复 Chroma，需要重建/重新导入；本任务未做 Chroma 目录级备份/恢复演练。
- 回滚/重新迁移的幂等性由临时副本测试覆盖；live 数据的回滚未在本次 task04 基准中执行（live 处于已迁移、已验证状态，供质量/性能运行只读使用）。
- 迁移/回滚不改变 `data/chroma` 之外的历史结果；未清理 `evals/results` 历史。

## 12. 结论

1. **默认 FTS coverage 路径在真实 dev 上质量等价于 legacy**（31/36、MRR 0.640278、nDCG 0.612180；无逐题覆盖下降；24/35 top-5 完全相同），且纯 BM25 明显更差（24/36），说明"BM25 召回 + coverage 重排"的两阶段设计是必要的。
2. **性能收益随规模放大**：小语料（68 chunks）FTS 有约 2.6ms 固定开销；1k 起反超（p50 3.88×），10k 达 16.41×，100k 达 17.66×（QPS 17.67×；峰值内存 legacy 729.4 MiB vs FTS 202.0 MiB）；legacy 的 2 次全表扫描 + 全量 Chroma ID 列表是根因。FTS 查询只做 BM25 MATCH + 有界 ID 批量读取，调用计数与 EXPLAIN 均证实不加载全量 chunks / 不 list 全量 Chroma ID。
3. **代价可量化**：映射+FTS 增加构建时间（10k +6.35s / +26.2%；100k 映射+FTS 直接 37.92s，但被 Chroma 写入波动抵消，`index_write` 表面 +0.27s，需分阶段解读）与 SQLite 磁盘（10k 5.92→22.05 MiB、+16.13 MiB；100k 57.82→214.19 MiB、+156.37 MiB；约 `1.60–1.65 KiB/chunk`；总盘 10k +46.9%、100k +46.8%）；Chroma 不变。100k 下构建成本主要仍由 Chroma 写入主导（约 85%–94%），FTS 增量在总构建中占比有限但绝对时间不可忽略。
4. **兼容性**：gate 阈值在 dev+OOD 上重评估后不变，legacy/FTS 分数 0.0 差异；冻结 test score-only 决策与 task02 一致；完整 LLM gate 臂未重跑，不作成本声明。
5. **迁移/完整性/回滚**：临时副本与 live 数据均通过 apply→verify；两集合 `consistent=true`，缺失/多余/重复/内容不一致均为 0；备份与 live 的 traces=93/docs=13/chunks=103 一致；rollback 为 active 元数据 + mapping/FTS 的逆操作，且 **Chroma 未整体备份**（数据级损坏需重建/重导）。live 回滚与完整 LLM gate 臂未在 task04 重跑。
6. **建议**：生产默认 `fts_ranking_mode=coverage`；若未来磁盘/构建紧张，可评估 FTS 短名单大小与 CJK n-gram 的存储优化（未在本任务测试）；legacy 保留为回退/对照，但应避免在 `auto` 之外使用。

## 13. 局限与未测项

- **合成语料/FakeEmbedder**：向量为 hash 随机向量、无语义；只验证索引/查询机制、调用模式与资源开销，**不**代表真实语义召回；合成 target 命中≠质量。
- **共享机器与统计**：单机、非独占、后台游戏/浏览器/其他测试负载（§1.2）；未绑核/未隔离；绝对时间包含干扰、100k 可能换页；每配置仅 1 次运行、未做重复/置信区间；100k 的 5 个 measured 查询、p95 退化为 max，统计分辨率有限。**Chroma/HNSW 默认参数未调优**（未做 ANN recall/ef 扫描）；100k 未做生产级调优；未测更新/删除/reindex 的写入放大；构建由基准的批量 writer（500/批）完成，与生产逐文档 `upsert_chunks` 不同，构建时间不是生产导入端到端时间。
- **规模与语料**：合成语料仅 1k/10k/100k、文本长度/主题分布固定；未测真实 100k 文档语料（多格式、长文本、真实中文密度、重复/近重复、停用词等）；未测多集合隔离的性能（仅由表结构保证正确性）；未测 cache-cold 与 OS 文件缓存影响（每 worker 1 次 warmup）；未测并发（任务 06）、FTS 写入期间并发读、SQLite WAL/Chroma 锁竞争。
- **shortlist/覆盖**：`fts_shortlist_size` 固定 200（100k 也未扫描其他值，未测 shortlist 变小对质量/延迟的影响）；`fts_ranking_mode=bm25` 仅在小语料质量臂测过（24/36 失败分析），未在 1k/10k/100k 做性能对照；coverage 未做近似/剪枝。
- **内存/磁盘口径**：psapi 为进程生命周期峰值（含导入/启动/warmup），未拆增量；`dbstat` 不可用，映射/FTS 磁盘为同语料差分而非逐表物理页；WAL checkpoint 后测量；Chroma 目录含 HNSW + 元数据/文档；未做页缓存控制，未观测 swap 计数（仅空闲内存快照）。
- **质量评测**：仅 dev 35 题（24 题含期望证据、36 条）；15 道 test 未运行；每 arm 仅 1 遍；CE 在 CPU 上约 5.3s/query（含模型推理），延迟受共享机器影响；仅 retrieval-only，无回答 LLM/token/成本对比；CE fallback=0，未覆盖回退路径；BM25 分析臂已重跑补齐配置（§6.5），其延迟在 16:15 共享负载窗口测得（均值 142.4ms），不与其它 arm 的 15:17–15:28 延迟直接比较；其余 arm 未重跑；未做显著性检验。
- **gate**：完整 LLM gate 臂未重跑；score-only 冻结 test 验证不等于端到端回答链路复验；token/cost 变化未测（见 §10）。
- **迁移/回滚**：live 迁移与回滚由 root 在任务 05 中验证；本任务未重复执行 live 回滚；Chroma 目录未整体备份，SQLite 备份无法恢复 Chroma 数据级损坏；未做 Chroma 目录级备份/恢复演练、未测大集合迁移耗时与并发读下的迁移/回滚（见 §11）。
- **可复现性**：结果依赖 Windows/CPU/Chroma/SQLite 版本与后台负载；`corpus_spec`/`seed` 固定但 Chroma/HNSW 内部行为不保证跨版本一致；`git` worktree 未提交，复现需保留当前工作区状态。

## 附录 A：原始数据与可追溯路径

- 合成基准原始数据：`evals/results/task04/benchmark/`（`summary.json`、`build.jsonl`、`query.jsonl`、`query-plans.json`、`queries.json`、`raw/`、`logs/`、`environment.json`、`machine-load-monitor.log`）。
- 真实质量原始数据（只读）：`evals/results/task04/quality/`（9 个 JSONL）；汇总：`evals/results/task04/benchmark/quality-metrics.json`。
- gate 原始数据（只读，root 提供）：`evals/results/task04/gate/`。
- 迁移/完整性/回滚原始数据（只读，root 提供）：`evals/results/task05/migration/{verify-live.json,inventory-live.json,preservation-check.json}`、`.runtime/backups/task04/evidence_lab-20261217T073806Z.db`；工具 `scripts/migrate_collections.py`、实现 `app/migration.py`、测试 `tests/test_collection_index.py`（见 §11）。
- 本次运行 `summary.json` 的 `command`、`started_at`/`finished_at`、`config`、`comparisons`、`failures` 为数字与口径的最终来源；本报告中的质量指标与 `quality-metrics.json` 逐字段对应，性能指标与 `raw/*.json`/`query.jsonl` 对应。
- 质量文件更新记录：`fts-bm25-linear.jsonl` 于 task06 负载矩阵结束后按 §5.1 命令单独重跑（配置补齐；IR 指标与逐题 top-5 chunk 列表与重跑前一致；延迟窗口不同，见 `quality-bm25-rerun.json`）；重跑前旧文件备份为 `evals/results/task04/benchmark/pre-rerun-fts-bm25-linear.jsonl`；其余 8 个质量 JSONL 未改动；当前逐文件 sha256/bytes/mtime 记录在 `quality-metrics.json` 的 `arms[*]` 中。迁移保护性复核见 `evals/results/task04/benchmark/migration-preservation-recheck.json`（§11.2）。
- 合成查询全量样例与 warmup：`queries.json`（§2.2 摘录 3 条）；合成关键配置：`summary.json` 的 `config`（`fts_ranking_mode=coverage`、`fts_shortlist_size=200`、`rerank_mode=linear`、`candidate_pool_size=20`、`top_k=5`、`context_k=5`、`persist=false`、embedding 维度 16、Chroma 批量 500、`corpus_spec`/`seed` 见 §2.2）；质量配置：`quality-metrics.json` 各 arm 的 `config`。已知未测/未重跑：完整 LLM gate 臂（§10）；CE fallback 路径未触发（§6.4）；100k shortlist 扫描未做（§13）。

---

*报告由 `evals/scripts/task04_benchmark.py` 产出的 `summary.json`/`quality-metrics.json`/`query-plans.json` 与 `evals/results/task04/quality/*.jsonl` 汇总生成；所有数字可回溯到对应原始文件。*
