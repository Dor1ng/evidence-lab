# 任务 06：并发、队列、缓存与流式性能实验报告

> 数据与复现：`evals/scripts/task06_loadtest.py`；原始结果：`evals/results/task06/loadtest/`（`summary.json`、`per_request.jsonl`、`per_request.csv`、`health_probes.jsonl`、`machine_load.json`、`workers/*.json`）。
> 本文所有数字均来自上述原始文件；表格由 `summary.json` 直接汇总，未手工改写数值。

## 0. 结论摘要

- **before/after（同一代码库）**：`inline-cacheoff`（优化前：路由内直接执行同步检索/LLM）在 c=1 就把健康检查 p50 拖到 140.45ms；c=20 健康 p50/p95 为 **646.01/1673.02ms**，QPS 5.88、p50 1712.08ms、p95 3227.21ms。默认 `pool-cacheon`（有界工作线程 + 缓存）c=20 健康 p50/p95 为 **4.10/20.39ms**（p95 降低约 82×），QPS **17.21**（2.93×），p50 **692.75ms**、p95 **1112.19ms**；c=5 QPS 5.97→**18.08**，c=10 5.83→**18.39**。
- **所有 warm/miss/SSE 请求 0 错误**；唯一 429 出现在故意设置的 `pool-queuefull`（4 并发→2×200+2×429，健康 p50/p95 3.56/4.37ms）。SSE 5 条并发流 5/5 成功、每条 26 个事件、sequence 连续、无未校验文本；coalesce 5 并发同查询仅 1 次底层编码（1 owner miss + 1 coalesced + 3 hit）。
- **缓存**：`pool-cacheon` 暖查询实测命中 100%（83 请求 = 1 miss + 82 hit，总命中 98.8%）；`query_embedding` 均值 hit 0.09–0.11ms vs miss 5.47–5.68ms；miss 臂 0% 命中；真实嵌入臂冷 24.81ms、暖 0.12ms、miss c5 54.09ms。5ms 假嵌入下缓存对总延迟影响小，真实嵌入下收益明确。
- **真实 Embedding + 模拟 LLM**：bge-small 单实例加载 13.76s（另一臂 13.15s，`load_count=1`，峰值 ~648.7MB）；c=1 QPS 5.93（p50 168.9ms）、c=5 QPS 15.39（p50 246.8ms/p95 497.6ms）、miss c=5 QPS 13.61（p50 290.0ms），健康 p95 5.79/11.26ms。
- **阶段耗时**：c=20 时 `queue` 均值 422.20ms 已计入服务端 total；`llm_generation` 稳定 ~120.5ms；`query_embedding` 命中 ~0.10ms；`persist` 7–19ms；`client_minus_server` 均值 c=10/20 为 39.09/97.59ms。`request_execution_mode=inline` 下同步工作独占事件循环，client 端残余 1283/1936ms。
- **口径**：模拟 LLM 固定 0.12s、假嵌入 5ms miss；主矩阵非真实 API/模型；真实嵌入臂仍为模拟 LLM；**未做真实 DeepSeek 并发压测**；单机非独占（canonical 窗口后台 msedge 等，CPU 18–35%；更早首轮曾遇 `r5apex_dx12` 高负载，未用于本报告数字）；单进程、无多 worker/长稳/重复置信区间。详见 §3、§5、§6。

## 1. 实验环境与复现

### 1.1 软硬件环境

| 项目 | 值 |
|---|---|
| 采集时间（本地 / UTC） | 2026-12-17T16:19:15.804605+08:00 / 2026-12-17T08:19:15.804605+00:00 |
| 操作系统 | Windows-10-10.0.26300-SP0 |
| CPU | 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz（16 逻辑处理器） |
| 内存 | 总 15.81 GiB；采集时可用 5.53 GiB |
| Python / 解释器 | 3.11.9（E:\LearningForOffer\venv\Scripts\python.exe） |
| SQLite / FTS5 | 3.45.1 / 可用 |
| fastapi / uvicorn / httpx | 0.141.1 / 0.53.0 / 0.28.1 |
| chromadb / pydantic / pydantic-settings | 1.5.9 / 2.13.5 / 2.15.0 |
| sentence-transformers / torch / transformers | 5.7.0 / 2.14.0 / 5.17.0 |
| openai / numpy / pytest | 3.10.0 / 2.4.6 / 9.1.1 |
| git revision（只读） | `07ed1bc77aeda58d8827fbfb321341b0ae7f8884` |
| 运行配置 | workers=4, queue_limit=32, queue_timeout=5.0 s, embedding_max=2, reranker_max=1, llm_max=8, cache_max_entries=256, top_k=5, context_k=3, rerank_mode=linear, evidence_gate=off |
| 模拟边界 | DeepSeek API 调用=0；LLM=simulated fixed-delay CompletionClient / async fake；主矩阵 Embedding=fake hash embedder, 5ms simulated miss delay；真实 Embedding=BAAI/bge-small-zh-v1.5 offline HF cache |

补充说明：

- 所有 worker 均以同一个 venv 解释器启动，工作目录为 `projects/evidence-lab`；`Settings` 以 `_env_file=None` 显式构造，不读取 `.env`，`llm_api_key` 强制为 `None`，`llm_base_url` 指向不可用本地端口，**没有任何真实 DeepSeek 调用**。
- 每个 arm 使用独立的临时数据目录 `.runtime/task06-load/<worker-id>/data`（SQLite、Chroma、语料、导入暂存均在其中），运行结束后清理；不触碰 `data/`、`.runtime/week5-v1` 或任何历史结果。
- 真实 Embedding 臂使用离线缓存：`HF_HOME=E:\LearningForOffer\.cache\huggingface`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`local_files_only=True`；模型为 `BAAI/bge-small-zh-v1.5`。

### 1.2 共享机器背景负载（必读）

运行窗口内的共享机器状态（每臂前后约 1 s 采样；`machine_load.json` 保存了全部 8 个进程及原始 CPU 增量）：

| 本地时间 | 采样点 | 可用内存 GiB | 系统总 CPU% | CPU 增量最大的进程（1 s 窗口） |
|---|---|---|---|---|
| 2026-12-17 16:19:16 | `before_run` | 5.50 | 21 | msedge(pid 18716) 1.17 CPU-s, msedge(pid 16152) 1.12 CPU-s, VeryKuai(pid 22768) 0.31 CPU-s, cloudmusic(pid 35828) 0.27 CPU-s, cloudmusic(pid 42536) 0.17 CPU-s |
| 2026-12-17 16:19:43 | `after_worker:inline-cacheoff` | 5.28 | 35 | msedge(pid 18716) 1.36 CPU-s, dxdiag(pid 32912) 1.00 CPU-s, msedge(pid 16152) 0.45 CPU-s, powershell(pid 17820) 0.16 CPU-s, UPSecurityInput(pid 37496) 0.14 CPU-s |
| 2026-12-17 16:20:03 | `after_worker:pool-cacheoff` | 5.20 | 21 | msedge(pid 18716) 1.28 CPU-s, msedge(pid 16152) 0.98 CPU-s, cloudmusic(pid 42536) 0.27 CPU-s, powershell(pid 35960) 0.16 CPU-s, VeryKuai(pid 22768) 0.16 CPU-s |
| 2026-12-17 16:20:22 | `after_worker:pool-cacheon` | 5.10 | 19 | msedge(pid 16152) 0.95 CPU-s, msedge(pid 18716) 0.94 CPU-s, VeryKuai(pid 22768) 0.38 CPU-s, powershell(pid 13348) 0.12 CPU-s, Weixin(pid 44300) 0.12 CPU-s |
| 2026-12-17 16:20:36 | `after_worker:pool-cacheon-miss` | 5.13 | 28 | powershell(pid 40236) 1.59 CPU-s, msedge(pid 16152) 1.11 CPU-s, msedge(pid 18716) 0.83 CPU-s, VeryKuai(pid 22768) 0.42 CPU-s, oopz(pid 44852) 0.20 CPU-s |
| 2026-12-17 16:20:50 | `after_worker:pool-cacheoff-miss` | 5.18 | 22 | msedge(pid 16152) 1.14 CPU-s, msedge(pid 18716) 1.02 CPU-s, cloudmusic(pid 35828) 0.19 CPU-s, Weixin(pid 44300) 0.17 CPU-s, powershell(pid 25632) 0.12 CPU-s |
| 2026-12-17 16:21:01 | `after_worker:pool-cacheon-coalesce` | 5.16 | 24 | msedge(pid 18716) 1.06 CPU-s, msedge(pid 16152) 1.03 CPU-s, oopz(pid 44852) 0.38 CPU-s, powershell(pid 14780) 0.12 CPU-s, UPSecurityInput(pid 37496) 0.11 CPU-s |
| 2026-12-17 16:21:13 | `after_worker:pool-queuefull` | 5.16 | 30 | msedge(pid 16152) 1.11 CPU-s, msedge(pid 18716) 0.88 CPU-s, powershell(pid 21240) 0.11 CPU-s, UPSecurityInput(pid 37496) 0.09 CPU-s, Weixin(pid 44300) 0.09 CPU-s |
| 2026-12-17 16:21:24 | `after_worker:pool-cacheon-sse` | 5.12 | 18 | msedge(pid 18716) 1.41 CPU-s, node(pid 39464) 0.45 CPU-s, msedge(pid 16152) 0.38 CPU-s, powershell(pid 12764) 0.12 CPU-s, UPSecurityInput(pid 37496) 0.11 CPU-s |
| 2026-12-17 16:21:52 | `after_worker:real-pool-cacheon` | 5.06 | 30 | msedge(pid 18716) 0.94 CPU-s, msedge(pid 16152) 0.88 CPU-s, VeryKuai(pid 22768) 0.27 CPU-s, powershell(pid 44488) 0.12 CPU-s, UPSecurityInput(pid 37496) 0.11 CPU-s |
| 2026-12-17 16:22:18 | `after_worker:real-pool-cacheon-miss` | 5.15 | 21 | msedge(pid 16152) 1.14 CPU-s, msedge(pid 18716) 0.80 CPU-s, VeryKuai(pid 22768) 0.52 CPU-s, powershell(pid 9808) 0.14 CPU-s, UPSecurityInput(pid 37496) 0.12 CPU-s |
| 2026-12-17 16:22:21 | `after_run` | 5.11 | 23 | msedge(pid 18716) 1.69 CPU-s, msedge(pid 16152) 1.11 CPU-s, oopz(pid 44852) 0.38 CPU-s, powershell(pid 46228) 0.14 CPU-s, UPSecurityInput(pid 37496) 0.09 CPU-s |

说明：
- canonical 运行窗口：2026-12-17T08:19:16.065706+00:00 → 2026-12-17T08:22:23.788638+00:00（总墙钟 187.722 s；10 个 arm worker 严格串行，单 worker 用时见 `summary.run.worker_log`）。
- 预检：等待重型 Python 任务 32.00 s（4 次检查）后开始；预检只观察，不干预任何进程。
- canonical 窗口内，用户游戏 `r5apex_dx12` 已退出（不在 CPU 增量 top 列表），背景负载主要是浏览器/聊天/系统进程（msedge 约 0.8–1.7 CPU-s/s 等），系统总 CPU 18–35%、可用内存 5.1–5.5 GiB。作为对比，本任务更早的首轮全量运行曾处于 `r5apex_dx12` 明显占用 CPU、可用内存更低的窗口；该轮 worker 检查同样全部通过，但噪声更大，且一条过严的绝对残差自检阈值触发了告警（见 §5/§6）。因此修正判据后重跑了全量；本报告所有主表数字均来自 canonical 窗口，不复用首轮数字。
- 各 arm 在 16:19:16–16:22:23 的同一连续窗口内串行测量，before/after 可比；`msedge` 等背景进程仍会带来小幅 CPU 抖动，健康检查 p95/max 对瞬时抢核敏感，解读时应结合 `health_probes.jsonl` 与 `machine_load.json`。
- coalesce 臂在 canonical 窗口内出现一次性 I/O/调度尖峰（见 §4.5）；16:25 空闲时单独复跑一次（`evals/results/task06/repeat-coalesce/`）作为稳定性旁证，不替换主表数字。

### 1.3 复现命令

在 `projects/evidence-lab` 下执行：

```powershell
# 查看固定实验矩阵（不运行）
..\..\venv\Scripts\python.exe evals\scripts\task06_loadtest.py --list

# 快速冒烟（2 个极小 arm，输出到 evals/results/task06/smoke/，不会覆盖正式结果）
..\..\venv\Scripts\python.exe evals\scripts\task06_loadtest.py --smoke

# 正式全量：父进程串行拉起 10 个 arm worker；自动等待其它重型 Python 任务结束
..\..\venv\Scripts\python.exe evals\scripts\task06_loadtest.py --run

# 正式全量（实测本报告时使用的确切命令）
E:\LearningForOffer\venv\Scripts\python.exe evals\scripts\task06_loadtest.py --run --heavy-job-timeout-seconds 1800
```

- 全量运行中，父进程在开跑前扫描 `python.exe` 进程：若发现 `task04_benchmark.py`、`evidence_gate_eval.py`、`compare_rerank.py`、`run_eval.py`、`claim_semantic_eval.py`、另一份 `task06_loadtest.py`，或任意其它 Python 进程在 2 s 窗口内消耗 ≥0.35 s CPU，则等待（默认上限 900 s）后再开始；`--ignore-heavy-jobs` 仅用于调试冒烟/子集。
- `--run` 默认输出到 `evals/results/task06/loadtest/`；`--only` 子集默认输出到 `evals/results/task06/subset/`，不会覆盖正式结果；`--smoke` 默认输出到 `evals/results/task06/smoke/`。
- 每个 worker 的精确命令、配置与日志见 `loadtest/commands.txt`、`loadtest/plan.json`、`loadtest/workers/<id>.config.json`、`loadtest/workers/<id>.log`。

## 2. 实现方案（被测对象）

本节描述本次压测实际运行的 task 06 实现（`app/` 源码；压测脚本本身不修改任何 `app/*` 文件）。

### 2.1 有界请求池与队列

- `create_app` 在 lifespan 中创建 `BoundedRequestPool(max_workers=request_worker_threads=4, max_queue=request_queue_limit=32, queue_timeout_seconds=5.0, mode=request_execution_mode)`；容量为 `workers + queue_limit = 36`。
- `pool` 模式（默认）：`run()` 先以 `asyncio.Semaphore(workers + queue_limit)` 做准入；准入后把同步任务提交到 `ThreadPoolExecutor(4)`；`retrieval + LLM + 校验 + 持久化` 的整条同步链路都在工作线程内执行，事件循环只做协程调度与 SSE 推送。
- `inline` 模式（task 06 之前的对照路径）：`run()` 在事件循环上直接调用同步函数，不经过线程池；因此同步检索/LLM 会阻塞事件循环（包括 `/api/v1/health`）。本报告的 `inline-cacheoff` 即同一代码库上的“优化前”对照，不是旧版本 checkout。
- 队列/超时语义（含 task 06 修正）：
  - `queue_timeout_seconds` 只约束**准入槽位**等待：当 `workers + queue_limit` 个槽位全被占用时，新请求在超时后收到 HTTP 429（`QueueFullError`，`detail="request queue is full; try again later"`）；`request_pool.rejected` 计数。
  - 已准入请求进入执行器队列；`queue` 耗时从准入时刻测到**工作线程真正开始执行**（包含执行器积压等待），由 `on_queued` 在 worker 启动前写入；`AnswerService.prepare` 把端到端起点前移 `queue_ms`，因此 `AnswerResponse.latency_ms` 与 `timings_ms.total` 包含真实排队时间；`retrieval.latency_ms` 仍只覆盖检索本身。
  - 因此：短 `queue_timeout` 只在容量被击穿时快速拒绝；已准入但排在执行器里的请求可能等待，这段等待会计入 `timings_ms.queue` 与服务端 `total`，不再藏在 `latency_ms - server_total` 里。
- `request_pool` 的快照（`/api/v1/runtime/metrics`）包含 `submitted/completed/rejected/failed/inflight/queue_ms_total/queue_ms_max/queue_ms_avg` 以及 `workers/queue_limit/capacity/queue_timeout_seconds/mode`。

### 2.2 推理并发限制与查询 Embedding 缓存

- `InferenceLimiter`：独立 `embedding` 信号量（`embedding_max_concurrency=2`）与 `reranker` 信号量（`reranker_max_concurrency=1`）；默认 `rerank_mode=linear`，不经过 reranker 信号量，故 `rerank_wait=0`；只有 `cross_encoder` 模式会持有 reranker 槽位。检索记录 `embedding_wait`、`rerank_wait` 及 limiter 的调用次数/等待统计。
- `CachedEmbedder`/`EmbeddingCache`：
  - 键为 `sha256(json({model_version, preprocess_version, input}))`，`input` 是实际送入模型的**扩展查询**（`expand_query` 之后）；`model_version` 来自底层 Embedder，`preprocess_version` 默认 `query-expansion-v1`。
  - LRU 上限 `embedding_cache_max_entries=256`；命中走内存并计入 `hits`；未命中由单个 owner 计算，同键并发请求等待同一个 `Event`，计入 `coalesced`；失败会记录 `errors` 并唤醒等待者；淘汰计入 `evictions`。
  - `/api/v1/runtime/metrics` 暴露 `embedding_cache`（`enabled/hits/misses/coalesced/evictions/errors/requests/hit_rate/size/max_entries/model_version/preprocess_version`）；trace 的 `config.query_embedding_cache` 记录每次请求的 `cache_hit/cache_key/coalesced/encoded`。
  - 缓存关闭时（`embedding_cache_enabled=False`），`CachedEmbedder` 不建缓存，每次直接调用底层 `embed_query`，快照 `enabled=False`、`hits=0`、`misses=requests`、`hit_rate=0.0`。
- 主矩阵使用 5 ms 的**模拟** Embedding 未命中延迟，只为让 `query_embedding` 阶段的命中/未命中差异在模拟环境中可观测；该 5 ms 不代表真实 bge 模型耗时，真实耗时见 §4.7 的真实 Embedding 臂。

### 2.3 SQLite 并发

- `MetadataStore` 使用 SQLite WAL（`PRAGMA journal_mode = WAL`）、`busy_timeout = 30000 ms`、每次操作独立连接（`_connect()` 后 `closing`），进程内写操作由 `_serialized_write` 的 `Lock` 串行化；FTS5 索引与集合映射随导入/迁移维护。
- 因此工作线程池的并发检索/持久化不会共享一个 SQLite 连接；不同 worker 子进程也各自拥有独立数据库文件，本实验不评估跨进程写竞争。

### 2.4 异步 LLM 客户端、超时/重试与 SSE

- `AsyncDeepSeekClient`：共享 `httpx.AsyncClient` 连接池（`llm_async_max_connections=20`、`llm_async_max_keepalive_connections=10`、请求超时 `request_timeout_seconds=60 s`）；`AsyncOpenAI` 设 `max_retries=0`，由客户端自己执行有界重试循环：`llm_max_retries=2`（最多 3 次尝试）且总预算 `llm_total_deadline_seconds=90 s`；每次尝试 `min(request_timeout, remaining)`；指数退避（0.25/0.5 s，受剩余预算截断）；4xx（429 除外）与认证/权限/参数类错误不重试；最终失败抛 `LLMError`。本次压测没有创建/调用该真实客户端（总是注入本地 fake），上述参数仅用于说明被测实现与真实运行时的默认边界。
- 并发上限的分工：同步 `/api/v1/answer` 的 LLM 调用发生在请求池工作线程内，并发由 `request_worker_threads=4` 限制；`llm_max_concurrency=8` 只包住 SSE 的异步 `acomplete` 调用；`embedding_max_concurrency=2`、`reranker_max_concurrency=1` 独立限制推理；队列满由 `workers + queue_limit` 与 `queue_timeout_seconds` 决定。
- SSE 路径（`POST /api/v1/answer/stream`，JSON `{query, collection, top_k}`）：
  - 优先使用 `acomplete` 异步客户端（注入的 async fake 或真实的 `AsyncDeepSeekClient`），并用 `llm_semaphore`（`llm_max_concurrency=8`）限制在途模型调用；若只注入了同步客户端，则回退到请求池线程内执行 `complete`。
  - 事件顺序与 `sequence`：每个事件带从 1 开始严格递增的 `sequence`；`progress` 覆盖 `queue/retrieve/embedding/vector/bm25/merge/rerank/context/gate/generate/validate/persist`，随后 `answer`、`done`；异常时为 `error` 后 `done`。
  - **只有通过校验的完整 `AnswerResponse` 才会作为 `answer` 事件发送**；未校验的模型原文不会出现在任何事件中；SSE 传输层额外加在事件上的 `sequence` 字段在校验前会被剥离（`answer` 事件本身仍是合法 `AnswerResponse` + `sequence`）。
  - 心跳：`sse_heartbeat_seconds=15 s`；客户端断开或任务取消时设置 `cancel_event`，取消未完成工作并保存可查询 trace。
  - `/api/v1/health` 为纯异步静态返回，不经过请求池；本实验用它测事件循环响应性。

### 2.5 阶段耗时与可观测性

- `AnswerResponse.timings_ms` 现包含 15 个键：`queue, query_embedding, embedding_wait, vector_recall, lexical_recall, candidate_merge, rerank, rerank_wait, context_selection, retrieval_total, evidence_gate, llm_generation, claim_validation, persistence, total`。
- 语义：
  - `queue`：准入/排队等待（见 §2.1，含执行器积压）；`total` 包含 `queue`；
  - `query_embedding`：含 `embedding_wait`（等待 embedding 信号量）+ 缓存查找 + 可能的基础模型编码；
  - `retrieval_total`：检索内部从开始到上下文选择结束（不含 `queue`）；
  - `evidence_gate`、`llm_generation`、`claim_validation`、`persistence`：回答阶段各步；`persistence` 为首次 trace 写入耗时（写入精确 `total` 的第二次 trace 更新在计算 `total` 之后，不计入 `total`）；
  - `rerank_wait`：等待 reranker 信号量；`linear` 模式下为 0。
- 实验中发现并已由 lead 修复的两处可观测性问题（供追溯，脚本不依赖修复前的行为）：
  1. `rerank_wait` 原先未写入 `timings_ms`，只存在于 trace `config.rerank_wait_ms`；现已写入。
  2. `queue` 原先进测量准入信号量等待，默认容量 36 下 c=20 全部立即准入，导致 `queue≈0` 而执行器积压只体现在客户端延迟；现已测量到 worker 实际启动，并计入服务端 `total`。
- 修复后，`client_minus_server_ms = latency_ms - server_total_ms` 在 pool c=10/20 为 39.09/97.59ms（主要来自 `total` 截止后的第二次 trace 写入、响应序列化、HTTP 与客户端调度），相对 `queue`（225.84/422.20ms）只占 17%/23%；inline 下该残差是事件循环串行等待（c=20 为 1936.17ms），coalesce/SSE 短批次下还会叠加一次性 I/O/调度抖动与流式传输。报告把它作为“排队是否被正确计量”的联合校验项。

## 3. 实验设计

### 3.1 被测系统与模拟边界

- **模拟 LLM**：本地 `SimulatedLLM`（同步 `time.sleep(0.12 s)`）/`AsyncSimulatedLLM`（SSE 用 `asyncio.sleep(0.10 s)`），每次返回固定且合法的 JSON：`{"answer":"证据结论 [C1]","claims":[{"text":"证据结论","citation_ids":["C1"]}]}`；同步 token 固定 120/30/150，SSE 固定 130/35/165（均为模拟输入，不是真实计费/用量）。**不调用任何真实模型 API**，因此本报告不声称任何真实 DeepSeek 延迟/QPS/成本。
- **主矩阵 Embedding**：`SimulatedEmbedder`，SHA-256 派生的 8 维向量，未命中固定 5 ms 延迟（coalesce 臂 50 ms），不发网络/模型推理。它只用于隔离并发、队列与缓存逻辑；`model_version=task06-fake-embed-v1` 会如实写入 trace 与缓存快照。
- **真实 Embedding 臂**：`LazyEmbedder(BAAI/bge-small-zh-v1.5, local_files_only=True)` + 同样的模拟 LLM（0.12 s）；只测量真实模型加载、真实查询编码、缓存命中/未命中与内存，不把差异归因于 LLM。
- **对照关系**：`inline-cacheoff`（`request_execution_mode=inline` + 缓存关闭）是同一代码库上的优化前对照；`pool-cacheoff` 隔离“线程池”效应；`pool-cacheon` 是 task 06 默认（优化后）。
- **单机、单进程**：每个 arm 一个 worker 子进程，内含一个 uvicorn 进程（`host=127.0.0.1`，随机空闲端口）和一个 httpx 客户端（同一进程）；无多 worker/gunicorn、无多机、无长时间 soak。每个 arm 结束后停止 server 并校验线程退出，父进程确认无遗留端口/进程。
- **数据**：每 worker 在临时目录种子 6 篇中文 Markdown 文档（证据链、并发、缓存、流式、检索、异步客户端），`chunk_size=160`、`overlap=30`、`top_k=5`、`context_k=3`、`rerank_mode=linear`、`retrieval_index_mode=auto`（实际命中 FTS5/BM25，见 `observed.lexical_backend`）、evidence gate 关闭；实测 7 个 active chunks、7 条向量（每 worker 独立种子，内容确定）。
- **健康探针**：独立 `httpx.AsyncClient` 每 25 ms 发一次 `GET /api/v1/health`（冒烟 15 ms），不计入负载请求；每 arm 先测 5 次基线，再在各并发级别的 measured batch 期间持续探测；SSE 臂在 5 条流期间探测。健康延迟包含 HTTP/网络与事件循环调度，是“事件循环响应性 + 本机传输”的近似，不是操作系统级调度延迟。

### 3.2 实验矩阵与计数

| arm | 场景 | 模式 / 缓存 | 并发级别 | 每级别请求数 | 冷启动/预热 | 说明 |
|---|---|---|---|---|---|---|
| `inline-cacheoff` | warm | inline / off | 1, 5, 10, 20 | 20 | 冷 1 + 预热 2 | 优化前对照；重复查询；全部未命中（缓存关闭） |
| `pool-cacheoff` | warm | pool / off | 1, 5, 10, 20 | 20 | 冷 1 + 预热 2 | 仅启用线程池；全部未命中 |
| `pool-cacheon` | warm | pool / on | 1, 5, 10, 20 | 20 | 冷 1 + 预热 2 | 优化后默认；冷请求未命中、其后全部命中 |
| `pool-cacheon-miss` | miss | pool / on | 5, 10 | 20 | 冷 1 + 预热 2 | 所有查询唯一；实测命中率 0% |
| `pool-cacheoff-miss` | miss | pool / off | 5, 10 | 20 | 冷 1 + 预热 2 | 所有查询唯一；缓存关闭 |
| `pool-cacheon-coalesce` | coalesce | pool / on | 5 | 5 | 无 | 5 个并发相同冷查询；50 ms 模拟未命中；单飞合并 |
| `pool-queuefull` | queue_full | pool / on | 4（workers=1, queue=1, timeout=0.2 s） | 4 | 无 | LLM 延迟 0.3 s；预期 2×200 + 2×429 |
| `pool-cacheon-sse` | sse_burst | pool / on | 5 条流 | 5 | 无 | 异步 fake LLM 0.1 s；校验 answer/done/sequence/不泄漏 |
| `real-pool-cacheon` | warm | pool / on；真实 bge-small | 1, 5 | 8 | 冷 1 + 预热 2 | 真实 Embedding + 模拟 LLM |
| `real-pool-cacheon-miss` | miss | pool / on；真实 bge-small | 5 | 8 | 冷 1 + 预热 2 | 真实 Embedding，全唯一查询 |

- 每个 arm 一个全新 worker 进程；warm/miss 臂在 arm 开始时先测 1 个冷请求、再跑 2 个预热请求，然后按 1→5→10→20（miss 为 5→10）顺序测各并发级别；同一 arm 内缓存跨级别保持：`pool-cacheon` 的冷请求未命中、2 个预热请求即命中，此后所有 measured 请求全部命中；`pool-cacheoff`/`inline-cacheoff` 因缓存关闭全部未命中；`miss` 臂所有查询唯一，冷/预热/measured 全部未命中。
- 逐请求总数：warm 臂 3×83=249；miss 臂 2×43=86；coalesce 5；queue-full 4；真实 warm 19；真实 miss 11；SSE 5 条流；合计 379 次 HTTP 请求（其中 measured 行 358 条：3×80 + 2×40 + 5 + 4 + 8 + 8 + 8 + 5 条流）。
- 并发语义：客户端以 `min(concurrency, N)` 个协程从共享队列取请求、闭环发压（收到响应立即发下一个）；`c > N` 不会出现，本实验 `N=20 ≥ c` 且每个并发级别恰好 20 个请求，c=20 时 20 个请求同时在途。
- 预热/冷启动：冷请求、2 个预热请求单独记录，不计入 measured 的 QPS/延迟/阶段统计；`miss` 臂的冷/预热查询也各不相同（均未命中），因此其命中率 0% 是全臂口径。

### 3.3 指标定义

- **请求成功**：HTTP 200、`AnswerResponse` 通过 Pydantic 校验、`answer == "证据结论 [C1]"`、`claims/citations` 非空且 C1 受支持、token 与模型名匹配模拟值；否则记为失败（`error_type`：`429_queue_full`、`5xx`、`timeout`、`transport_error`、`invalid_answer`、`unexpected_answer`、`invalid_sse` 等）。queue-full 臂的 429 是**预期拒绝**，单列统计，不计入成功。
- **QPS**：`成功请求数 / measured 批次墙钟秒`（`qps_success`）；另记录 `qps_attempted = 全部 measured / 墙钟`、`success_rate`、`error_rate`（失败/measured）。墙钟从批次开始到最后一个客户端响应结束，健康探针并发运行。
- **延迟**：客户端端到端 `latency_ms`（perf_counter 包住一次 HTTP 请求/流）；服务端 `latency_ms`/`timings_ms.total`；报告 avg/p50/p95/p99/min/max，采用 nearest-rank 分位数（`ceil(p*n)-1`），`p99` 在 N=20 时等于最大值，样本量小，应结合原始逐请求数据看尾部；失败请求的延迟另列（`latency_all`），成功请求延迟为 `latency_success`。
- **健康检查**：基线/负载期间每次探针的 `latency_ms`；报告 p50/p95/max、探针数、错误数；负载期间探针不计入 QPS/延迟。
- **缓存**：`/api/v1/runtime/metrics` 的 `embedding_cache` 前后快照（`hits/misses/coalesced/evictions/errors/requests/hit_rate`）；`measured_hit_rate` 依据每个成功请求 trace 的 `query_embedding_cache.cache_hit`（owner 未命中为 False，coalesced 等待者为 True）；`arm hits/misses/coalesced` 为 arm 结束快照；fake 臂额外记录底层 `embed_query` 调用次数（命中不调用）。
- **阶段耗时**：每个成功响应 `timings_ms` 15 个键的均值/p50/p95/max；`rerank_wait=0` 因 `rerank_mode=linear`；`query_embedding` 含 `embedding_wait`；`total` 含 `queue`。
- **CPU**：`time.process_time()` 进程 CPU（server+client+种子+模型加载，不含 Python/app 导入）；记录每个并发级别的 `load_cpu_seconds` 与 arm 总 CPU；父进程只做编排，不计入。
- **峰值内存**：Windows psapi `PeakWorkingSetSize`，scope 为 worker 进程生命周期峰值（server+client+种子数据+真实模型，若适用；含导入），父进程不计入；同时记录 load 前后的峰值。
- **`client_minus_server_ms`**：客户端延迟 − 服务端 `total`。pool c≥10 时应显著小于 `queue`（`total` 之后的第二次 trace 写入、响应序列化、HTTP、客户端调度）；inline 模式下它包含事件循环串行等待；coalesce/SSE 等短批次还含 post-total 尾部与传输开销，不能当作纯网络延迟。
- **验证（不变量）**：每个 worker 在结束前执行一组断言（见 §3.4），任何失败都会使 `verification.all_passed=false` 且脚本退出码非 0；全局检查另行校验矩阵完整性、inline 健康退化/吞吐、缓存命中 vs 未命中、真实 Embedding 的模型加载/内存/命中差异、队列等待进入 `timings.queue`。

### 3.4 验证项（摘要）

- 计划：每个 level 的 measured 数、成功数、答案文本、claims/citations 结构、token/模型、trace 存在且与响应一致（answer_id/answer/total/errors=[]）、`timings_ms` 15 键齐全、`llm_generation ≥ 0.8×模拟延迟`。
- 缓存：`pool-cacheon` 冷请求 miss、预热与所有 measured 命中、arm 快照 `hits=2+80=82, misses=1, requests=83`、底层 `embed_query` 仅 1 次；`pool-cacheoff`/`inline-cacheoff` 全 miss、`misses=83`、底层调用 83 次；miss 臂 `misses=43, hits=0`；coalesce 1 次 owner 未命中、4 个命中/合并、底层仅 1 次编码；queue-full 1 miss + 1 hit；SSE 1 miss + 4 命中/合并、底层仅 1 次编码。
- 队列/池：每 level 池计数增量（warm/miss/coalesce 为 submitted=completed=N, rejected=0；queue-full 为 4/2/2/0；SSE 为 10/10/0）；`queue` 进入 timings：pool c=10/20 时 measured 最大值 ≥100ms、均值 ≥100ms 且 `client−server` 残差 <0.5×queue 且 <300ms，inline 的 `queue` 全为 0（其等待由残差体现）；queue-full 第二个 accepted 请求 `queue ≥150ms`、`min(queue) ≤100ms` 且 `total ≥ queue + llm_generation`；coalesce 第 5 个请求 `queue ≥10ms`、SSE 第 5 条流 `queue ≥5ms`。
- 健康：基线 5 次全部 200；pool 臂负载期 p95<100 ms、至少 3 次探针；SSE 至少 2 次；inline 臂负载期 max≥30 ms（事件循环被阻塞）、无错误、至少 2 次探针（c=20 时探针可被阻塞 1.7s）。
- 真实 Embedding：`embedding_model_load_count=1`、模型加载耗时>100 ms、离线 env、`pool-cacheon` 命中率 1.0、真实 miss 臂命中率 0、实测 `query_embedding` 命中显著低于冷/未命中、峰值内存显著高于 fake 臂。
- 全局：每个 arm 的 worker 检查全部通过；warm/miss/extra/real 矩阵行齐全；c≥5 时 inline 健康 p95 ≥70ms 且 ≥1.5×pool，pool QPS ≥1.5×inline，inline QPS<12；cache 命中臂 `query_embedding` 均值 <0.5×未命中臂且未命中均值≥3ms；miss 臂命中率 0 且 `query_embedding` 均值≥3ms；真实臂模型加载 >100ms、命中/未命中 qe 差异成立、峰值内存 >1.5×fake。

- 总体：`all_passed=True`；worker 检查 414/414 通过；全局检查 37/37 通过；失败总数 0。
- 每个 worker 的完整检查清单见 `workers/<id>.json` 的 `verification.checks`；全局检查清单如下：

| 全局检查 | 结果 | 细节 |
|---|---|---|
| `all_workers_ok` | 通过 | workers=22 failed=[] |
| `warm_matrix_complete` | 通过 | missing=[] |
| `miss_matrix_complete` | 通过 | missing=[] |
| `extra_scenarios_present` | 通过 | coalesce / queue-full / sse |
| `real_embedding_scenarios_present` | 通过 | real c1 / real c5 / real miss c5 |
| `c1_inline_is_serialized` | 通过 | inline_qps=5.823 |
| `c1_pool_health_low` | 通过 | pool_p95=5.5819ms max=7.1756ms |
| `c5_inline_health_degrades` | 通过 | inline_p95=808.652ms pool_p95=8.5945ms inline_max=808.652ms |
| `c5_pool_qps_improves` | 通过 | pool_qps=18.08 inline_qps=5.97 |
| `c5_inline_is_serialized` | 通过 | inline_qps=5.97 |
| `c5_pool_health_low` | 通过 | pool_p95=8.5945ms max=10.8824ms |
| `c10_inline_health_degrades` | 通过 | inline_p95=1328.6872ms pool_p95=12.9327ms inline_max=1328.6872ms |
| `c10_pool_qps_improves` | 通过 | pool_qps=18.392 inline_qps=5.831 |
| `c10_inline_is_serialized` | 通过 | inline_qps=5.831 |
| `c10_pool_health_low` | 通过 | pool_p95=12.9327ms max=28.3643ms |
| `c20_inline_health_degrades` | 通过 | inline_p95=1673.0191ms pool_p95=20.3879ms inline_max=1673.0191ms |
| `c20_pool_qps_improves` | 通过 | pool_qps=17.209 inline_qps=5.88 |
| `c20_inline_is_serialized` | 通过 | inline_qps=5.88 |
| `c20_pool_health_low` | 通过 | pool_p95=20.3879ms max=23.7759ms |
| `c10_pool_queue_in_timings` | 通过 | queue_mean=225.8375ms client_minus_server_mean=39.0927ms resid/queue=0.173 |
| `c10_inline_queue_zero` | 通过 | inline_queue_mean=0.0ms |
| `c20_pool_queue_in_timings` | 通过 | queue_mean=422.2034ms client_minus_server_mean=97.5868ms resid/queue=0.231 |
| `c20_inline_queue_zero` | 通过 | inline_queue_mean=0.0ms |
| `c1_cache_hit_reduces_query_embedding` | 通过 | hit_qe=0.1075ms miss_qe=5.4313ms |
| `c1_cache_rates` | 通过 | hit_rate=1.0 miss_rate=0.0 |
| `c5_cache_hit_reduces_query_embedding` | 通过 | hit_qe=0.0961ms miss_qe=5.6172ms |
| `c5_cache_rates` | 通过 | hit_rate=1.0 miss_rate=0.0 |
| `c10_cache_hit_reduces_query_embedding` | 通过 | hit_qe=0.0916ms miss_qe=5.682ms |
| `c10_cache_rates` | 通过 | hit_rate=1.0 miss_rate=0.0 |
| `c20_cache_hit_reduces_query_embedding` | 通过 | hit_qe=0.0992ms miss_qe=5.5ms |
| `c20_cache_rates` | 通过 | hit_rate=1.0 miss_rate=0.0 |
| `miss_rows_have_zero_hit_rate` | 通过 | rows=4 |
| `miss_rows_query_embedding_cost` | 通过 | mean_qe=[5.5636, 5.5395, 5.9079, 5.6226] |
| `real_model_load_dominates_cold_start` | 通过 | model_load_ms=[13764.2777, 13764.2777, 13148.8698] |
| `real_warm_cache_hits` | 通过 | hit_rates=[1.0, 1.0] |
| `real_hit_query_embedding_below_cold_and_miss` | 通过 | cold_qe=24.8119ms warm_qe=0.115ms miss_qe=54.0904ms |
| `real_embedding_peak_memory_includes_model` | 通过 | real_peak=648.7MB fake_peak=189.8MB |

无失败项。

## 4. 结果

### 4.1 Before / After：warm 主矩阵

| arm | 并发 | 成功/请求 | QPS | 平均 ms | p50 | p95 | p99 | 错误率 | 健康 p50 | 健康 p95 | 健康 max | 实测命中率 | query_embedding 均值 | total 均值 | client−server 均值 | 峰值内存 MB | 级别 CPU s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `inline-cacheoff` | 1 | 20/20 | 5.82 | 171.70 | 171.61 | 175.86 | 177.47 | 0.0% | 140.45 | 146.12 | 147.67 | 0.0% | 5.47 | 157.72 | 13.98 | 189.4 | 0.89 |
| `inline-cacheoff` | 5 | 20/20 | 5.97 | 762.24 | 832.87 | 1008.60 | 1343.11 | 0.0% | 634.83 | 808.65 | 808.65 | 0.0% | 5.28 | 155.97 | 606.27 | 189.4 | 0.77 |
| `inline-cacheoff` | 10 | 20/20 | 5.83 | 1442.63 | 1353.04 | 2750.22 | 3421.61 | 0.0% | 849.00 | 1328.69 | 1328.69 | 0.0% | 5.57 | 159.62 | 1283.01 | 189.4 | 0.78 |
| `inline-cacheoff` | 20 | 20/20 | 5.88 | 2094.01 | 1712.08 | 3227.21 | 3390.15 | 0.0% | 646.01 | 1673.02 | 1673.02 | 0.0% | 5.48 | 157.83 | 1936.17 | 189.4 | 0.95 |
| `pool-cacheoff` | 1 | 20/20 | 5.79 | 172.73 | 172.27 | 175.37 | 176.45 | 0.0% | 3.66 | 5.89 | 7.41 | 0.0% | 5.43 | 158.55 | 14.17 | 189.8 | 1.41 |
| `pool-cacheoff` | 5 | 20/20 | 15.90 | 286.56 | 278.88 | 346.60 | 475.38 | 0.0% | 4.61 | 8.38 | 14.25 | 0.0% | 5.62 | 253.36 | 33.19 | 189.8 | 0.91 |
| `pool-cacheoff` | 10 | 20/20 | 16.82 | 474.14 | 506.60 | 578.31 | 699.83 | 0.0% | 4.30 | 10.64 | 18.19 | 0.0% | 5.68 | 434.23 | 39.91 | 189.8 | 0.89 |
| `pool-cacheoff` | 20 | 20/20 | 16.07 | 734.89 | 747.22 | 1219.35 | 1233.37 | 0.0% | 3.97 | 26.04 | 26.58 | 0.0% | 5.50 | 638.22 | 96.68 | 189.8 | 0.83 |
| `pool-cacheon` | 1 | 20/20 | 5.96 | 167.62 | 167.34 | 170.92 | 175.57 | 0.0% | 3.52 | 5.58 | 7.18 | 100.0% | 0.11 | 152.38 | 15.23 | 189.8 | 1.19 |
| `pool-cacheon` | 5 | 20/20 | 18.08 | 251.53 | 236.41 | 318.22 | 386.65 | 0.0% | 4.37 | 8.59 | 10.88 | 100.0% | 0.10 | 222.36 | 29.17 | 189.8 | 1.00 |
| `pool-cacheon` | 10 | 20/20 | 18.39 | 449.12 | 459.02 | 609.14 | 652.06 | 0.0% | 3.61 | 12.93 | 28.36 | 100.0% | 0.09 | 410.02 | 39.09 | 189.8 | 0.92 |
| `pool-cacheon` | 20 | 20/20 | 17.21 | 715.33 | 692.75 | 1112.19 | 1154.51 | 0.0% | 4.10 | 20.39 | 23.78 | 100.0% | 0.10 | 617.74 | 97.59 | 189.8 | 0.95 |

- 读法：`inline-cacheoff` 把同步工作放在事件循环里，请求只能串行完成，QPS 稳定在 5.8–6.0；并发升高时排队直接表现为端到端延迟（c=20 平均 2094ms）。`pool-cacheoff` 用 4 个 worker 并发执行，QPS 达 15.9–16.8；`pool-cacheon` 进一步去掉重复查询的嵌入计算，QPS 达 17.2–18.4。
- 所有 warm 请求 0 错误；`pool-cacheon` 的实测命中率 100%（冷 1 + 预热 2 + 20×4 全部命中，底层只编码 1 次）；`pool-cacheoff`/`inline` 0%。
- c=20 时 `pool-cacheon` 仍有 4 个 worker 的排队：`queue` 均值 422.20ms、total 均值 617.74ms；但 QPS 与 p95 仍显著优于 inline。`client−server` 均值 c=20 为 97.59ms（第二次 trace 写、响应序列化、HTTP/客户端调度），inline 为 1936.17ms（事件循环阻塞导致客户端等待）。
- 缓存对假嵌入（5ms）的绝对收益约 5ms/请求，因此 warm 下 `pool-cacheon` 与 `pool-cacheoff` 的 p50 差距不大；其价值在真实嵌入/miss 场景（§4.3、§4.7）与减少底层调用次数。
- 共享机器干扰、单次运行、无置信区间；c=1 时三种 arm 的 p50 接近（167–172ms），说明 1 并发下差异主要是基线噪声，扩缩容收益从 c=5 起才明显。

### 4.2 健康检查响应性

| row | 基线 p50 | 基线 p95 | 负载 p50 | 负载 p95 | 负载 max | 负载探针数 | 错误数 |
|---|---|---|---|---|---|---|---|
| `inline-cacheoff-c1` | 4.02 | 5.70 | 140.45 | 146.12 | 147.67 | 21 | 0 |
| `inline-cacheoff-c5` | 4.02 | 5.70 | 634.83 | 808.65 | 808.65 | 7 | 0 |
| `inline-cacheoff-c10` | 4.02 | 5.70 | 849.00 | 1328.69 | 1328.69 | 4 | 0 |
| `inline-cacheoff-c20` | 4.02 | 5.70 | 646.01 | 1673.02 | 1673.02 | 5 | 0 |
| `pool-cacheoff-c1` | 3.86 | 6.24 | 3.66 | 5.89 | 7.41 | 110 | 0 |
| `pool-cacheoff-c5` | 3.86 | 6.24 | 4.61 | 8.38 | 14.25 | 38 | 0 |
| `pool-cacheoff-c10` | 3.86 | 6.24 | 4.30 | 10.64 | 18.19 | 41 | 0 |
| `pool-cacheoff-c20` | 3.86 | 6.24 | 3.97 | 26.04 | 26.58 | 40 | 0 |
| `pool-cacheon-c1` | 4.21 | 6.01 | 3.52 | 5.58 | 7.18 | 109 | 0 |
| `pool-cacheon-c5` | 4.21 | 6.01 | 4.37 | 8.59 | 10.88 | 39 | 0 |
| `pool-cacheon-c10` | 4.21 | 6.01 | 3.61 | 12.93 | 28.36 | 37 | 0 |
| `pool-cacheon-c20` | 4.21 | 6.01 | 4.10 | 20.39 | 23.78 | 35 | 0 |
| `pool-cacheon-miss-c5` | 3.54 | 5.11 | 4.35 | 8.18 | 12.74 | 37 | 0 |
| `pool-cacheon-miss-c10` | 3.54 | 5.11 | 4.26 | 14.83 | 18.82 | 36 | 0 |
| `pool-cacheoff-miss-c5` | 5.13 | 12.67 | 3.98 | 10.75 | 11.12 | 39 | 0 |
| `pool-cacheoff-miss-c10` | 5.13 | 12.67 | 4.27 | 12.74 | 19.53 | 40 | 0 |
| `pool-cacheon-coalesce-c5` | 3.85 | 5.84 | 3.55 | 12.18 | 17.88 | 39 | 0 |
| `pool-queuefull-c4` | 3.55 | 5.81 | 3.56 | 4.37 | 11.20 | 24 | 0 |
| `pool-cacheon-sse-c5` | 3.77 | 4.52 | 4.96 | 34.02 | 34.02 | 19 | 0 |
| `real-pool-cacheon-c1` | 4.35 | 4.94 | 3.84 | 5.79 | 7.52 | 44 | 0 |
| `real-pool-cacheon-c5` | 4.35 | 4.94 | 4.34 | 11.26 | 11.26 | 18 | 0 |
| `real-pool-cacheon-miss-c5` | 3.48 | 5.17 | 3.87 | 10.60 | 11.55 | 21 | 0 |

- 基线（无负载）健康检查 p50/p95 为 3.5–6.2ms，所有 arm 0 错误。`inline` 在 c=1 就把健康 p50 抬到 140.45ms、p95 146.12ms；c=5/10/20 的 p95 分别为 808.65/1328.69/1673.02ms——同步检索+LLM 占用事件循环时，健康检查只能等待当前请求让出循环。
- `pool` 的 c=1/5/10/20 健康 p95 为 5.58–26.04ms（`pool-cacheoff` 最高 26.04ms，`pool-cacheon` 最高 20.39ms）；c=20 下仍保持 p50 3.97–4.10ms。c=20 inline 期间只完成 5 次探针（最长 1.67s），pool 期间完成 35–40 次；探针数差异本身也反映了事件循环可用性。
- `pool-queuefull` 与 `pool-cacheon-sse` 期间健康 p95 为 4.37/34.02ms；SSE 的 34ms 来自 5 条流与健康探针竞争，仍远低于 inline。
- 结论：健康检查延迟是任务 06 最直接的 before/after 指标；pool 把慢请求隔离在工作线程后，健康检查不再被串行推理拖住。共享机器仍会带来 p95 波动（如 26ms vs 5.6ms），但不改变量级结论。

### 4.3 冷启动、预热与缓存命中/未命中

#### 4.3.1 冷启动与预热（arm 级首次请求）

| arm | 并发 | 冷请求 ms | 冷 query_embedding ms | 冷 cache_hit | 预热命中 | 预热 query_embedding ms | 实测平均 ms | 实测 query_embedding 均值 ms | 实测命中率 | 本级别 embed_query 调用 |
|---|---|---|---|---|---|---|---|---|---|---|
| `inline-cacheoff` | 1 | 224.33 | 5.24 | False | [False, False] | 5.51 | 171.70 | 5.47 | 0.0% | 20 |
| `inline-cacheoff` | 5 | 224.33 | 5.24 | False | [False, False] | 5.51 | 762.24 | 5.28 | 0.0% | 20 |
| `inline-cacheoff` | 10 | 224.33 | 5.24 | False | [False, False] | 5.51 | 1442.63 | 5.57 | 0.0% | 20 |
| `inline-cacheoff` | 20 | 224.33 | 5.24 | False | [False, False] | 5.51 | 2094.01 | 5.48 | 0.0% | 20 |
| `pool-cacheoff` | 1 | 242.56 | 5.72 | False | [False, False] | 5.33 | 172.73 | 5.43 | 0.0% | 20 |
| `pool-cacheoff` | 5 | 242.56 | 5.72 | False | [False, False] | 5.33 | 286.56 | 5.62 | 0.0% | 20 |
| `pool-cacheoff` | 10 | 242.56 | 5.72 | False | [False, False] | 5.33 | 474.14 | 5.68 | 0.0% | 20 |
| `pool-cacheoff` | 20 | 242.56 | 5.72 | False | [False, False] | 5.33 | 734.89 | 5.50 | 0.0% | 20 |
| `pool-cacheon` | 1 | 211.46 | 5.89 | False | [True, True] | 0.11 | 167.62 | 0.11 | 100.0% | 0 |
| `pool-cacheon` | 5 | 211.46 | 5.89 | False | [True, True] | 0.11 | 251.53 | 0.10 | 100.0% | 0 |
| `pool-cacheon` | 10 | 211.46 | 5.89 | False | [True, True] | 0.11 | 449.12 | 0.09 | 100.0% | 0 |
| `pool-cacheon` | 20 | 211.46 | 5.89 | False | [True, True] | 0.11 | 715.33 | 0.10 | 100.0% | 0 |
| `pool-cacheon-miss` | 5 | 208.90 | 5.37 | False | [False, False] | 5.72 | 268.72 | 5.56 | 0.0% | 20 |
| `pool-cacheon-miss` | 10 | 208.90 | 5.37 | False | [False, False] | 5.72 | 468.91 | 5.54 | 0.0% | 20 |
| `pool-cacheoff-miss` | 5 | 219.22 | 5.21 | False | [False, False] | 5.51 | 269.52 | 5.91 | 0.0% | 20 |
| `pool-cacheoff-miss` | 10 | 219.22 | 5.21 | False | [False, False] | 5.51 | 461.89 | 5.62 | 0.0% | 20 |
| `real-pool-cacheon` | 1 | 239.52 | 24.81 | False | [True, True] | 0.14 | 168.54 | 0.12 | 100.0% | None |
| `real-pool-cacheon` | 5 | 239.52 | 24.81 | False | [True, True] | 0.14 | 283.23 | 0.12 | 100.0% | None |
| `real-pool-cacheon-miss` | 5 | 223.37 | 21.06 | False | [False, False] | 16.47 | 311.87 | 54.09 | 0.0% | None |

> 冷请求与 2 个预热请求是 arm 级首次请求，所有并发级别共用同一组冷/预热记录；`本级别 embed_query 调用` 为该并发级别 measured 批次的底层编码调用增量（不含冷/预热）；arm 级总调用次数与命中/未命中/合并计数见下方 arm cache 表。

- 冷请求是每个 arm 的第一次成功请求（此前无任何查询），包含首次检索/Chroma/FTS 访问与首次 trace 持久化；随后 2 次预热与 measured 批次共享同一服务进程。fake 臂冷请求 208.90–242.56ms，暖 p50 167–236ms（c=1/5），冷热差约 40–60ms；真实嵌入臂冷 239.52ms，暖 c=1 p50 168.90ms，`query_embedding` 冷 24.81ms → 暖命中 0.12ms。
- 真实嵌入的 **模型加载**（13.76s / 13.15s）发生在服务就绪/请求测量之前，不计入冷请求延迟，但决定进程的首次可用时间；`load_count=1` 验证单实例保护。`pool-cacheon` 暖缓存下 measured 命中 100%，冷请求本身是 cache miss。
- 预热后 `query_embedding` 从 5.89ms（冷 miss）降到 0.11ms（暖 hit）；`pool-cacheoff` 冷/暖都约 5.3–5.7ms，符合“缓存关闭”的预期。
- 该表只描述冷/暖一次性的进程内状态；OS 文件缓存、真实 API 首次连接、JIT/线程池初始化未单独控制变量。

#### 4.3.2 唯一查询（未命中）臂

| arm | 并发 | 成功/请求 | QPS | 平均 ms | p50 | p95 | 命中率 | query_embedding 均值 | query_embedding p95 | total 均值 | 健康 p95 | 峰值内存 MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pool-cacheon-miss` | 5 | 20/20 | 16.75 | 268.72 | 262.46 | 315.85 | 0.0% | 5.56 | 5.81 | 242.88 | 8.18 | 189.7 |
| `pool-cacheon-miss` | 10 | 20/20 | 17.13 | 468.91 | 499.94 | 602.19 | 0.0% | 5.54 | 5.78 | 433.44 | 14.83 | 189.7 |
| `pool-cacheoff-miss` | 5 | 20/20 | 16.58 | 269.52 | 267.57 | 294.52 | 0.0% | 5.91 | 6.90 | 242.08 | 10.75 | 189.6 |
| `pool-cacheoff-miss` | 10 | 20/20 | 16.48 | 461.89 | 503.09 | 567.25 | 0.0% | 5.62 | 6.05 | 424.23 | 12.74 | 189.6 |

- miss 臂每次请求使用不同的查询文本（同一主题，场景编号不同），因此每个请求都是 embedding cache miss；`pool-cacheon-miss` 与 `pool-cacheoff-miss` 的实测命中率均为 **0%**，`query_embedding` 均值 5.54–5.91ms，c=5/10 的 QPS 16.5–17.1、p50 262–503ms。
- 与 warm 的 `pool-cacheon` 对比（c=10：QPS 18.39、p50 459.02ms、`query_embedding` 0.09ms）可见：缓存未命中时每次多 ~5.5ms 嵌入，且真实查询的候选分布略不同；假嵌入只有 5ms，故总 QPS 只差约 1.3–1.9，不能据此夸大缓存收益。
- 真正体现缓存价值的是真实嵌入臂：miss c=5 的 `query_embedding` 均值 54.09ms，而 warm 命中仅 0.12ms（§4.7）；模型越贵、查询重复越多，缓存与 single-flight 的价值越大。
- miss 臂 20/20 成功、0 错误；没有把“缓存关闭”误标为失败。

### 4.4 阶段耗时分布

| 阶段 | inline/off c20 | pool/off c20 | pool/on c1 | pool/on c5 | pool/on c10 | pool/on c20 | miss/on c10 | real/on c5 |
|---|---|---|---|---|---|---|---|---|
| `queue` | 0.00 / 0.00 | 429.17 / 896.98 | 0.54 / 1.17 | 41.30 / 70.06 | 225.84 / 373.71 | 422.20 / 817.56 | 234.58 / 343.80 | 34.89 / 176.77 |
| `query_embedding` | 5.48 / 5.68 | 5.50 / 5.86 | 0.11 / 0.14 | 0.10 / 0.12 | 0.09 / 0.12 | 0.10 / 0.14 | 5.54 / 5.78 | 0.12 / 0.24 |
| `embedding_wait` | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.01 | 0.01 / 0.02 |
| `vector_recall` | 6.22 / 6.83 | 9.51 / 18.48 | 5.79 / 6.51 | 7.18 / 14.27 | 7.97 / 17.31 | 7.61 / 13.87 | 9.36 / 19.72 | 9.69 / 24.33 |
| `lexical_recall` | 9.92 / 11.58 | 30.21 / 52.57 | 9.23 / 10.21 | 12.08 / 23.21 | 18.78 / 51.22 | 20.98 / 46.64 | 18.80 / 55.40 | 19.78 / 63.08 |
| `candidate_merge` | 0.07 / 0.08 | 0.08 / 0.10 | 0.07 / 0.08 | 0.07 / 0.09 | 0.07 / 0.09 | 0.07 / 0.08 | 0.07 / 0.12 | 0.07 / 0.09 |
| `rerank` | 0.17 / 0.24 | 0.19 / 0.24 | 0.16 / 0.24 | 0.18 / 0.22 | 0.17 / 0.22 | 0.16 / 0.21 | 0.16 / 0.22 | 0.17 / 0.22 |
| `rerank_wait` | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| `context_selection` | 0.05 / 0.07 | 0.06 / 0.07 | 0.06 / 0.07 | 0.06 / 0.07 | 0.05 / 0.08 | 0.05 / 0.07 | 0.07 / 0.10 | 0.06 / 0.08 |
| `retrieval_total` | 27.88 / 29.39 | 67.25 / 107.69 | 21.49 / 23.11 | 37.36 / 65.90 | 43.52 / 68.71 | 45.39 / 69.50 | 55.64 / 89.52 | 56.36 / 146.56 |
| `evidence_gate` | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| `llm_generation` | 120.42 / 120.83 | 120.58 / 121.60 | 120.44 / 120.75 | 120.52 / 121.02 | 120.46 / 120.78 | 120.80 / 122.04 | 120.57 / 120.85 | 120.33 / 120.53 |
| `claim_validation` | 2.68 / 2.95 | 6.75 / 15.32 | 2.91 / 5.12 | 7.96 / 28.21 | 6.23 / 17.87 | 10.27 / 28.57 | 5.83 / 12.61 | 13.06 / 43.39 |
| `persistence` | 6.50 / 6.89 | 14.10 / 35.13 | 6.63 / 7.67 | 14.87 / 56.67 | 13.61 / 37.56 | 18.68 / 48.24 | 16.45 / 50.06 | 14.58 / 29.97 |
| `total` | 157.83 / 159.00 | 638.22 / 1090.89 | 152.38 / 155.61 | 222.36 / 257.25 | 410.02 / 525.14 | 617.74 / 992.45 | 433.44 / 551.48 | 239.58 / 460.89 |
| 闭合计（queue+retrieval_total+gate+llm+validation+persistence） | 157.48 / total=157.83 | 637.85 / total=638.22 | 152.02 / total=152.38 | 222.00 / total=222.36 | 409.66 / total=410.02 | 617.35 / total=617.74 | 433.07 / total=433.44 | 239.22 / total=239.58 |

- 表内为均值 / p95（ms，见 `results[].stages`）；`retrieval_total` 是检索阶段合计，`total` 是请求端到端服务端耗时（含 queue、gate、LLM、validation、persistence）；`inline` 下 queue 恒为 0，客户端看到的等待进入 `client−server`。
- 排队在 c≥10 成为主导项：`pool-cacheon` c=10 `queue` 225.84ms、c=20 422.20ms（p95 373.71/817.56ms），与 QPS/p50 表一致；`pool-cacheoff` c=20 queue 429.17ms。`llm_generation` 在全部 arm 稳定在 ~120.4–120.8ms，验证模拟 LLM 固定延迟生效。
- 向量化：命中 0.09–0.11ms vs miss 5.47–5.91ms；向量召回 5.8–9.7ms；词法召回 6.2–30.2ms（随并发/索引页竞争波动）；merge ~0.1–0.3ms；linear rerank ~0.2ms；context ~0.1ms；校验 2.7–10.3ms；持久化 6.5–18.7ms（含两次 trace 写）。
- 真实嵌入臂（c=5）：queue 34.89ms、query_embedding 0.12ms、vector 9.36ms、lexical 19.72ms、llm 120.33ms、total 239.58ms；miss 臂 c=10：queue 234.58ms、query_embedding 5.54ms、total 433.44ms。
- 阶段和 `total` 与端到端实测的差值在 `client−server` 中体现；本报告不把“服务端 total”当作客户端延迟，也不忽略 queue。

### 4.5 队列与排队：queue-full 与单飞合并

#### 4.5.1 queue-full 臂（workers=1, queue_limit=1, queue_timeout=0.2 s）

| 请求序号 | 并发 | 状态 | 错误类型 | 客户端延迟 ms | 服务端 total ms | queue ms | llm ms | 回复 |
|---|---|---|---|---|---|---|---|---|
| 0 | 4 | 200 | - | 405.58 | 347.31 | 2.38 | 300.94 | 证据结论 [C1] |
| 1 | 4 | 200 | - | 747.13 | 711.46 | 377.48 | 300.43 | 证据结论 [C1] |
| 2 | 4 | 429 | 429_queue_full | 247.24 | - | - | - | - |
| 3 | 4 | 429 | 429_queue_full | 246.52 | - | - | - | - |

- 请求池（arm 结束快照）：submitted=4, completed=2, rejected=2, failed=0, queue_ms_avg=189.93, queue_ms_max=377.48。
- 健康探针（3.5636 / 4.3719 / 11.2011 ms，n=24，错误 0）；基线 p50/p95=3.55/5.81 ms。
- 缓存：misses=1, hits=1, requests=2，底层 embed_query 调用 1 次；LLM 调用 2 次。
- QPS（成功/墙钟）：2.67；成功请求延迟 576.36 / p95 747.13 ms；全部请求延迟 411.62 ms；峰值内存 189.7 MB；级别 CPU 0.20 s。

- 配置：`worker_threads=1`、`queue_limit=1`（容量=2）、准入等待超时 0.2s、模拟 LLM 0.3s、4 并发；结果 2×200 + 2×429（`error_types={"429_queue_full":2}`），错误率 50% 是预期结果，不是缺陷。
- 被接纳的 2 个请求：`queue` 分别 2.38ms 与 377.48ms，端到端 405.58ms / 747.13ms；第二个请求在第一个完成后才获得 worker，排队被计入 `timings.queue`，其 `total` 含 `queue + llm_generation`。2 个 429 在准入等待约 0.2s 后快速失败（客户端 247.24/246.52ms），不会无限排队。
- 期间健康探针 24 次、0 错误，p50/p95 3.56/4.37ms（max 11.20ms）；队列满不拖垮健康检查。
- 语义边界：`request_queue_timeout_seconds` 限制的是**准入槽**等待；容量内的请求仍会在 ThreadPoolExecutor 队列中等待（已计入 `queue`）。若需更短的总排队上限，应降低 `queue_limit`/worker 数或缩短单请求时间；当前未实现“准入后总排队超时取消执行中任务”。

#### 4.5.2 单飞合并（coalesce）臂

| 请求序号 | 状态 | 客户端延迟 ms | 服务端 total ms | queue ms | query_embedding ms | cache_hit | coalesced | encoded | 回复 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 200 | 1242.51 | 831.17 | 2.54 | 50.59 | False | False | True | 证据结论 [C1] |
| 1 | 200 | 513.07 | 235.56 | 2.73 | 44.19 | True | False | False | 证据结论 [C1] |
| 2 | 200 | 288.38 | 211.30 | 1.32 | 50.13 | True | True | False | 证据结论 [C1] |
| 3 | 200 | 1063.70 | 640.12 | 1.88 | 48.95 | True | False | False | 证据结论 [C1] |
| 4 | 200 | 1271.48 | 1182.81 | 215.61 | 0.16 | True | False | False | 证据结论 [C1] |

- 缓存快照：hits=3, coalesced=1, misses=1, requests=5；底层 embed_query 调用 1 次（5 个并发请求只真正编码 1 次）。
- 健康（3.55 / 12.18 / 17.88 ms，n=39）；QPS=3.92；成功延迟 875.83 ms；峰值内存 189.7 MB。

- 场景：5 个并发相同冷查询、50ms 模拟嵌入延时。结果：1 个 owner 未命中 + 1 个 coalesced 等待者 + 3 个后续命中；底层 `embed_query` 仅 1 次，5/5 成功、0 错误、健康 p95 17.88ms（§4.2）。
- canonical 窗口内该 arm 出现一次性 I/O/调度尖峰：均值 875.83ms、p50 1063.70ms、max 1271.48ms（仍 5/5 成功、缓存计数正确）；16:25 空闲窗口单独复跑一次（`evals/results/task06/repeat-coalesce/`，不替换主表）：均值 375.37ms、p50 363.88ms、p95 483.18ms，cache 计数同为 1 miss + 1 coalesced + 3 hit、5/5 成功、自检通过。该尖峰更像共享机器调度/磁盘抖动，而非 single-flight 缺陷；未做更多重复以确认分布。
- 单飞机制的价值：并发相同查询只触发一次模型调用，等待者共享同一个 Future/Event；失败会唤醒等待者且不缓存错误（`errors` 计数与单测覆盖）。

### 4.6 SSE 并发（5 条流）

| 流 | 状态 | 客户端延迟 ms | 事件数 | sequence 连续 | answer 事件 | error 事件 | done 在最后 | done 一致 | answer 校验 | 未校验文本泄漏 | trace 校验 | 服务端 total ms | queue ms | llm ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 200 | 313.38 | 26 | True | 1 | 0 | True | True | True | False | True | 233.37 | 6.50 | 102.27 |
| 1 | 200 | 320.92 | 26 | True | 1 | 0 | True | True | True | False | True | 220.55 | 4.36 | 85.28 |
| 2 | 200 | 364.84 | 26 | True | 1 | 0 | True | True | True | False | True | 260.68 | 4.89 | 89.42 |
| 3 | 200 | 346.54 | 26 | True | 1 | 0 | True | True | True | False | True | 251.93 | 4.34 | 97.40 |
| 4 | 200 | 372.37 | 26 | True | 1 | 0 | True | True | True | False | True | 274.64 | 87.11 | 83.05 |

- 每流事件顺序：`progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → progress → answer → done`；`progress` 覆盖的阶段：`queue, embedding, vector, bm25, merge, rerank, context, retrieve, gate, generate, validate, persist`。
- 健康（流期间）：p50/p95/max=4.96/34.02/34.02 ms，n=19，错误 0；基线 p50/p95=3.77/4.52 ms。
- 缓存：hits=4, coalesced=0, misses=1, requests=5；底层 embed_query 调用 1 次；LLM 调用 5 次（async fake，0.1 s）。
- 请求池：submitted=10, completed=10, rejected=0；批墙钟 0.38 s；QPS（流/秒）=13.31；峰值内存 189.5 MB。

- 5 条并发 SSE 流，使用异步模拟 LLM（0.1s）；5/5 成功、0 错误；每条流均收到 26 个事件（24 个 `progress` + `answer` + `done`），`sequence` 为 1..26 连续无缺口；进度阶段覆盖 `queue/embedding/vector/bm25/merge/rerank/context/retrieve/gate/generate/validate/persist`。
- `answer` 事件通过完整 `AnswerResponse` 校验（answer/claims/citations/trace_id/answer_id），无未校验文本泄漏（`unvalidated_text_leaked=false`）；`done` 与 answer 的 trace/answer_id 一致；每流 trace 均可回查。延迟 p50 346.54ms / p95 372.37ms（含 0.1s 模拟 LLM 与 5 流并发竞争），健康 p50/p95 4.96/34.02ms。
- 与同步 JSON 路径对比：SSE 在 `prepare` 阶段占用 worker，`generate` 阶段使用异步客户端（不长期占 worker），因此 5 条流不会阻塞健康检查或其它请求；代价是每条流有独立的 trace/事件序列与心跳开销。
- 断开/取消/错误路径由 `tests/test_runtime_streaming.py` 覆盖（断线后 Trace 可查、取消保存 `request_cancelled` 零 token、LLM 失败 error+done、未校验内容不泄漏）；本负载矩阵只测成功流，不把失败路径混入错误率。

### 4.7 真实 Embedding + 模拟 LLM

| arm | 并发 | 请求 | 模型加载 ms | 启动 ms | 冷请求 ms | 冷 query_embedding ms | 冷命中 | 预热命中 | 实测平均 ms | 实测 query_embedding 均值 ms | 实测命中率 | total 均值 ms | 健康 p95 ms | 峰值内存 MB | 级别 CPU s | seed ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `real-pool-cacheon` | 1 | 8/8 | 13764.3 | 107.5 | 239.52 | 24.81 | False | [True, True] | 168.54 | 0.12 | 100.0% | 153.44 | 5.79 | 648.7 | 0.44 | 757 |
| `real-pool-cacheon` | 5 | 8/8 | 13764.3 | 107.5 | 239.52 | 24.81 | False | [True, True] | 283.23 | 0.12 | 100.0% | 239.58 | 11.26 | 648.7 | 0.55 | 757 |
| `real-pool-cacheon-miss` | 5 | 8/8 | 13148.9 | 109.8 | 223.37 | 21.06 | False | [False, False] | 311.87 | 54.09 | 0.0% | 283.65 | 10.60 | 648.5 | 5.77 | 827 |

- `real-pool-cacheon`：model=BAAI/bge-small-zh-v1.5；model_version=7999e1d3359715c523056ef9478215996d62a620；load_count=1（metrics=1）；model_load_ms=13764.3；startup_ms=107.5；HF_HOME=E:\LearningForOffer\.cache\huggingface；HF_HUB_OFFLINE=1；torch=2.14.0+cpu（threads=8）；seed_ms=756.5；worker 总墙钟=19.1 s；峰值内存 648.7 MB。
- `real-pool-cacheon-miss`：model=BAAI/bge-small-zh-v1.5；model_version=7999e1d3359715c523056ef9478215996d62a620；load_count=1（metrics=1）；model_load_ms=13148.9；startup_ms=109.8；HF_HOME=E:\LearningForOffer\.cache\huggingface；HF_HUB_OFFLINE=1；torch=2.14.0+cpu（threads=8）；seed_ms=826.7；worker 总墙钟=17.2 s；峰值内存 648.5 MB。

- 真实 `BAAI/bge-small-zh-v1.5`（`model_version=7999e1d3359715c523056ef9478215996d62a620`，离线 HF 缓存，torch 2.14.0+cpu 8 线程）加载 13.76s（warm 臂）/13.15s（miss 臂），`load_count=1`，峰值 ~648.7MB；模型加载发生在请求测量前，不摊入请求延迟，但决定冷启动可用时间。
- 真实嵌入下：c=1 QPS 5.93、平均 168.54ms、p50 168.90ms、p95 172.04ms、健康 p95 5.79ms；c=5 QPS 15.39、平均 283.23ms、p50 246.78ms、p95 497.59ms、健康 p95 11.26ms；miss c=5（每次唯一查询）QPS 13.61、平均 311.87ms、p50 290.03ms、p95 468.31ms、健康 p95 10.60ms。
- 缓存效果在真实嵌入上清晰：冷 `query_embedding` 24.81ms → 暖命中 0.12ms；miss c=5 均值 54.09ms（含真实编码），warm c=5 仅 0.12ms；warm 臂 19 次请求 = 1 次冷未命中（唯一一次真实编码）+ 18 次命中；miss 臂 11 次请求全部未命中（冷 1 + 预热 2 + measured 8，均需真实编码），因此 measured 每请求一次编码。
- 真实嵌入的请求仍叠加模拟 LLM 0.12s；这些数字只说明“真实嵌入 + 模拟下游”的表现，不代表真实 DeepSeek 端到端 QPS/延迟；共享受限机器影响，c=5 p95 497.59ms 含调度抖动。
- **冷启动分解**：应用侧 `模型加载 13.76s` vs `启动 0.11s` vs `首次请求 0.24s`，模型加载占约 97%；另有 Python/app 导入约 7–12s（worker 计时之外，计入父进程墙钟与峰值内存）。真实 miss c=5 相对 warm c=5 的 `query_embedding` 为 54.09 vs 0.12ms、平均延迟 +28.6ms、QPS -11.6%，而 LLM 固定 120.3–120.7ms 不变，故差异归因于真实 Embedding/限流等待，**不归因于 LLM**；峰值内存 648.5–648.7MB 约为 fake 臂的 3.4×，是真实模型/torch 的成本。

### 4.8 CPU 与峰值内存

| row | 峰值内存 MB（load 前→最终） | 级别 CPU s | arm 总 CPU s | 级别墙钟 s | worker 墙钟 s | seed ms | 模型加载 ms |
|---|---|---|---|---|---|---|---|
| `inline-cacheoff-c1` | 189.4 → 189.4 | 0.89 | 6.75 | 3.43 | 17.58 | 571 | 0.0 |
| `inline-cacheoff-c5` | 189.4 → 189.4 | 0.77 | 6.75 | 3.35 | 17.58 | 571 | 0.0 |
| `inline-cacheoff-c10` | 189.4 → 189.4 | 0.78 | 6.75 | 3.43 | 17.58 | 571 | 0.0 |
| `inline-cacheoff-c20` | 189.4 → 189.4 | 0.95 | 6.75 | 3.40 | 17.58 | 571 | 0.0 |
| `pool-cacheoff-c1` | 189.8 → 189.8 | 1.41 | 7.19 | 3.46 | 11.17 | 571 | 0.0 |
| `pool-cacheoff-c5` | 189.8 → 189.8 | 0.91 | 7.19 | 1.26 | 11.17 | 571 | 0.0 |
| `pool-cacheoff-c10` | 189.8 → 189.8 | 0.89 | 7.19 | 1.19 | 11.17 | 571 | 0.0 |
| `pool-cacheoff-c20` | 189.8 → 189.8 | 0.83 | 7.19 | 1.24 | 11.17 | 571 | 0.0 |
| `pool-cacheon-c1` | 189.8 → 189.8 | 1.19 | 6.88 | 3.35 | 10.36 | 550 | 0.0 |
| `pool-cacheon-c5` | 189.8 → 189.8 | 1.00 | 6.88 | 1.11 | 10.36 | 550 | 0.0 |
| `pool-cacheon-c10` | 189.8 → 189.8 | 0.92 | 6.88 | 1.09 | 10.36 | 550 | 0.0 |
| `pool-cacheon-c20` | 189.8 → 189.8 | 0.95 | 6.88 | 1.16 | 10.36 | 550 | 0.0 |
| `pool-cacheon-miss-c5` | 189.7 → 189.7 | 0.88 | 4.25 | 1.19 | 5.58 | 585 | 0.0 |
| `pool-cacheon-miss-c10` | 189.7 → 189.7 | 0.86 | 4.25 | 1.17 | 5.58 | 585 | 0.0 |
| `pool-cacheoff-miss-c5` | 189.6 → 189.6 | 0.73 | 4.05 | 1.21 | 5.61 | 542 | 0.0 |
| `pool-cacheoff-miss-c10` | 189.6 → 189.6 | 1.02 | 4.05 | 1.21 | 5.61 | 542 | 0.0 |
| `pool-cacheon-coalesce-c5` | 189.7 → 189.7 | 0.50 | 2.55 | 1.27 | 3.88 | 621 | 0.0 |
| `pool-queuefull-c4` | 189.7 → 189.7 | 0.20 | 2.22 | 0.75 | 3.15 | 630 | 0.0 |
| `pool-cacheon-sse-c5` | 189.5 → 189.5 | 0.39 | 2.39 | 0.38 | 2.78 | 533 | 0.0 |
| `real-pool-cacheon-c1` | 648.7 → 648.7 | 0.44 | 22.55 | 1.35 | 19.11 | 757 | 13764.3 |
| `real-pool-cacheon-c5` | 648.7 → 648.7 | 0.55 | 22.55 | 0.52 | 19.11 | 757 | 13764.3 |
| `real-pool-cacheon-miss-c5` | 648.5 → 648.5 | 5.77 | 29.34 | 0.59 | 17.23 | 827 | 13148.9 |

- 每个 arm 在独立 worker 子进程中运行，峰值工作集（psapi，进程生命周期）含 uvicorn 服务端 + httpx 客户端 + 种子导入；因此不是“纯服务端常驻内存”，也不是“每请求增量”。fake 臂约 189.4–189.8MB，真实嵌入臂约 648.5–648.7MB（主要是模型/torch）。
- 级别 CPU 为 measured 批次前后的进程 CPU 增量（server+client），fake warm 臂每级 0.7–1.4s、真实臂 0.4–5.8s；arm 总 CPU 含 seed、启动、模型加载（真实 warm 22.55s、miss 29.34s）。这些是进程级观测，不是按协程/线程拆分。
- 共享机器（canonical 窗口后台 msedge 等，CPU 18–35%）使绝对 CPU/内存值带噪声；未观测到 OOM、worker 失败或明显换页失败；canonical 窗口可用内存 5.1–5.5GiB，真实嵌入臂峰值 648.7MB；未观测到 OOM、worker 失败或换页失败（更早首轮在游戏高负载、低可用内存窗口也完成了真实臂，但未用于本报告数字）。
- 未做内存泄漏/长稳测试；如需容量规划，应在独占机器上跑更长 keep-alive、更大并发并监控 RSS/FD/线程数。

## 5. 失败与边界情况分析

- **预期失败**：`pool-queuefull` 的 2 个 429（队列容量=2、4 并发、准入超时 0.2s）是设计要求；`errors` 仅 `429_queue_full`，无 5xx/超时/连接错误。warm/miss/coalesce/SSE/真实臂全部 0 错误。
- **验证通过**：worker 检查 414/414、全局检查 37/37（合计 451/451）通过；覆盖计划完整性、各 arm 成功数、健康检查、缓存计数、queue 统计、SSE 事件/序列/不泄漏、真实模型 load_count=1、阶段键齐全、trace 可回查等。
- **before 的退化**：inline 并非“失败”而是对照：事件循环被同步工作占用，健康检查 p95 达 808–1673ms、QPS 停在 ~5.8–6.0；这正是任务 06 要消除的问题。inline c=20 的 client−server 高达 1936ms 也说明客户端在等被阻塞的 loop。
- **canonical coalesce 尖峰**：一次性的 I/O/调度异常使 p50 到 1063.70ms；16:25 空闲窗口复跑为 p50 363.88ms、p95 483.18ms，缓存计数与 5/5 成功一致；保留主表原值并加旁证，不静默替换。
- **开发过程中发现并修复的观测性问题**（非最终失败）：`timings_ms` 最初缺少 `rerank_wait`（已补齐并从 config 兜底）；队列等待最初只计准入槽（已改为准入到 worker 实际开始，计入 `timings.queue`/total，`queue_timeout` 仍只约束准入，已在 §4.5/§6 说明）；`client_minus_server` 自检阈值因测量口径变化调整过一次，最终 canonical 全部通过。
- **未覆盖的失败**：真实 DeepSeek 超时/限流/网络中断、真实 429/5xx；真实嵌入 OOM/模型缺失；多 worker 竞争；SSE 中途断线在负载下的比例（单测覆盖功能，不在负载矩阵）。

## 6. 限制与未测量项

1. **模拟 LLM，不是真实 DeepSeek 负载**：所有 LLM 调用为本地固定延迟（同步 0.12s、SSE 0.10s）+ 确定性 JSON，token 数为固定模拟值；未调用任何真实 API（`llm_api_key=None`，`real_api_calls=0`）。因此本报告**不声称**真实 DeepSeek 的延迟、QPS、重试、限流、token 成本或长尾行为；真实模型实验见任务 02 的独立记录，本报告未复用。真实 Embedding 臂也仅替换 Embedding，LLM 仍是模拟的。
2. **主矩阵为 fake Embedding**：SHA-256 8 维向量 + 未命中 5ms 模拟延迟（coalesce 50ms），不代表真实 bge 的向量质量/耗时。真实 Embedding 只测了 `BAAI/bge-small-zh-v1.5`（CPU、离线缓存、8 线程），无 GPU、无 cross-encoder（`rerank_mode=linear`，reranker 信号量/`rerank_wait` 在该模式下恒为 0，未覆盖 cross-encoder 加载与并发）。
3. **单机、单进程、无多 worker/多机**：每个 arm 一个 uvicorn 进程，客户端与服务器在同一进程；无 gunicorn/多 worker、无跨进程/跨机网络、无负载均衡、无反向代理、无真实网络延迟；SQLite 只测了进程内并发（WAL/busy_timeout/写锁），未测跨进程写竞争。
4. **样本量与运行时长**：每并发级别 20 个 measured 请求（c=20 时 p99=最大值），coalesce 仅 5、SSE 仅 5 条流；没有长时间 soak、无内存泄漏/连接泄漏/句柄增长测试、无缓存淘汰（`max_entries=256` 未触及，`evictions=0`）、无队列超时在默认容量下的触发（默认 36 容量在 c=20 未满）、无 429 后的恢复/重试压测。
5. **共享机器与噪声**：canonical 窗口（16:19–16:22）游戏已退出、可用内存 5.1–5.5GiB，但仍有 msedge 等背景进程（CPU 18–35%）；健康 p95/max 与 retrieval 阶段对瞬时抢核敏感；coalesce 臂出现一次性 I/O/调度尖峰。更早的首轮全量处于游戏高负载窗口，未用于本报告数字。结果不是“干净隔离环境”的基准。
6. **健康检查口径**：探针衡量事件循环响应性 + 本机 HTTP/序列化/调度，不是 OS 级延迟；探针与客户端/服务器同机同进程；inline 下探针数仅 4–21；队列满臂探针 24 次。
7. **计时与资源口径**：`timings_ms.total` 在首次 trace 写入后截止，第二次 trace 更新、响应序列化、HTTP、客户端调度计入 `client−server` 残差；`persistence` 只含首次写入。峰值内存为 psapi 进程生命周期峰值（含 Python/app 导入、seed、真实模型；父子同进程内 server+client 不可分）；CPU 用 `time.process_time()`、不含 Python/app 导入（约 7–12s，但计入墙钟）；父进程不计入；各 arm 独立进程、串行测量。
8. **真实 Embedding 冷启动分解**：`model_load_ms` 含 `sentence_transformers`/`torch` 导入 + 权重加载；应用导入（约 7–12s）单列在 worker 之外；不同机器/缓存状态下数值会变化；torch 线程数 8 是运行时默认值，会随 CPU/游戏负载变化。
9. **边界行为依赖测试而非压测**：取消/断开、LLM 错误、未校验输出、异步客户端重试/截止时间、SQLite 并发写、单实例加载等由 `tests/` 现有用例覆盖；本压测重点覆盖 queue-full 429、SSE 校验/顺序/不泄漏、健康/缓存/阶段计量与真实 Embedding 冷启动；其余边界行为由上述测试覆盖；未重复运行全量 pytest（root 在本压测开始前完成；preflight 等待其结束 32s）。`coalesce` 的重复观测是单次复跑，不是统计显著的稳定性结论。
10. **可观测性经验**：`rerank_wait` 与 `queue` 口径是在本任务中与 lead 协作修正后才纳入；修复前数据不可比。`client−server` 在短批次（coalesce/SSE）下包含显著的 post-total 尾部，不能简单当作网络延迟。

## 7. 结论

1. **inline 对照不可用于生产并发**：同步检索+LLM 在事件循环上串行，导致（a）健康检查在 c=1 即 p95 146ms、c=20 达 1673ms（探针可被阻塞 0.6–1.7s）；（b）QPS 上限约 5.9，c=20 平均延迟 2094ms/p95 3227ms；（c）服务端 `queue` 恒 0，等待转移到客户端（残差 1936ms）。这验证了 task 06 引入线程池的必要性。
2. **有界请求池达到“健康低延迟 + 吞吐提升”的目标**：`pool-cacheon` 在 c=5/10/20 的 QPS 为 18.08/18.39/17.21（inline 的 3.0/3.2/2.9 倍），健康 p50 3.5–4.4ms、p95 5.6–20.4ms（全集 pool 最大 34ms）；代价是排队，c=20 的 `queue` 均值 422ms/最大 818ms，已正确计入 `timings.queue`/`total`；p95 1112ms 仍远低于 inline。队列满时 429 快速拒绝且健康保持 p95 4.4ms。
3. **查询缓存按预期工作**：`pool-cacheon` measured 命中率 100%、83 请求仅 1 次底层编码（cacheoff 83 次），`query_embedding` 5.4–5.7ms → 0.09–0.11ms；miss 臂 0% 命中、query_embedding 5.5–5.9ms、平均延迟 +13–20ms、QPS -7%；真实 bge 下冷 24.8ms/命中 0.12ms/未命中 54.1ms，真实 miss c=5 相对 warm c=5 平均延迟 +28.6ms、QPS -11.6%（LLM 不变，差异来自 Embedding）。在 LLM 主导的固定 0.12s 模拟条件下，缓存对 QPS 的贡献为 +7%–+14%，主要价值在查询向量阶段与减少模型调用。
4. **全部 451 项自检通过**：414 worker + 37 global，0 失败；379 次请求仅 2 次预期 429；答案/claims/citations/token/模型/15 个计时键/trace 一致性/缓存命中/池计数/健康/SSE 顺序与不泄漏/真实模型加载与内存均通过；无端口/进程/临时数据残留。
5. **真实 Embedding 冷启动由模型加载主导**（13.1–13.8s，占应用冷启动约 97%），峰值内存 648.5–648.7MB（fake 3.4×），真实 warm c=5 QPS 15.39、miss c=5 QPS 13.61。真实 LLM 性能未测，需在授权/预算下单独进行。
6. **建议**：保持 `pool` + 缓存开启为默认；以 `queue`/`queue_ms_max`/`client−server` 联合观测排队（当前 `total` 不含第二次 trace 写入，可考虑单次写入或把第二次写入计入 `total`，以减小残差与写放大）；默认容量 36 在 c=20 未触发 429，若预期更高并发需结合服务时间调大 `queue_limit` 或缩短 `queue_timeout` 策略；真实部署前应在隔离机器、真实 DeepSeek、真实 Embedding、更长时长/更多样本下复测；cross-encoder 与 reranker 并发（`rerank_wait` 非 0 场景）未覆盖。
7. **适用边界**：以上结论仅适用于本报告配置（4 worker、queue 32、timeout 5s、embedding_max=2、linear rerank、6 文档/7 chunks、单机单进程、模拟 LLM、共享机器）；不构成真实 API 性能承诺。

## 8. 数据索引与追溯

| 文件 | 内容 / 追溯用途 |
|---|---|
| `E:\LearningForOffer\projects\evidence-lab\evals\results\task06\loadtest\summary.json` | 全部 arm/level 的汇总行（`results`）、arm 级元数据（`arms`）、表（`tables`）、机器负载（`machine_load`）、验证（`verification`）、运行日志（`run`）；本报告表格均由此汇总。 |
| `E:\LearningForOffer\projects\evidence-lab\evals\results\task06\loadtest\per_request.jsonl` | 379 条逐请求/逐流原始行：状态、延迟、15 个阶段耗时、token、cache_hit/coalesced、trace 校验、SSE 事件校验等；`workers/pool-queuefull.json` 与 SSE 原始事件在 `workers/*.json`。 |
| `E:\LearningForOffer\projects\evidence-lab\evals\results\task06\loadtest\per_request.csv` | 与 JSONL 等价的扁平 CSV（列含各阶段 `*_ms`、`client_minus_server_ms`、`level_index` 等）。 |
| `E:\LearningForOffer\projects\evidence-lab\evals\results\task06\loadtest\health_probes.jsonl` | 全部 853 条健康探针：arm/worker、并发级别、phase（baseline/during_load/during_stream）、时间偏移、延迟、状态。 |
| `E:\LearningForOffer\projects\evidence-lab\evals\results\task06\loadtest\machine_load.json` | 12 次共享机器采样（运行前、每个 arm 结束后、运行后）：可用内存、系统总 CPU%、CPU 增量最大的 8 个进程。 |
| `E:\LearningForOffer\projects\evidence-lab\evals\results\task06\loadtest\environment.json` | 平台、CPU、内存、Python/包版本、git revision、环境变量白名单、模拟边界。 |
| `E:\LearningForOffer\projects\evidence-lab\evals\results\task06\loadtest\plan.json`、`E:\LearningForOffer\projects\evidence-lab\evals\results\task06\loadtest\commands.txt` | 固定 plan 与复现命令；`workers/<id>.config.json` 为每个 worker 的完整配置，`workers/<id>.log` 为 worker 日志。 |
| `E:\LearningForOffer\projects\evidence-lab\evals\results\task06\loadtest\workers/<id>.json` | 单 arm 原始结果：冷/预热/逐请求、按级别 wall/CPU/健康探针、缓存与池前后快照、SSE 完整事件、worker 自检清单、seed/导入耗时、真实模型信息。 |
| `evals/results/task06/repeat-coalesce/` | coalesce 臂在 16:25 空闲窗口的单独复跑（1 worker；`--only coalesce`）；用于旁证 canonical 窗口中 coalesce 的一次性尖峰。 |

主要追溯映射：§4.1 ← `summary.json` 的 `tables.warm`；§4.2 ← `results[].health` 与 `health_probes.jsonl`；§4.3 ← `tables.miss`/`results[].cold`/`warmup`；§4.4 ← `results[].stages`（列 `c1` 为 `inline-cacheoff-c20` 等，完整值见 `results`）；§4.5 ← `workers/pool-queuefull.json`、`workers/pool-cacheon-coalesce.json` 与 `per_request.jsonl`；§4.6 ← `workers/pool-cacheon-sse.json` 的 `sse.streams`；§4.7 ← `tables.real_embedding` 与 `workers/real-*.json`；§4.8 ← `results[].process`/`workers/*.json` 的 `process`；§1.2 ← `machine_load.json`；§3.4 ← `summary.verification` 与各 worker `verification.checks`。
