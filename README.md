# EvidenceLab

EvidenceLab 是面向技术文档的“证据优先 RAG 工作台”。目标不是提供一个普通文档聊天页，而是让每条回答都能回答三个问题：

1. 回答了哪些 Claim？
2. 每个 Claim 由哪些真实 Chunk 支撑？
3. 换一套 Chunk 或检索策略后，效果是否真的提升？

## 第一次使用

[快速体验与评测指南](QUICKSTART.md) · [演示文档](data/corpus/demo.md)

以下命令使用 Windows PowerShell 和 Python 3.11（实测 3.11.9）。已下载源码时直接在仓库根目录从创建虚拟环境开始。首次安装和下载 BAAI/bge-small-zh-v1.5 需要联网。

```powershell
git clone https://github.com/Dor1ng/evidence-lab.git
cd evidence-lab
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

### 先验证本地检索

导入和检索无需大模型密钥。在同一终端运行以下命令，默认写入本地的 `default` 知识库。

```powershell
.\venv\Scripts\python.exe -m app.cli ingest .\data\corpus\demo.md
.\venv\Scripts\python.exe -m app.cli retrieve "EvidenceLab 如何保证回答可追溯？"
```

成功时两条命令都会输出 JSON。检索结果中应能找到来自 demo.md 的片段，例如引用校验或 RetrievalTrace 的说明。若模型下载失败，检查网络和模型缓存后重试导入。

### 再体验带引用的问答

在本地 `.env` 中将 `EVIDENCELAB_LLM_API_KEY` 的占位值换为自己的 DeepSeek 密钥。生成答案会向模型服务发送问题和相关片段，可能产生费用。请使用示例资料，勿提交密钥。

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

保持终端运行，打开 [工作台](http://127.0.0.1:8000/)，选择 `default`，输入“EvidenceLab 如何保证回答可追溯？”。查看回答中的引用并对照原文，再查看 Trace 中的检索过程。也可以在页面导入自己的 Markdown 文件。修改配置后按 Ctrl+C 停止服务再启动。

## 当前状态

EvidenceLab v1 已把回答从 Chunk 级引用推进到 Claim 级证据映射，并在
Week 6 完成候选池、重排权重和回答上下文大小的固定配置重复实验。

- Markdown/TXT 导入、标题感知分块、SQLite 元数据和 Chroma 向量持久化
- FastAPI 提供健康检查、文件导入、向量检索、带引用回答和 Trace 查询
- V1 评测选定策略为 `pool=20 / linear 0.5+0.5 / top_k=5 / context_k=5`
- 向量候选之外增加 SQLite 词法召回，再合并候选并统一重排
- DeepSeek 返回结构化 `claims`，每条 Claim 带真实 Chunk 引用
- 确定性证据检查器校验引用 ID、Chunk、字符范围和拒答边界
- 线性重排与 RRF 策略可配置，Trace 保留完整候选池和重排诊断
- 超时、重试、token usage 和可配置成本估算
- 拒绝无证据回答和无法映射的伪造引用
- 单页 Web UI 展示答案、Claim、引用和 Trace
- 多知识库切换、本地目录导入和当前知识库文档/Chunk 预览
- 50 题 V1 回归集覆盖 single_fact、cross_chunk、constrained、conflict、unanswerable
- 50 题固定拆分为 35 题开发集与 15 题冻结测试集

## 预期链路

```text
Markdown/TXT
    -> Loader
    -> Heading-aware Chunker
    -> SQLite metadata + Chroma embeddings
    -> Vector candidates + metadata lexical candidates
    -> Rank merge + linear rerank
    -> DeepSeek answer
    -> Chunk-level citations + RetrievalTrace
    -> Regression evaluation
```

## V1 默认检索策略

Week 6 在固定语料、50 题回归集和重复运行下选定以下策略：

| 参数 | V1 选定值 | 说明 |
|---|---:|---|
| `candidate_pool_size` | 20 | 进入重排前的原始候选数 |
| `rerank_mode` | `linear` | 向量分与词法分加权融合 |
| `rerank_vector_weight` | 0.5 | 向量检索分数权重 |
| `rerank_lexical_weight` | 0.5 | 词法匹配分数权重 |
| `lexical_heading_weight` | 0.2 | 词法候选中的标题权重 |
| `source_diversity_penalty` | 0.05 | 同一来源重复占位的惩罚 |
| `context_dedup_enabled` | true | 去除完全重复的上下文 |
| `top_k` | 5 | 检索接口返回的命中数 |
| `context_k` | 5 | 进入回答上下文的命中数 |

- 35 题开发集上，旧向量基线 Recall@5 为 `16/36`；最终混合召回、
  来源多样性和上下文去重配置为 `31/36 (86.1%)`。
- 以上是开发集结果；15 题最终测试集尚未用于调参。
- 如果成本和延迟成为约束，`context_k=3` 是保守回退；策略值均可通过
  `EVIDENCELAB_*` 环境变量覆盖，实际配置以每次运行写入的 Trace 为准。

## 接口

- `GET /`（单页 Web UI）
- `GET /api/v1/health`
- `GET /api/v1/knowledge-bases`（知识库列表与计数）
- `GET /api/v1/knowledge-bases/{collection}/preview`（当前知识库预览）
- `POST /api/v1/ingest`（multipart 文件上传）
- `POST /api/v1/retrieve`
- `POST /api/v1/answer`
- `GET /api/v1/traces/{trace_id}`

`POST /api/v1/ingest` 接收 `file` 和可选 `collection` 表单字段。

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/ingest `
  -F "file=@.\data\corpus\demo.md" `
  -F "collection=default"
```

## 多知识库

知识库由 Chroma collection 隔离。打开 Web UI 后，可以在“当前知识库”
下拉框切换；提问、检索和预览都只使用当前选中的 collection。

“选择目录并导入”会用浏览器目录选择器读取本地文件夹，只上传其中
`.md`、`.markdown`、`.txt`、`.pdf`、`.docx` 文件，并保留文件夹内的相对路径。知识库名称
可填写 3-63 个 ASCII 字母、数字、下划线或连字符；留空时会根据目录名
自动生成，首尾必须是字母或数字。再次使用同名知识库会把新文档追加进去，
重复文档会跳过。

建议先用 UTF-8 编码的 Markdown 或 TXT 验证流程。PDF 请使用含可提取文本的文档。文档更新、版本切换与回滚见[知识库管理说明](docs/collection-lifecycle-and-runtime.md)。

命令行也可以直接使用 `--collection`：

```powershell
.\venv\Scripts\python.exe -m app.cli ingest .\data\corpus\demo.md --collection project-docs
.\venv\Scripts\python.exe -m app.cli answer "EvidenceLab 如何保证回答可追溯？" --collection project-docs
```

## 端到端演示

启动本地服务后打开 `http://127.0.0.1:8000/`，可以在单页 UI 里提问并查看 Claim、引用和 Trace：

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

下面的命令会启动一个使用临时数据目录的本地服务，依次执行健康检查、文件导入、幂等导入、检索、真实 DeepSeek 回答，并验证 RetrievalTrace 已写入 SQLite：

```powershell
.\venv\Scripts\python.exe scripts\demo_e2e.py
```

默认使用 `data/corpus/demo.md`。重复运行不会复用或污染现有数据库。

## 测试分级

在仓库根目录用 PowerShell 运行。默认 pytest 仍收集全部测试，真实 NLI 需要显式开启。日常按改动范围选用以下命令，不需要把三个分组和完整回归重复跑一遍。

```powershell
$py = '.\venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'

# 快速层。纯逻辑、模拟模型、解析、评测指标与配置
& $py -m pytest -m "not integration and not slow"

# 集成层。SQLite、Chroma、API、SSE、本地进程、并发和文件格式
& $py -m pytest -m integration

# 专项慢测。小规模合成基准和本地 NLI，需已缓存模型
$env:EVIDENCELAB_RUN_SLOW = '1'
& $py -m pytest -m slow -rs

# 阶段验收。包含以上各层，查看跳过原因与最慢用例
& $py -m pytest --strict-markers -rs --durations=10
```

只改一个模块时还可直接指定文件，例如 `& $py -m pytest tests/test_query.py`。快速层不替代故障回归，修改知识库或并发时应跑相关集成测试。SSE 集成测试需要本机回环连接。若覆盖本地模型，确认没有因缓存缺失而跳过。大规模压测和付费模型实验单独运行，不包含在 pytest 中。

新增测试先查已有断言。相同流程的不同输入用带可读 ID 的参数化用例。单一层级的模块可设置 `pytestmark = pytest.mark.integration`，混合模块按函数用 `@pytest.mark.integration` 或 `@pytest.mark.slow`，未标记者进入快速层。两个标记互斥。复用 `tests/support.py` 的无状态替身、临时配置和 `tests/document_samples.py` 的样本文档，避免跨用例共享可变数据库或直接导入其他测试模块。

## 开发命令

```powershell
.\venv\Scripts\python.exe -m pytest
.\venv\Scripts\python.exe evals\run_eval.py --split dev --retrieval-only
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload
.\venv\Scripts\python.exe -m app.cli ingest .\data\corpus\demo.md
.\venv\Scripts\python.exe -m app.cli retrieve "EvidenceLab 如何保证回答可追溯？"
.\venv\Scripts\python.exe -m app.cli answer "EvidenceLab 如何保证回答可追溯？"
```

`answer` 需要先在项目根目录配置 `.env`，至少设置：

```dotenv
EVIDENCELAB_LLM_API_KEY=your-key
```

成本和重试参数见 `.env.example`。默认成本单位为人民币元/百万 token，
仅用于估算，实际账单以服务商为准。

## 目录

```text
app/
  config.py       # 环境配置
  llm.py          # DeepSeek 客户端
  retrieval.py    # 向量检索与 Trace
  answer.py       # 带引用回答与引用校验
  evidence.py     # 确定性 Claim 证据检查器
  ingestion.py    # 导入、分块、embedding 与持久化编排
  main.py         # FastAPI 入口与静态页挂载
  models.py       # API 与领域数据类型
  static/         # 单页 Web UI
data/
  corpus/         # 本地语料
  chroma/         # 运行时向量库，不提交
  evidence_lab.db # 运行时 SQLite，不提交
docs/
  architecture.md
  claim-contract.md
  product-requirements.md
  retrieval-design.md
  evaluation-guide.md
  experiment-contract.md
  operations-runbook.md
evals/            # 50 题评测集、baseline 与失败诊断
scripts/
  demo_e2e.py     # 真实 HTTP 端到端验收
tests/
```
