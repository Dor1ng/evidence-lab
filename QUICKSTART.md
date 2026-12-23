# EvidenceLab 使用指南

## 快速体验

在仓库根目录执行以下 PowerShell 命令。首次检索需要下载嵌入模型，生成答案需在本地 `.env` 中填写 `EVIDENCELAB_LLM_API_KEY`，模型调用可能产生费用。

```powershell
python -m venv venv
./venv/Scripts/python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
./venv/Scripts/python.exe -m uvicorn app.main:app --port 8000
```

打开 http://127.0.0.1:8000 ，导入技术文档并提问。点击回答引用定位原文，通过 Trace 检查候选片段和排序得分。

## 检索与评测

- [知识库与运行机制](docs/collection-lifecycle-and-runtime.md) 介绍版本切换、回滚、并发限制与 SSE。前端展示问答进度，只渲染校验后的答案。
- [FTS5 性能对照](evals/reports/task04-bm25-performance.md) 中，10 万合成片段、模拟向量编码条件下，检索耗时中位数从 42.57 秒降至 2.41 秒。该指标仅衡量本机检索。
- 使用 `python -m scripts.run_bilingual` 可启动双语策略。对同一组 10 题，[优化前](evals/reports/evidence-audit/online11.json)与[优化后](evals/reports/evidence-audit/online12.json)各运行三轮，每轮严格通过数从 6 题增至 9 题。失败样例参与了词表设计，结果只用于同题回归。
- [评测集与复现说明](evals/README.md) · [重排与证据门控](docs/rerank-and-gate.md)
