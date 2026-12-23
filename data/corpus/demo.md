# EvidenceLab 演示说明

## 回答链路

EvidenceLab 会把导入文档切分为稳定 Chunk。查询时，系统先执行向量检索，再将选中的证据交给 DeepSeek。模型只能依据证据生成回答。

## 可追溯性

每条事实性回答必须返回真实 Chunk 引用。系统会校验引用是否能在已存储的 Chunk 中找到；无法映射的引用会被拒绝。完整检索和回答过程会以 RetrievalTrace 写入 SQLite，因此可以追踪候选证据、最终证据、回答、引用、耗时和 token 用量。

## 运行边界

当前版本只支持 Markdown 和 TXT。CLI 和服务端 API 共用同一套导入和检索链路。
