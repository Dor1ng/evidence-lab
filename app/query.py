"""Query normalization and lexical matching for technical documents."""

from __future__ import annotations

import re


# Each entry is a general technical concept, not a full benchmark question.
# The trigger may be Chinese or English; the expansion adds useful vocabulary
# for the embedding and lexical retrievers without changing the user query.
_TECHNICAL_GLOSSARY = (
    ("检索", "retrieval search"),
    ("召回", "recall candidate"),
    ("重排", "rerank ranking"),
    ("融合", "fusion hybrid"),
    ("候选", "candidate pool"),
    ("分块", "chunk chunking"),
    ("上下文", "context"),
    ("回答", "answer response"),
    ("引用", "citation reference"),
    ("证据", "evidence"),
    ("冲突", "conflict contradictory"),
    ("拒答", "refusal insufficient evidence"),
    ("导入", "ingest import"),
    ("文档", "document"),
    ("内容", "content"),
    ("来源", "source"),
    ("追踪", "trace tracking"),
    ("轨迹", "trace tracking"),
    ("Trace", "trace tracking"),
    ("证据不足", "insufficient evidence"),
    ("证据验证", "evidence verification"),
    ("无法映射", "cannot be mapped invalid"),
    ("重复导入", "duplicate import idempotent"),
    ("覆盖更新", "overwrite update append-only"),
    ("额外 Chunk", "additional chunks extra chunks"),
    ("导入文档", "cli ingest import document"),
    ("文档聊天", "document chat"),
    ("实验台", "experiment console"),
    ("重试", "retry"),
    ("超时", "timeout"),
    ("幂等", "idempotent"),
    ("元数据", "metadata"),
    ("向量", "vector embedding"),
    ("嵌入", "embedding"),
    ("工具调用", "tool calling function calling"),
    ("评测", "evaluation benchmark"),
    ("延迟", "latency"),
    ("成本", "cost token"),
    ("温度", "temperature"),
    ("失败", "failure error"),
    ("默认", "default"),
    ("策略", "strategy policy"),
    ("页面", "browser interface page"),
    ("展示", "show display"),
    ("信息", "information"),
    ("指标", "metric"),
    ("存储", "storage"),
    ("用户", "user"),
    ("主链路", "pipeline data flow loader normalize store"),
    ("链路", "pipeline data flow"),
    ("原地覆盖", "append-only overwrite invariant"),
    ("覆盖", "overwrite"),
    ("追加", "append-only"),
    ("更新", "update"),
    ("命中", "hit results"),
    ("Claim", "claim claim-level"),
    ("Chunk", "chunk chunks"),
    ("Agent", "agent"),
    ("RAG", "retrieval augmented generation"),
    ("API", "api endpoint"),
)

_TERM_PATTERN = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_-]*|[\u4e00-\u9fff]+"
)


def expansion_terms(query: str) -> tuple[str, ...]:
    """Return de-duplicated glossary terms relevant to one query."""
    normalized = query.strip()
    if not normalized:
        return ()

    folded = normalized.casefold()
    additions: list[str] = []
    for trigger, expansion in _TECHNICAL_GLOSSARY:
        if trigger.casefold() not in folded:
            continue
        for term in expansion.split():
            if term.casefold() not in folded and term not in additions:
                additions.append(term)
    return tuple(additions)


def expand_query(query: str) -> str:
    """Append general bilingual technical terms to improve retrieval."""
    normalized = query.strip()
    additions = expansion_terms(normalized)
    if not additions:
        return normalized
    return f"{normalized}\nQuery expansion: {' '.join(additions)}"


def lexical_query(query: str) -> str:
    """Return the original query plus expansion terms without trace labels."""
    normalized = query.strip()
    additions = expansion_terms(normalized)
    if not additions:
        return normalized
    return f"{normalized} {' '.join(additions)}"


def query_terms(text: str) -> set[str]:
    """Tokenize English words and Chinese character n-grams."""
    terms: set[str] = set()
    for match in _TERM_PATTERN.finditer(text.casefold()):
        token = match.group(0)
        if token.isascii():
            terms.add(token)
            if len(token) > 4 and token.endswith("ies"):
                terms.add(token[:-3] + "y")
            if len(token) > 4 and token.endswith("s"):
                terms.add(token[:-1])
            continue

        terms.add(token)
        for size in (2, 3):
            terms.update(
                token[index : index + size]
                for index in range(len(token) - size + 1)
            )
    return terms


# One vote per concept, even when several aliases occur in a passage.
_CONCEPTS = (
    ("索引", "index"),
    ("重建", "rebuild", "reindex"),
    ("偏移", "字符范围", "offset"),
    ("引文", "引用", "quote", "citation"),
    ("源文件", "源文档", "来源", "source"),
    ("字符", "character"),
    ("重叠", "相邻块", "滑窗", "overlap"),
    ("分块", "块大小", "切块", "chunk"),
    ("图片", "图像", "image"),
    ("多模态", "multimodal"),
    ("检索", "retrieval", "search"),
    ("排障", "故障", "failure", "troubleshooting"),
    ("本地", "local"),
    ("健康检查", "health"),
    ("监听", "端口", "address", "port"),
    ("运行时", "runtime"),
    ("兼容", "compatibility", "compatible"),
    ("校验", "验证", "validation", "verification"),
    ("评分", "判分", "scoring", "score"),
    ("通过", "pass", "passes"),
    ("冲突", "conflict", "conflicting", "incompatible"),
    ("追踪", "轨迹", "trace"),
    ("延迟", "耗时", "latency"),
    ("超时", "timeout"),
    ("温度", "temperature"),
    ("备份", "backup"),
    ("权限", "permission", "authorization"),
    ("加密", "encryption"),
    ("缓存", "cache"),
    ("删除", "delete", "deletion"),
)


def query_concepts(query: str) -> tuple[tuple[str, ...], ...]:
    """Expand Chinese technical terms only, without altering dense inputs."""
    return tuple(
        group for group in _CONCEPTS
        if any(not term.isascii() and term in query for term in group)
    )


def concept_score(groups: tuple[tuple[str, ...], ...], text: str) -> float:
    if not groups:
        return 0.0
    tokens = query_terms(text)
    return sum(
        any(term in tokens if term.isascii() else term in text for term in group)
        for group in groups
    ) / len(groups)


def lexical_score(query: str, text: str) -> float:
    """Return query-term coverage for one candidate document."""
    query_tokens = query_terms(query)
    if not query_tokens:
        return 0.0
    document_tokens = query_terms(text)
    matched = query_tokens & document_tokens
    coverage = len(matched) / len(query_tokens)

    ascii_tokens = {token for token in query_tokens if token.isascii()}
    cjk_tokens = query_tokens - ascii_tokens
    language_scores = [
        len(ascii_tokens & document_tokens) / len(ascii_tokens)
        if ascii_tokens
        else 0.0,
        len(cjk_tokens & document_tokens) / len(cjk_tokens)
        if cjk_tokens
        else 0.0,
    ]
    # Mixed-language queries should not be penalized because only one side of
    # the glossary appears in a bilingual source.
    return 0.7 * max(language_scores) + 0.3 * coverage
