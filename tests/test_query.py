import pytest

from app.query import expand_query, lexical_score, query_terms


def test_expand_query_adds_bilingual_retrieval_terms() -> None:
    query = "在 Week 4 内，检索和回答 Trace 是否允许被后续答案覆盖更新？"

    expanded = expand_query(query)

    assert expanded.startswith(query)
    assert "retrieval" in expanded
    assert "answer" in expanded
    assert "tracking" in expanded
    assert "append-only" in expanded


@pytest.mark.parametrize(
    "query,terms",
    [
        (
            "重复导入相同来源和内容时会不会生成额外 Chunk？",
            ["duplicate", "idempotent", "source", "additional"],
        ),
        (
            "从 Markdown/TXT 输入到带引用回答，EvidenceLab 的主链路依次经过哪些主要阶段？",
            ["data flow", "pipeline", "loader", "normalize"],
        ),
    ],
    ids=["chunk-idempotency", "end-to-end-pipeline"],
)
def test_expand_query_adds_expected_terms(query: str, terms: list[str]) -> None:
    expanded = expand_query(query)
    for term in terms:
        assert term in expanded


def test_expand_query_adds_append_only_and_refusal_terms() -> None:
    append_only = expand_query(
        "Week 4 的 Trace 是否允许原地覆盖？"
    )
    refusal = expand_query(
        "向量检索没有命中结果时，需要调用 DeepSeek 生成拒答吗？"
    )

    assert "append-only" in append_only
    assert "invariant" in append_only
    assert "refusal" in refusal
    assert "insufficient" in refusal
    assert "hit" in refusal


def test_expand_query_leaves_unknown_query_unchanged() -> None:
    query = "Chroma 的版本号是多少？"

    assert expand_query(query) == query


def test_expand_query_uses_general_terms_not_full_question_templates() -> None:
    first = expand_query("检索结果为什么没有进入上下文？")
    second = expand_query("重排后如何选择上下文？")

    assert "retrieval" in first
    assert "context" in first
    assert "rerank" in second
    assert "context" in second
    assert first != second


def test_query_terms_support_english_and_chinese() -> None:
    terms = query_terms("Retrieval and 检索 Trace")

    assert "retrieval" in terms
    assert "trace" in terms
    assert "检索" in terms
    assert "检索" in terms


def test_lexical_score_rewards_matching_candidate() -> None:
    query = expand_query("检索和回答 Trace 是否只追加？")
    matching = "Retrieval and answer traces are append-only."
    unrelated = "The local corpus contains Markdown files."

    assert lexical_score(query, matching) > lexical_score(query, unrelated)
