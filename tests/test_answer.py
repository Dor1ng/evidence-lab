import json
from pathlib import Path

import pytest

from app.answer import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    SYSTEM_PROMPT,
    AnswerService,
    _parse_model_payload,
)
from app.config import Settings
from app.evidence import ClaimEvidenceChecker
from app.llm import LLMCompletion
from app.metadata_store import MetadataStore
from app.models import Chunk, Document, RetrievalHit, RetrievalTrace
from app.retrieval import RetrievalService
from app.vector_store import VectorStore
from tests.support import QueryEmbedder


class FakeLLM:
    model_name = "fake-deepseek"

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[tuple[str, str]] = []

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCompletion:
        self.calls.append((system_prompt, user_prompt))
        return LLMCompletion(
            content=self.content,
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "metadata.db",
        chroma_path=tmp_path / "data" / "chroma",
        corpus_path=tmp_path / "data" / "corpus",
        top_k=5,
        context_k=3,
    )


def make_answer_service(
    tmp_path: Path,
    *,
    content: str,
    with_evidence: bool = True,
) -> tuple[AnswerService, MetadataStore, FakeLLM]:
    settings = make_settings(tmp_path)
    metadata_store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path)
    llm = FakeLLM(content)

    if with_evidence:
        text = "EvidenceLab 使用真实 Chunk 作为引用。"
        chunk = Chunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            ordinal=0,
            text=text,
            heading_path=["引用"],
            start_char=0,
            end_char=len(text),
            sha256="a" * 64,
            character_count=len(text),
        )
        document = Document(
            document_id="doc-1",
            source="guide.md",
            sha256="b" * 64,
            mime_type="text/markdown",
            title="指南",
            char_count=len(text),
            chunk_count=1,
        )
        metadata_store.save_document_and_chunks(document, [chunk])
        vector_store.upsert_chunks(
            document,
            [chunk],
            [[1.0, 0.0, 0.0]],
        )

    retrieval_service = RetrievalService(
        settings=settings,
        embedder=QueryEmbedder(),
        metadata_store=metadata_store,
        vector_store=vector_store,
    )
    return (
        AnswerService(
            settings=settings,
            retrieval_service=retrieval_service,
            metadata_store=metadata_store,
            llm_client=llm,
        ),
        metadata_store,
        llm,
    )


@pytest.mark.integration
def test_answer_returns_valid_citations_and_full_trace(
    tmp_path: Path,
) -> None:
    content = json.dumps(
        {
            "answer": "EvidenceLab 使用真实 Chunk 作为引用。[C1]",
            "claims": [
                {
                    "text": "EvidenceLab 使用真实 Chunk 作为引用。",
                    "citation_ids": ["C1"],
                }
            ],
        },
        ensure_ascii=False,
    )
    service, metadata_store, llm = make_answer_service(
        tmp_path,
        content=content,
    )

    response = service.answer("EvidenceLab 如何引用？")

    assert response.answer.endswith("[C1]")
    assert response.model == "fake-deepseek"
    assert response.token_usage.prompt_tokens == 100
    assert response.token_usage.completion_tokens == 20
    assert response.token_usage.total_tokens == 120
    assert response.token_usage.estimated_cost > 0
    assert len(response.citations) == 1
    assert response.citations[0].citation_id == "C1"
    assert response.citations[0].chunk_id == "chunk-1"
    assert response.citations[0].source == "guide.md"
    assert len(response.claims) == 1
    assert response.claims[0].support_status == "supported"
    assert response.claims[0].evidence[0].citation_id == "C1"
    assert response.claims[0].evidence[0].chunk_id == "chunk-1"
    assert response.claims[0].evidence[0].quote == (
        "EvidenceLab 使用真实 Chunk 作为引用。"
    )
    assert response.claims[0].evidence[0].start_char == 0
    assert response.claims[0].evidence[0].end_char == len(
        response.claims[0].evidence[0].quote
    )
    assert "[C1]" in llm.calls[0][1]

    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert trace.answer_id == response.answer_id
    assert trace.answer == response.answer
    assert trace.citations == response.citations
    assert trace.claims == response.claims
    assert trace.token_usage == response.token_usage
    assert metadata_store.count_traces() == 1


@pytest.mark.integration
def test_answer_without_evidence_skips_llm(tmp_path: Path) -> None:
    service, metadata_store, llm = make_answer_service(
        tmp_path,
        content="should not be called",
        with_evidence=False,
    )

    response = service.answer("没有资料的问题")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.citations == []
    assert llm.calls == []
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert "insufficient_evidence" in trace.errors


@pytest.mark.integration
def test_answer_rejects_invalid_citation(tmp_path: Path) -> None:
    service, metadata_store, _ = make_answer_service(
        tmp_path,
        content=(
            '{"answer": "伪造引用 [C9]", '
            '"claims": [{"text": "伪造引用", "citation_ids": ["C9"]}]}'
        ),
    )

    response = service.answer("测试非法引用")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.citations == []
    assert response.claims == []
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert "invalid_citations:C9" in trace.errors
    assert trace.claims[0].support_status == "unsupported"


@pytest.mark.integration
def test_answer_rejects_unsupported_claim(tmp_path: Path) -> None:
    service, metadata_store, _ = make_answer_service(
        tmp_path,
        content=(
            '{"answer": "没有引用的断言。", '
            '"claims": [{"text": "没有引用的断言", "citation_ids": []}]}'
        ),
    )

    response = service.answer("测试未支持 Claim")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.claims == []
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert "unsupported_claim:claim_1" in trace.errors


@pytest.mark.integration
def test_answer_rejects_empty_claims_for_non_refusal(
    tmp_path: Path,
) -> None:
    service, metadata_store, _ = make_answer_service(
        tmp_path,
        content='{"answer": "缺少结构化 Claim。", "claims": []}',
    )

    response = service.answer("测试空 Claim")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.claims == []
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert "missing_claims" in trace.errors
    assert "missing_citations" in trace.errors


@pytest.mark.integration
def test_answer_rejects_missing_answer_marker(tmp_path: Path) -> None:
    service, metadata_store, _ = make_answer_service(
        tmp_path,
        content=(
            '{"answer": "有 Claim 但正文漏了引用标记。", '
            '"claims": [{"text": "有 Claim 但正文漏了引用标记。", '
            '"citation_ids": ["C1"]}]}'
        ),
    )

    response = service.answer("测试正文漏引用标记")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.citations == []
    assert response.claims == []
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert "missing_citations" in trace.errors
    assert trace.claims[0].support_status == "supported"
    assert trace.claims[0].evidence[0].citation_id == "C1"


@pytest.mark.integration
def test_answer_rejects_tampered_chunk_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, metadata_store, _ = make_answer_service(
        tmp_path,
        content=(
            '{"answer": "EvidenceLab 使用真实 Chunk 作为引用。[C1]", '
            '"claims": [{"text": "EvidenceLab 使用真实 Chunk 作为引用。", '
            '"citation_ids": ["C1"]}]}'
        ),
    )
    stored = metadata_store.get_chunk("chunk-1")
    assert stored is not None
    broken = stored.model_copy(
        update={
            "text": stored.text[:-1],
        }
    )
    monkeypatch.setattr(
        metadata_store,
        "get_chunk",
        lambda chunk_id: broken if chunk_id == "chunk-1" else None,
    )
    service.evidence_checker = ClaimEvidenceChecker(
        chunk_lookup=metadata_store.get_chunk
    )

    response = service.answer("测试损坏的 Chunk 偏移")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.citations == []
    assert response.claims == []
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert "chunk_mismatch:chunk-1" in trace.errors
    assert "unsupported_claim:claim_1" in trace.errors
    assert trace.claims[0].support_status == "unsupported"


@pytest.mark.integration
def test_answer_accepts_model_refusal_without_claims(
    tmp_path: Path,
) -> None:
    service, metadata_store, _ = make_answer_service(
        tmp_path,
        content=json.dumps(
            {
                "answer": INSUFFICIENT_EVIDENCE_ANSWER,
                "claims": [],
            },
            ensure_ascii=False,
        ),
    )

    response = service.answer("模型认为证据不足")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.citations == []
    assert response.claims == []
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert trace.claims == []
    assert trace.errors == []


@pytest.mark.integration
def test_answer_accepts_legacy_single_citation_payload(
    tmp_path: Path,
) -> None:
    service, _, _ = make_answer_service(
        tmp_path,
        content='{"answer": "兼容旧格式 [C1]", "citations": ["C1"]}',
    )

    response = service.answer("测试旧格式")

    assert response.answer.endswith("[C1]")
    assert len(response.claims) == 1
    assert response.claims[0].evidence[0].citation_id == "C1"


@pytest.mark.integration
def test_answer_rejects_non_json_model_output(tmp_path: Path) -> None:
    service, metadata_store, _ = make_answer_service(
        tmp_path,
        content="这不是 JSON",
    )

    response = service.answer("测试解析失败")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert any(
        error.startswith("invalid_model_response:")
        for error in trace.errors
    )


# --- Day 2: prompt and parser acceptance -----------------------------------


def test_system_prompt_requests_claims_and_citation_ids() -> None:
    assert '"claims"' in SYSTEM_PROMPT
    assert '"citation_ids"' in SYSTEM_PROMPT
    assert "不能编造" in SYSTEM_PROMPT
    assert INSUFFICIENT_EVIDENCE_ANSWER in SYSTEM_PROMPT


@pytest.mark.integration
def test_user_prompt_numbers_evidence_blocks_in_order(
    tmp_path: Path,
) -> None:
    service, _, _ = make_answer_service(
        tmp_path,
        content="unused",
    )
    first = Chunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        ordinal=0,
        text="第一段证据。",
        heading_path=["一"],
        start_char=0,
        end_char=6,
        sha256="a" * 64,
        character_count=6,
    )
    second = Chunk(
        chunk_id="chunk-2",
        document_id="doc-2",
        ordinal=0,
        text="第二段证据。",
        heading_path=["二"],
        start_char=0,
        end_char=6,
        sha256="b" * 64,
        character_count=6,
    )
    trace = RetrievalTrace(
        trace_id="trace-1",
        query="证据是什么？",
        selected_hits=[
            RetrievalHit(
                chunk=first,
                score=1.0,
                rank=1,
                metadata={"source": "first.md"},
            ),
            RetrievalHit(
                chunk=second,
                score=0.9,
                rank=2,
                metadata={"source": "second.md"},
            ),
        ],
    )

    prompt = service._build_user_prompt(trace)

    assert "[C1] source=first.md" in prompt
    assert "[C2] source=second.md" in prompt
    assert "heading=一" in prompt
    assert "char_range=[0, 6)" in prompt
    assert prompt.index("[C1]") < prompt.index("[C2]")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("这不是 JSON", "not valid JSON"),
        ("[]", "must be a JSON object"),
        ('{"claims": []}', "no non-empty answer"),
        ('{"answer": "   ", "claims": []}', "no non-empty answer"),
        ('{"answer": "有效", "claims": {}}', "claims must be a list"),
        (
            '{"answer": "有效", "claims": ["不是对象"]}',
            "must be a JSON object",
        ),
        (
            '{"answer": "有效", "claims": [{"text": " ", "citation_ids": ["C1"]}]}',
            "no non-empty text",
        ),
        (
            '{"answer": "有效", "claims": [{"text": "断言", "citation_ids": "C1"}]}',
            "citation_ids must be a string list",
        ),
        (
            '{"answer": "有效", "claims": [{"text": "断言", "citation_ids": [1]}]}',
            "citation_ids must be a string list",
        ),
        ('{"answer": "有效"}', "needs claims or a citations list"),
        (
            '{"answer": "有效", "citations": "C1"}',
            "needs claims or a citations list",
        ),
    ],
)
def test_parse_model_payload_rejects_invalid_shapes(
    content: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _parse_model_payload(content)


def test_parse_model_payload_strips_code_fence() -> None:
    content = (
        "```json\n"
        '{"answer": "带围栏 [C1]", '
        '"claims": [{"text": "带围栏", "citation_ids": ["C1"]}]}\n'
        "```"
    )

    answer, claims = _parse_model_payload(content)

    assert answer == "带围栏 [C1]"
    assert claims[0].citation_ids == ("C1",)


def test_parse_model_payload_deduplicates_citation_ids() -> None:
    content = (
        '{"answer": "重复 [C1] [C1]", '
        '"claims": [{"text": "重复", '
        '"citation_ids": ["C1", "C1", "C2"]}]}'
    )

    _, claims = _parse_model_payload(content)

    assert claims[0].citation_ids == ("C1", "C2")


def test_parse_model_payload_accepts_legacy_citations() -> None:
    answer, claims = _parse_model_payload(
        '{"answer": "旧格式 [C1]", "citations": ["C1"]}'
    )

    assert answer == "旧格式 [C1]"
    assert claims[0].text == "旧格式 [C1]"
    assert claims[0].citation_ids == ("C1",)


def test_parse_model_payload_accepts_empty_claims_for_refusal() -> None:
    answer, claims = _parse_model_payload(
        json.dumps(
            {
                "answer": INSUFFICIENT_EVIDENCE_ANSWER,
                "claims": [],
            },
            ensure_ascii=False,
        )
    )

    assert answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert claims == []


@pytest.mark.integration
def test_answer_payload_keeps_answer_and_citations_fields(
    tmp_path: Path,
) -> None:
    content = json.dumps(
        {
            "answer": "EvidenceLab 使用真实 Chunk 作为引用。[C1]",
            "claims": [
                {
                    "text": "EvidenceLab 使用真实 Chunk 作为引用。",
                    "citation_ids": ["C1"],
                }
            ],
        },
        ensure_ascii=False,
    )
    service, _, _ = make_answer_service(tmp_path, content=content)

    response = service.answer("EvidenceLab 如何引用？")
    payload = json.loads(response.model_dump_json())

    assert {"answer", "citations", "claims"} <= set(payload)
    assert payload["answer"] == response.answer
    assert payload["citations"][0]["citation_id"] == "C1"


@pytest.mark.integration
@pytest.mark.parametrize(
    "content",
    [
        '{"answer": "有效", "claims": {}}',
        '{"answer": "有效", "claims": ["不是对象"]}',
        '{"answer": "有效", "claims": [{"text": " ", "citation_ids": ["C1"]}]}',
        '{"answer": "有效", "claims": [{"text": "断言", "citation_ids": [1]}]}',
    ],
)
def test_answer_rejects_malformed_claims(
    tmp_path: Path,
    content: str,
) -> None:
    service, metadata_store, _ = make_answer_service(
        tmp_path,
        content=content,
    )

    response = service.answer("测试畸形 Claim")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.claims == []
    assert response.citations == []
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert any(
        error.startswith("invalid_model_response:")
        for error in trace.errors
    )


@pytest.mark.integration
@pytest.mark.parametrize("citation_id", ["C0", "C01", "c1"])
def test_answer_rejects_malformed_citation_id(
    tmp_path: Path,
    citation_id: str,
) -> None:
    service, metadata_store, _ = make_answer_service(
        tmp_path,
        content=(
            f'{{"answer": "引用 [{citation_id}]", '
            f'"claims": [{{"text": "引用", '
            f'"citation_ids": ["{citation_id}"]}}]}}'
        ),
    )

    response = service.answer("测试畸形引用编号")

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.citations == []
    trace = metadata_store.get_trace(response.trace_id)
    assert trace is not None
    assert f"invalid_citation_id:{citation_id}" in trace.errors
