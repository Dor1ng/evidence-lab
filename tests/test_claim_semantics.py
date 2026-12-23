"""Offline tests for the Claim semantic evaluation module and runner.

All tests here are offline: the NLI path uses a fake scorer and the restricted
judge uses a fake completion client. The real Erlangshen smoke test is skipped
unless ``EVIDENCELAB_RUN_SLOW=1`` is set, and no test calls the DeepSeek API.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from app.answer import AnswerService
from app.claim_semantics import (
    DEFAULT_COVERAGE_THRESHOLD,
    JUDGE_SYSTEM_PROMPT,
    NLI_MODEL_ID,
    EvidenceQuote,
    ErlangshenNLIEvaluator,
    JudgeOutputError,
    NliScore,
    RestrictedLLMJudge,
    _pack_windows,
    _split_units,
    audit_answer_body_coverage,
    build_judge_user_prompt,
    character_bigram_coverage,
    normalize_for_coverage,
    parse_judge_payload,
    resolve_hf_model_version,
)
from app.config import Settings
from app.llm import LLMCompletion
from app.metadata_store import MetadataStore
from app.models import Chunk, Document
from app.retrieval import RetrievalService
from app.vector_store import VectorStore

from evals.scripts.claim_semantic_eval import (
    BASELINE_RESULTS_PATH,
    REVIEW_SET_PATH,
    JudgeBudget,
    ReviewSetValidationError,
    audit_baseline_body,
    build_constructed_omission_example,
    build_corpus_index,
    build_v1_structural_check,
    compute_metrics,
    evaluate_with_budget,
    load_jsonl,
    validate_review_set,
)


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


def make_settings() -> Settings:
    return Settings(
        _env_file=None,
        llm_api_key=None,
        data_dir=Path("unused-data"),
        sqlite_path=Path("unused-data") / "metadata.db",
        chroma_path=Path("unused-data") / "chroma",
        corpus_path=Path("unused-data") / "corpus",
    )


def score(*, entailment: float = 0.05, neutral: float = 0.90, contradiction: float = 0.05, windows: int = 1, truncated: bool = False) -> NliScore:
    return NliScore(
        contradiction=contradiction,
        neutral=neutral,
        entailment=entailment,
        windows=windows,
        truncated=truncated,
    )


class RecordingScorer:
    """Fake NLI scorer with predicate rules and a call log."""

    def __init__(self, rules=()):
        self.rules = list(rules)
        self.calls: list[tuple[str, str]] = []

    def __call__(self, premise: str, hypothesis: str) -> NliScore:
        self.calls.append((premise, hypothesis))
        for predicate, value in self.rules:
            if predicate(premise, hypothesis):
                return value
        return score()

    @property
    def premises(self) -> list[str]:
        return [premise for premise, _ in self.calls]


class QueueClient:
    """Fake CompletionClient returning queued contents or raising an error."""

    model_name = "fake-deepseek-judge"

    def __init__(self, *contents, error: Exception | None = None) -> None:
        self.contents = list(contents)
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        self.calls.append((system_prompt, user_prompt))
        if self.error is not None:
            raise self.error
        if not self.contents:
            raise AssertionError("fake judge ran out of queued responses")
        content = self.contents.pop(0)
        if isinstance(content, Exception):
            raise content
        return LLMCompletion(
            content=content,
            prompt_tokens=120,
            completion_tokens=30,
            total_tokens=150,
        )


def judge_json(label: str, reason: str = "证据直接对应 Claim。", evidence_ids=("C1",)) -> str:
    return json.dumps(
        {"label": label, "reason": reason, "evidence_ids": list(evidence_ids)},
        ensure_ascii=False,
    )


def quote(citation_id: str, text: str, chunk_id: str = "") -> EvidenceQuote:
    return EvidenceQuote(
        citation_id=citation_id,
        quote=text,
        chunk_id=chunk_id or f"chunk-{citation_id}",
    )


# ---------------------------------------------------------------------------
# NLI decision logic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("contradiction", "neutral", "entailment", "expected"),
    [
        (0.05, 0.10, 0.85, "supported"),
        (0.90, 0.05, 0.05, "contradicted"),
        (0.10, 0.80, 0.10, "insufficient"),
    ],
)
def test_nli_three_class_decisions(
    contradiction: float,
    neutral: float,
    entailment: float,
    expected: str,
) -> None:
    evaluator = ErlangshenNLIEvaluator(
        scorer=RecordingScorer(
            [(
                lambda premise, hypothesis: True,
                score(
                    contradiction=contradiction,
                    neutral=neutral,
                    entailment=entailment,
                ),
            )]
        ),
        model_version="fake-nli",
    )
    verdict = evaluator.evaluate(
        claim="Claim 文本。",
        evidence=[quote("C1", "证据原文。")],
    )

    assert verdict.failed is False
    assert verdict.label == expected
    assert verdict.evidence_count == 1
    assert verdict.evaluator == "chinese_nli_erlangshen"
    assert verdict.model_version == "fake-nli"
    assert verdict.details["evidence"][0]["probabilities"] == {
        "contradiction": contradiction,
        "neutral": neutral,
        "entailment": entailment,
    }


def test_nli_numeric_substitution_is_contradicted() -> None:
    scorer = RecordingScorer(
        [(
            lambda premise, hypothesis: "5 节点容忍 2 个故障" in premise
            and "3 个故障" in hypothesis,
            score(contradiction=0.75, neutral=0.23, entailment=0.02),
        )]
    )
    verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim="5 节点容忍 3 个故障。",
        evidence=[quote("C1", "多数派……例如 3 节点容忍 1 个故障，5 节点容忍 2 个故障。")],
    )

    assert verdict.label == "contradicted"
    assert verdict.failed is False
    # The evidence is the premise and the Claim is the hypothesis.
    premise, hypothesis = scorer.calls[0]
    assert "5 节点容忍 2 个故障" in premise
    assert hypothesis == "5 节点容忍 3 个故障。"


def test_nli_negation_is_contradicted() -> None:
    scorer = RecordingScorer(
        [(
            lambda premise, hypothesis: "不自动提供读己之写" in premise,
            score(contradiction=0.97, neutral=0.02, entailment=0.01),
        )]
    )
    verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim="最终一致性会自动提供读己之写。",
        evidence=[quote("C1", "最终一致性……不自动提供读己之写或冲突解决规则。")],
    )

    assert verdict.label == "contradicted"
    assert verdict.failed is False


def test_nli_missing_condition_is_insufficient() -> None:
    scorer = RecordingScorer(
        [(
            lambda premise, hypothesis: "依赖多数派可用和合理的超时假设" in premise,
            score(contradiction=0.10, neutral=0.70, entailment=0.20),
        )]
    )
    verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim="共识算法的活性在任何情况下都能保证。",
        evidence=[quote("C1", "活性依赖多数派可用和合理的超时假设。")],
    )

    assert verdict.label == "insufficient"
    assert verdict.failed is False
    assert verdict.details["reason"] == "no_threshold_met"
    assert verdict.confidence == pytest.approx(0.70)


def test_nli_dual_evidence_joint_support_binds_both_quotes() -> None:
    def joint_rule(premise: str, hypothesis: str) -> bool:
        return "至少一次" in premise and "Outbox" in premise

    def single_rule(premise: str, hypothesis: str) -> bool:
        return premise in {
            "至少一次投递崩溃后可能重复处理，因此消费者必须幂等。",
            "Outbox 投递器可重复发送，因此消费者必须幂等。",
        }

    scorer = RecordingScorer(
        [
            (joint_rule, score(contradiction=0.01, neutral=0.04, entailment=0.95)),
            (single_rule, score(contradiction=0.02, neutral=0.75, entailment=0.23)),
        ]
    )
    evidence = [
        quote("C1", "至少一次投递崩溃后可能重复处理，因此消费者必须幂等。"),
        quote("C2", "Outbox 投递器可重复发送，因此消费者必须幂等。"),
    ]
    claim = "至少一次投递和 Outbox 都可能重复发送，因此消费者必须幂等。"
    verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim=claim,
        evidence=evidence,
    )

    assert verdict.label == "supported"
    assert verdict.failed is False
    assert verdict.evidence_count == 2
    # Two per-evidence calls plus one joint call; the joint premise contains
    # both evidence quotes.
    assert len(scorer.calls) == 3
    assert [item["citation_id"] for item in verdict.details["evidence"]] == [
        "C1",
        "C2",
    ]
    assert verdict.details["joint"]["used"] is True
    joint_call = scorer.calls[2]
    assert evidence[0].quote in joint_call[0]
    assert evidence[1].quote in joint_call[0]
    assert joint_call[1] == claim


def test_nli_evidence_conflict_is_insufficient() -> None:
    def chat_rule(premise: str, hypothesis: str) -> bool:
        return "deepseek-chat" in premise and "deepseek-reasoner" not in premise

    def reasoner_rule(premise: str, hypothesis: str) -> bool:
        return "deepseek-reasoner" in premise and "deepseek-chat" not in premise

    def joint_rule(premise: str, hypothesis: str) -> bool:
        return "deepseek-chat" in premise and "deepseek-reasoner" in premise

    scorer = RecordingScorer(
        [
            (joint_rule, score(contradiction=0.05, neutral=0.90, entailment=0.05)),
            (chat_rule, score(contradiction=0.05, neutral=0.10, entailment=0.85)),
            (reasoner_rule, score(contradiction=0.88, neutral=0.07, entailment=0.05)),
        ]
    )
    verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim="当前默认回答模型是 deepseek-chat。",
        evidence=[
            quote("C1", "The default answer model is deepseek-chat."),
            quote("C2", "V1 uses deepseek-reasoner as the default answer model."),
        ],
    )

    assert verdict.label == "insufficient"
    assert verdict.failed is False
    assert verdict.details["reason"] == "evidence_conflict"
    assert verdict.details["evidence_conflict"] is True
    assert verdict.details["evidence"][0]["strong_entailment"] is True
    assert verdict.details["evidence"][1]["strong_contradiction"] is True


def test_nli_strong_contradiction_wins_when_no_entailment() -> None:
    scorer = RecordingScorer(
        [(
            lambda premise, hypothesis: True,
            score(contradiction=0.85, neutral=0.10, entailment=0.05),
        )]
    )
    verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim="缓存是数据的权威来源。",
        evidence=[quote("C1", "缓存只保存派生数据，数据库仍是权威来源。")],
    )

    assert verdict.label == "contradicted"
    assert verdict.confidence == pytest.approx(0.85)


def test_nli_threshold_boundary_is_inclusive() -> None:
    at_threshold = ErlangshenNLIEvaluator(
        scorer=RecordingScorer(
            [(
                lambda premise, hypothesis: True,
                score(contradiction=0.0, neutral=0.40, entailment=0.60),
            )]
        )
    ).evaluate(claim="C", evidence=[quote("C1", "E")])
    assert at_threshold.label == "supported"

    just_below = ErlangshenNLIEvaluator(
        scorer=RecordingScorer(
            [(
                lambda premise, hypothesis: True,
                score(contradiction=0.0, neutral=0.41, entailment=0.59),
            )]
        )
    ).evaluate(claim="C", evidence=[quote("C1", "E")])
    assert just_below.label == "insufficient"


def test_nli_single_evidence_does_not_run_joint_pass() -> None:
    scorer = RecordingScorer(
        [(
            lambda premise, hypothesis: True,
            score(contradiction=0.02, neutral=0.08, entailment=0.90),
        )]
    )
    verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim="Claim。",
        evidence=[quote("C1", "证据。")],
    )

    assert len(scorer.calls) == 1
    assert verdict.details["joint"] == {
        "used": False,
        "reason": "single_evidence",
    }


def test_nli_joint_pass_is_skipped_when_it_cannot_fit_one_window() -> None:
    def joint_rule(premise: str, hypothesis: str) -> bool:
        return "证据一" in premise and "证据二" in premise

    scorer = RecordingScorer(
        [
            (
                joint_rule,
                score(
                    contradiction=0.02,
                    neutral=0.03,
                    entailment=0.95,
                    windows=2,
                ),
            ),
            (
                lambda premise, hypothesis: True,
                score(contradiction=0.02, neutral=0.08, entailment=0.90),
            ),
        ]
    )
    verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim="复合 Claim。",
        evidence=[quote("C1", "证据一。"), quote("C2", "证据二。")],
    )

    assert verdict.label == "supported"
    assert verdict.details["joint"]["used"] is False
    assert (
        verdict.details["joint"]["reason"]
        == "joint_premise_exceeds_token_budget"
    )
    assert verdict.details["joint"]["windows"] == 2


def test_nli_scorer_error_becomes_failed_verdict() -> None:
    def boom(premise: str, hypothesis: str) -> NliScore:
        raise RuntimeError("nli exploded")

    verdict = ErlangshenNLIEvaluator(scorer=boom).evaluate(
        claim="Claim。",
        evidence=[quote("C1", "证据。")],
    )

    assert verdict.failed is True
    assert verdict.label is None
    assert verdict.failure_reason is not None
    assert "nli_error" in verdict.failure_reason
    assert "nli exploded" in verdict.failure_reason


def test_nli_out_of_range_probability_becomes_failed_verdict() -> None:
    scorer = RecordingScorer(
        [(
            lambda premise, hypothesis: True,
            score(contradiction=1.5, neutral=0.0, entailment=0.0),
        )]
    )
    verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim="Claim。",
        evidence=[quote("C1", "证据。")],
    )

    assert verdict.failed is True
    assert verdict.label is None
    assert "nli_error" in (verdict.failure_reason or "")


def test_nli_load_failure_is_reported_and_not_retried(monkeypatch) -> None:
    calls: list[dict] = []

    def fail_load(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("model missing")

    monkeypatch.setattr(
        "app.claim_semantics._load_erlangshen_scorer",
        fail_load,
    )
    evaluator = ErlangshenNLIEvaluator(
        model_id="fake/missing-model",
        local_files_only=True,
    )
    evidence = [quote("C1", "证据。")]
    first = evaluator.evaluate(claim="Claim。", evidence=evidence)
    second = evaluator.evaluate(claim="Claim。", evidence=evidence)

    assert first.failed is True
    assert first.label is None
    assert "nli_error" in (first.failure_reason or "")
    assert second.failed is True
    assert len(calls) == 1


def test_nli_no_bound_evidence_is_insufficient_not_failure() -> None:
    verdict = ErlangshenNLIEvaluator(
        scorer=RecordingScorer([])
    ).evaluate(claim="Claim。", evidence=[])

    assert verdict.failed is False
    assert verdict.label == "insufficient"
    assert verdict.evidence_count == 0
    assert verdict.details == {"reason": "no_bound_evidence"}


def test_nli_invalid_input_becomes_failed_verdict() -> None:
    evaluator = ErlangshenNLIEvaluator(scorer=RecordingScorer([]))

    duplicate_ids = evaluator.evaluate(
        claim="Claim。",
        evidence=[quote("C1", "证据一。"), quote("C1", "证据二。")],
    )
    empty_claim = evaluator.evaluate(
        claim="   ",
        evidence=[quote("C1", "证据。")],
    )

    assert duplicate_ids.failed is True
    assert "invalid_input" in (duplicate_ids.failure_reason or "")
    assert empty_claim.failed is True
    assert "invalid_input" in (empty_claim.failure_reason or "")


def test_long_evidence_windows_preserve_every_character() -> None:
    text = (
        "第一句说明背景。第二句给出条件；第三句给出结论！"
        "第四句补充细节？第五句继续说明。"
    )
    units = _split_units(text)
    assert "".join(units) == text

    # Budget smaller than the whole text: every window must fit and the
    # concatenation of windows must still contain all characters.
    windows = _pack_windows(
        text,
        tokens_of=len,
        budget=12,
    )
    assert len(windows) > 1
    assert "".join(windows) == text
    assert all(len(window) <= 12 for window in windows)


def test_long_single_unit_is_split_without_losing_content() -> None:
    text = "甲" * 50
    windows = _pack_windows(text, tokens_of=len, budget=13)
    assert "".join(windows) == text
    assert all(len(window) <= 13 for window in windows)
    assert len(windows) == 4


def test_resolve_hf_model_version_reads_cached_revision(tmp_path: Path) -> None:
    repo = tmp_path / "hub" / "models--org--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc123\n", encoding="utf-8")

    assert resolve_hf_model_version("org/model", hf_home=tmp_path) == (
        "org/model@abc123"
    )
    assert resolve_hf_model_version("other/model", hf_home=tmp_path) == (
        "other/model"
    )


# ---------------------------------------------------------------------------
# Restricted judge: schema, prompt, failures, cost
# ---------------------------------------------------------------------------


def test_judge_supported_returns_label_and_usage() -> None:
    client = QueueClient(judge_json("supported", "C1 直接支持该 Claim。"))
    judge = RestrictedLLMJudge(settings=make_settings(), client=client)
    verdict = judge.evaluate(
        claim="Claim 文本。",
        evidence=[quote("C1", "证据原文。")],
    )

    assert verdict.failed is False
    assert verdict.label == "supported"
    assert verdict.confidence is None
    assert verdict.evaluator == "restricted_llm_judge"
    assert verdict.token_usage is not None
    assert verdict.token_usage.prompt_tokens == 120
    assert verdict.token_usage.completion_tokens == 30
    assert verdict.estimated_cost == pytest.approx(0.00048)
    assert verdict.details["reason"] == "C1 直接支持该 Claim。"
    assert verdict.details["evidence_ids"] == ["C1"]
    assert verdict.details["prompt_evidence_ids"] == ["C1"]
    system_prompt, user_prompt = client.calls[0]
    assert system_prompt == JUDGE_SYSTEM_PROMPT
    assert "Claim 文本。" in user_prompt
    assert "证据原文。" in user_prompt
    assert "[C1]" in user_prompt


@pytest.mark.parametrize("label", ["supported", "contradicted", "insufficient"])
def test_judge_accepts_each_semantic_label(label: str) -> None:
    client = QueueClient(judge_json(label, "理由。"))
    verdict = RestrictedLLMJudge(
        settings=make_settings(),
        client=client,
    ).evaluate(
        claim="Claim。",
        evidence=[quote("C1", "证据。")],
    )

    assert verdict.failed is False
    assert verdict.label == label


def test_judge_prompt_includes_all_bound_evidence() -> None:
    client = QueueClient(judge_json("insufficient", "证据冲突。", ["C1", "C2"]))
    judge = RestrictedLLMJudge(settings=make_settings(), client=client)
    evidence = [
        quote("C1", "第一段证据：默认模型是 chat。"),
        quote("C2", "第二段证据：默认模型是 reasoner。"),
    ]
    verdict = judge.evaluate(claim="默认模型是什么？", evidence=evidence)

    assert verdict.label == "insufficient"
    system_prompt, user_prompt = client.calls[0]
    for item in evidence:
        assert item.quote in user_prompt
        assert f"[{item.citation_id}]" in user_prompt
    assert "共 2 条" in user_prompt
    assert verdict.details["prompt_evidence_ids"] == ["C1", "C2"]
    assert verdict.details["evidence_ids"] == ["C1", "C2"]
    # The system prompt encodes the label rules and the no-external-knowledge
    # and conflict constraints.
    assert "禁止使用任何外部知识" in system_prompt
    assert "多段证据必须全部纳入判断" in system_prompt
    assert "相互冲突" in system_prompt


def test_judge_prompt_contains_only_claim_and_bound_evidence() -> None:
    prompt = build_judge_user_prompt(
        "Claim。",
        [quote("C1", "证据原文。")],
    )
    assert "gold" not in prompt.lower()
    assert "rationale" not in prompt.lower()
    assert "证据原文。" in prompt


def test_judge_no_bound_evidence_is_insufficient_not_failure() -> None:
    client = QueueClient()
    judge = RestrictedLLMJudge(settings=make_settings(), client=client)
    verdict = judge.evaluate(claim="Claim。", evidence=[])

    assert verdict.failed is False
    assert verdict.label == "insufficient"
    assert verdict.details == {"reason": "no_bound_evidence"}
    assert client.calls == []


def test_judge_invalid_json_is_a_failed_verdict_with_usage() -> None:
    client = QueueClient("这不是 JSON")
    verdict = RestrictedLLMJudge(
        settings=make_settings(),
        client=client,
    ).evaluate(claim="Claim。", evidence=[quote("C1", "证据。")])

    assert verdict.failed is True
    assert verdict.label is None
    assert "invalid_judge_output" in (verdict.failure_reason or "")
    assert "not_valid_json" in (verdict.failure_reason or "")
    # The API call still consumed tokens and must be accounted for.
    assert verdict.token_usage is not None
    assert verdict.estimated_cost == pytest.approx(0.00048)
    assert verdict.details["raw_content"] == "这不是 JSON"


def test_judge_invalid_label_is_a_failed_verdict() -> None:
    client = QueueClient(judge_json("ENTAILMENT"))
    verdict = RestrictedLLMJudge(
        settings=make_settings(),
        client=client,
    ).evaluate(claim="Claim。", evidence=[quote("C1", "证据。")])

    assert verdict.failed is True
    assert verdict.label is None
    assert "invalid_label" in (verdict.failure_reason or "")


def test_judge_unknown_evidence_id_is_a_failed_verdict() -> None:
    client = QueueClient(judge_json("supported", "证据。", ["C9"]))
    verdict = RestrictedLLMJudge(
        settings=make_settings(),
        client=client,
    ).evaluate(claim="Claim。", evidence=[quote("C1", "证据。")])

    assert verdict.failed is True
    assert verdict.label is None
    assert "unknown_evidence_ids:C9" in (verdict.failure_reason or "")


def test_judge_supported_without_decisive_evidence_is_a_failed_verdict() -> None:
    client = QueueClient(judge_json("supported", "证据。", []))
    verdict = RestrictedLLMJudge(
        settings=make_settings(),
        client=client,
    ).evaluate(claim="Claim。", evidence=[quote("C1", "证据。")])

    assert verdict.failed is True
    assert verdict.label is None
    assert "missing_decisive_evidence" in (verdict.failure_reason or "")


def test_judge_extra_or_missing_keys_are_rejected() -> None:
    extra = json.dumps(
        {
            "label": "supported",
            "reason": "理由",
            "evidence_ids": ["C1"],
            "confidence": 0.9,
        },
        ensure_ascii=False,
    )
    missing = json.dumps(
        {"label": "supported", "reason": "理由"},
        ensure_ascii=False,
    )
    for content in (extra, missing):
        verdict = RestrictedLLMJudge(
            settings=make_settings(),
            client=QueueClient(content),
        ).evaluate(claim="Claim。", evidence=[quote("C1", "证据。")])
        assert verdict.failed is True
        assert verdict.label is None
        assert "schema_mismatch" in (verdict.failure_reason or "")


def test_judge_api_error_is_a_failed_verdict_without_usage() -> None:
    client = QueueClient(error=RuntimeError("connection refused"))
    verdict = RestrictedLLMJudge(
        settings=make_settings(),
        client=client,
    ).evaluate(claim="Claim。", evidence=[quote("C1", "证据。")])

    assert verdict.failed is True
    assert verdict.label is None
    assert "judge_call_error" in (verdict.failure_reason or "")
    assert "connection refused" in (verdict.failure_reason or "")
    assert verdict.token_usage is None
    assert verdict.estimated_cost is None


def test_judge_without_api_key_fails_closed(monkeypatch) -> None:
    def no_client(self):
        raise RuntimeError("EVIDENCELAB_LLM_API_KEY is required")

    monkeypatch.setattr(RestrictedLLMJudge, "_resolve_client", no_client)
    verdict = RestrictedLLMJudge(
        settings=make_settings(),
    ).evaluate(claim="Claim。", evidence=[quote("C1", "证据。")])

    assert verdict.failed is True
    assert verdict.label is None
    assert "judge_call_error" in (verdict.failure_reason or "")


def test_judge_invalid_input_becomes_failed_verdict() -> None:
    verdict = RestrictedLLMJudge(
        settings=make_settings(),
        client=QueueClient(),
    ).evaluate(
        claim="Claim。",
        evidence=[quote("C1", "证据一。"), quote("C1", "证据二。")],
    )

    assert verdict.failed is True
    assert verdict.label is None
    assert "invalid_input" in (verdict.failure_reason or "")


@pytest.mark.parametrize(
    ("content", "expected_code"),
    [
        ("not json", "not_valid_json"),
        ("[]", "not_a_json_object"),
        (
            json.dumps({"label": "maybe", "reason": "r", "evidence_ids": ["C1"]}),
            "invalid_label",
        ),
        (
            json.dumps({"label": "supported", "reason": "  ", "evidence_ids": ["C1"]}),
            "empty_reason",
        ),
        (
            json.dumps({"label": "supported", "reason": "r", "evidence_ids": "C1"}),
            "invalid_evidence_ids",
        ),
        (
            json.dumps({"label": "supported", "reason": "r", "evidence_ids": ["C1", "C1"]}),
            "duplicate_evidence_ids",
        ),
        (
            json.dumps({"label": "supported", "reason": "r", "evidence_ids": []}),
            "missing_decisive_evidence",
        ),
    ],
)
def test_parse_judge_payload_rejects_invalid_schemas(
    content: str,
    expected_code: str,
) -> None:
    with pytest.raises(JudgeOutputError) as excinfo:
        parse_judge_payload(content, valid_evidence_ids=["C1"])
    assert expected_code in str(excinfo.value)


def test_parse_judge_payload_accepts_fenced_json_and_empty_ids_for_insufficient() -> None:
    content = (
        "```json\n"
        + json.dumps(
            {"label": "insufficient", "reason": "证据不足。", "evidence_ids": []},
            ensure_ascii=False,
        )
        + "\n```"
    )
    decision = parse_judge_payload(content, valid_evidence_ids=["C1"])
    assert decision.label == "insufficient"
    assert decision.reason == "证据不足。"
    assert decision.evidence_ids == ()


# ---------------------------------------------------------------------------
# Judge budget
# ---------------------------------------------------------------------------


def test_judge_budget_stops_after_max_calls() -> None:
    client = QueueClient(
        judge_json("supported", "第一次。"),
        judge_json("supported", "第二次。"),
    )
    judge = RestrictedLLMJudge(settings=make_settings(), client=client)
    budget = JudgeBudget(max_calls=1, max_cost_cny=0.5)
    evidence = [quote("C1", "证据。")]

    first = evaluate_with_budget(
        judge,
        claim="Claim。",
        evidence=evidence,
        budget=budget,
    )
    second = evaluate_with_budget(
        judge,
        claim="Claim。",
        evidence=evidence,
        budget=budget,
    )

    assert first.label == "supported"
    assert first.failed is False
    assert second.failed is True
    assert second.label is None
    assert second.failure_reason == "judge_budget_exhausted"
    assert len(client.calls) == 1
    assert budget.calls == 1
    assert budget.skipped == 1
    assert budget.total_tokens == 150
    assert budget.estimated_cost_cny == pytest.approx(0.00048)


def test_judge_budget_stops_when_cost_limit_would_be_exceeded() -> None:
    client = QueueClient(
        judge_json("supported", "第一次。"),
        judge_json("supported", "第二次。"),
    )
    judge = RestrictedLLMJudge(settings=make_settings(), client=client)
    budget = JudgeBudget(max_calls=60, max_cost_cny=0.0001)
    evidence = [quote("C1", "证据。")]

    first = evaluate_with_budget(
        judge,
        claim="Claim。",
        evidence=evidence,
        budget=budget,
    )
    second = evaluate_with_budget(
        judge,
        claim="Claim。",
        evidence=evidence,
        budget=budget,
    )

    assert first.label == "supported"
    assert second.failure_reason == "judge_budget_exhausted"
    assert len(client.calls) == 1
    assert budget.estimated_cost_cny == pytest.approx(0.00048)


# ---------------------------------------------------------------------------
# Deterministic body-coverage audit
# ---------------------------------------------------------------------------


def test_normalize_and_bigram_coverage_ignore_markers_punctuation_and_space() -> None:
    assert normalize_for_coverage("Hello， World！[C1]") == "helloworld"
    assert normalize_for_coverage("ＡＢＣ") == "abc"
    assert character_bigram_coverage("数据库仍是权威来源。", "数据库仍是权威来源。[C1]") == 1.0
    assert character_bigram_coverage("5 节点容忍 2 个故障。", "共识在少数节点故障时仍然安全。") == 0.25


def test_body_audit_detects_claim_missing_from_body_when_markers_match() -> None:
    answer = "共识在少数节点故障时仍然安全。[C1]"
    claims = [
        {
            "claim_id": "claim_1",
            "text": "共识在少数节点故障时仍然安全。",
            "evidence": [{"citation_id": "C1"}],
        },
        {
            "claim_id": "claim_2",
            "text": "5 节点容忍 2 个故障。",
            "evidence": [{"citation_id": "C1"}],
        },
    ]
    audit = audit_answer_body_coverage(
        answer,
        claims,
        threshold=DEFAULT_COVERAGE_THRESHOLD,
    )

    assert audit.marker_set_matches is True
    assert audit.body_citation_ids == ("C1",)
    assert audit.claim_citation_ids == ("C1",)
    assert audit.omitted_claim_ids == ("claim_2",)
    assert audit.claims[0].in_body_exact is True
    assert audit.claims[0].covered is True
    assert audit.claims[1].in_body_exact is False
    assert audit.claims[1].covered is False
    assert audit.claims[1].bigram_coverage == pytest.approx(0.25)


def test_body_audit_flags_marker_set_mismatch() -> None:
    audit = audit_answer_body_coverage(
        "回答内容。[C1]",
        [
            {
                "claim_id": "claim_1",
                "text": "回答内容。",
                "evidence": [{"citation_id": "C2"}],
            }
        ],
    )
    assert audit.marker_set_matches is False
    assert audit.omitted_claim_ids == ()


def test_body_audit_accepts_v1_claim_objects() -> None:
    chunk = Chunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        ordinal=0,
        text="证据内容。",
        start_char=0,
        end_char=5,
        sha256="a" * 64,
        character_count=5,
    )
    from app.models import Claim, EvidenceLink

    claim = Claim(
        claim_id="claim_1",
        text="证据内容。",
        support_status="supported",
        evidence=[
            EvidenceLink(
                citation_id="C1",
                chunk_id="chunk-1",
                quote=chunk.text,
                start_char=0,
                end_char=5,
            )
        ],
    )
    audit = audit_answer_body_coverage("证据内容。[C1]", [claim])
    assert audit.marker_set_matches is True
    assert audit.all_covered is True


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_compute_metrics_confusion_matrix_and_macro_f1() -> None:
    gold = [
        "supported",
        "supported",
        "contradicted",
        "contradicted",
        "insufficient",
        "insufficient",
    ]
    pred = [
        "supported",
        "contradicted",
        "contradicted",
        "contradicted",
        "insufficient",
        "supported",
    ]
    metrics = compute_metrics(gold, pred)

    assert metrics["total"] == 6
    assert metrics["decided"] == 6
    assert metrics["undecided"] == 0
    assert metrics["undecided_ratio"] == 0.0
    assert metrics["confusion_matrix"]["matrix"] == {
        "supported": {
            "supported": 1,
            "contradicted": 1,
            "insufficient": 0,
        },
        "contradicted": {
            "supported": 0,
            "contradicted": 2,
            "insufficient": 0,
        },
        "insufficient": {
            "supported": 1,
            "contradicted": 0,
            "insufficient": 1,
        },
    }
    per_class = metrics["per_class_one_vs_rest_decided"]
    assert (per_class["supported"]["tp"], per_class["supported"]["fp"], per_class["supported"]["fn"], per_class["supported"]["tn"]) == (1, 1, 1, 3)
    assert per_class["supported"]["f1"] == pytest.approx(0.5)
    assert per_class["contradicted"]["f1"] == pytest.approx(0.8)
    assert per_class["insufficient"]["f1"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["macro_f1"] == pytest.approx(
        (0.5 + 0.8 + 2 / 3) / 3,
        abs=1e-6,
    )
    assert metrics["accuracy_decided"] == pytest.approx(4 / 6)


def test_compute_metrics_separates_undecided_and_reports_failures_as_wrong() -> None:
    gold = ["supported", "supported", "contradicted", "insufficient"]
    pred = ["supported", None, "contradicted", None]
    metrics = compute_metrics(gold, pred)

    assert metrics["total"] == 4
    assert metrics["decided"] == 2
    assert metrics["undecided"] == 2
    assert metrics["undecided_ratio"] == pytest.approx(0.5)
    assert metrics["undecided_per_gold"] == {
        "supported": 1,
        "contradicted": 0,
        "insufficient": 1,
    }
    # Failures never appear in the 3x3 confusion matrix.
    assert metrics["confusion_matrix"]["matrix"] == {
        "supported": {
            "supported": 1,
            "contradicted": 0,
            "insufficient": 0,
        },
        "contradicted": {
            "supported": 0,
            "contradicted": 1,
            "insufficient": 0,
        },
        "insufficient": {
            "supported": 0,
            "contradicted": 0,
            "insufficient": 0,
        },
    }
    assert metrics["macro_f1_decided_only"] == pytest.approx(2 / 3)
    assert metrics["macro_f1_failures_as_wrong"] == pytest.approx(
        (2 / 3 + 1.0 + 0.0) / 3,
        abs=1e-6,
    )
    assert metrics["accuracy_decided"] == pytest.approx(1.0)
    assert metrics["accuracy_failures_as_wrong"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Review set, corpus validation, V1 structural gap, body omission
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def corpus_index():
    return build_corpus_index()


@pytest.fixture(scope="module")
def review_records():
    return load_jsonl(REVIEW_SET_PATH)


def test_review_set_is_balanced_verbatim_and_covers_required_phenomena(
    corpus_index,
    review_records,
) -> None:
    validation = validate_review_set(review_records, corpus_index)

    assert validation["count"] == 39
    assert validation["label_counts"] == {
        "supported": 13,
        "contradicted": 13,
        "insufficient": 13,
    }
    assert validation["evidence_counts"] == {"1": 32, "2": 7}
    assert validation["multi_evidence_claims"] == 7
    for phenomenon in (
        "numeric_substitution",
        "negation",
        "missing_condition",
        "multi_evidence_joint",
        "mutual_conflict",
    ):
        assert validation["phenomenon_counts"][phenomenon] >= 1
    assert validation["required_five_node_id"] == "CS01"
    assert all(
        record["label_source"] == "manual_review"
        and record["rationale"].strip()
        for record in review_records
    )

    # Every quote is the current chunk text and a verbatim source substring.
    for record in review_records:
        for item in record["evidence"]:
            chunk = corpus_index.chunk(item["corpus"], item["chunk_id"])
            assert chunk.text == item["quote"]
            source_text = corpus_index.source_text(
                item["corpus"],
                item["source"],
            )
            assert item["quote"] in source_text


def test_review_set_five_node_sample_passes_v1_structure(
    corpus_index,
    review_records,
) -> None:
    record = next(item for item in review_records if item["id"] == "CS01")

    assert "5 节点" in record["claim"]
    assert "3 个故障" in record["claim"]
    assert "5 节点容忍 2 个故障" in record["evidence"][0]["quote"]
    assert record["label"] == "contradicted"

    check = build_v1_structural_check(record, corpus_index)
    assert check["valid"] is True
    assert check["errors"] == []
    assert check["v1_support_statuses"] == ["supported"]
    assert check["evidence_quote_contains_expected"] is True


def test_review_validation_rejects_tampered_quote(
    corpus_index,
    review_records,
) -> None:
    tampered = copy.deepcopy(review_records)
    tampered[0]["evidence"][0]["quote"] = (
        tampered[0]["evidence"][0]["quote"].replace("2 个故障", "2 个故障？")
    )
    with pytest.raises(ReviewSetValidationError) as excinfo:
        validate_review_set(tampered, corpus_index)
    assert any("quote" in problem for problem in excinfo.value.problems)


def test_review_validation_rejects_unbalanced_labels(
    corpus_index,
    review_records,
) -> None:
    unbalanced = copy.deepcopy(review_records)
    unbalanced = [
        record
        for record in unbalanced
        if record["id"] != "CS14"
    ]
    # Keep the five-node sample and required phenomena untouched; only the
    # label balance is broken.
    with pytest.raises(ReviewSetValidationError) as excinfo:
        validate_review_set(unbalanced, corpus_index)
    assert any("balanced" in problem for problem in excinfo.value.problems)


def test_review_validation_requires_five_node_sample(
    corpus_index,
    review_records,
) -> None:
    mutated = copy.deepcopy(review_records)
    for record in mutated:
        if record["id"] == "CS01":
            record["claim"] = "多数派指超过一半的投票节点。"
            record["v1_demo_answer"] = "多数派指超过一半的投票节点。[C1]"
    with pytest.raises(ReviewSetValidationError) as excinfo:
        validate_review_set(mutated, corpus_index)
    assert any(
        "5 节点容忍 2 个故障" in problem
        for problem in excinfo.value.problems
    )


def test_constructed_body_omission_passes_v1_but_audit_flags_it(
    corpus_index,
) -> None:
    example = build_constructed_omission_example(corpus_index)

    assert example["v1_structural_check"]["valid"] is True
    assert example["v1_structural_check"]["errors"] == []
    assert example["v1_structural_check"]["support_statuses"] == [
        "supported",
        "supported",
    ]
    audit = example["body_coverage_audit"]
    assert audit["marker_set_matches"] is True
    assert audit["omitted_claim_ids"] == ["claim_2"]
    assert audit["claims"][0]["in_body_exact"] is True
    assert audit["claims"][0]["covered"] is True
    assert audit["claims"][1]["in_body_exact"] is False
    assert audit["claims"][1]["covered"] is False
    assert audit["claims"][1]["bigram_coverage"] < DEFAULT_COVERAGE_THRESHOLD
    assert "5 节点容忍 2 个故障" in example["evidence_quote"]
    assert "5 节点容忍 2 个故障" not in example["answer"]


def test_baseline_body_audit_finds_no_omissions() -> None:
    if not BASELINE_RESULTS_PATH.is_file():
        pytest.skip("evals/results/baseline-v1.jsonl is not present")
    baseline_rows = load_jsonl(BASELINE_RESULTS_PATH)
    audit = audit_baseline_body(
        baseline_rows,
        threshold=DEFAULT_COVERAGE_THRESHOLD,
    )

    assert audit["rows"] == 50
    assert audit["rows_with_claims"] == 24
    assert audit["refusal_rows"] == 26
    assert audit["claims"] == 52
    assert audit["in_body_exact"] == 38
    assert audit["non_exact_count"] == 14
    assert audit["omitted_count"] == 0
    assert audit["omitted_at_0_75"] == []
    assert audit["marker_mismatch_rows"] == []
    assert audit["min_bigram_coverage"] == pytest.approx(0.757576)
    non_exact_keys = {
        (entry["id"], entry["claim_id"])
        for entry in audit["non_exact_claims"]
    }
    assert ("E34", "claim_2") in non_exact_keys
    assert ("E44", "claim_1") in non_exact_keys


# ---------------------------------------------------------------------------
# Structural pass but semantic contradiction
# ---------------------------------------------------------------------------


def test_v1_structural_pass_but_semantic_contradiction(
    corpus_index,
    review_records,
) -> None:
    record = next(item for item in review_records if item["id"] == "CS01")
    structural = build_v1_structural_check(record, corpus_index)
    assert structural["valid"] is True

    # A fake NLI detects the numeric substitution; a fake judge does the same.
    scorer = RecordingScorer(
        [(
            lambda premise, hypothesis: "5 节点容忍 2 个故障" in premise
            and "3 个故障" in hypothesis,
            score(contradiction=0.75, neutral=0.23, entailment=0.02),
        )]
    )
    evidence = [
        EvidenceQuote(
            citation_id=item["citation_id"],
            quote=item["quote"],
            chunk_id=item["chunk_id"],
        )
        for item in record["evidence"]
    ]
    nli_verdict = ErlangshenNLIEvaluator(scorer=scorer).evaluate(
        claim=record["claim"],
        evidence=evidence,
    )
    judge_verdict = RestrictedLLMJudge(
        settings=make_settings(),
        client=QueueClient(
            judge_json("contradicted", "原文是 2 个故障，不是 3 个。")
        ),
    ).evaluate(claim=record["claim"], evidence=evidence)

    assert structural["valid"] is True
    assert nli_verdict.label == "contradicted"
    assert judge_verdict.label == "contradicted"


# ---------------------------------------------------------------------------
# Online path stays unchanged: one answer LLM call, no NLI/judge
# ---------------------------------------------------------------------------


class _FakeEmbedder:
    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class _FakeAnswerLLM:
    model_name = "fake-answer-llm"

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        self.calls.append((system_prompt, user_prompt))
        return LLMCompletion(
            content=self.content,
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )


@pytest.mark.integration
def test_default_answer_path_uses_one_llm_call_and_no_semantic_evaluator(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # If the online path ever reached either offline evaluator, these guards
    # would raise.
    def forbidden(*args, **kwargs):
        raise AssertionError("offline semantic evaluator was called online")

    monkeypatch.setattr(
        ErlangshenNLIEvaluator,
        "evaluate",
        forbidden,
    )
    monkeypatch.setattr(
        RestrictedLLMJudge,
        "evaluate",
        forbidden,
    )

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "metadata.db",
        chroma_path=tmp_path / "data" / "chroma",
        corpus_path=tmp_path / "data" / "corpus",
        top_k=5,
        context_k=3,
    )
    metadata_store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path)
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
    vector_store.upsert_chunks(document, [chunk], [[1.0, 0.0, 0.0]])
    llm = _FakeAnswerLLM(
        json.dumps(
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
    )
    retrieval_service = RetrievalService(
        settings=settings,
        embedder=_FakeEmbedder(),
        metadata_store=metadata_store,
        vector_store=vector_store,
    )
    service = AnswerService(
        settings=settings,
        retrieval_service=retrieval_service,
        metadata_store=metadata_store,
        llm_client=llm,
    )

    response = service.answer("EvidenceLab 如何引用？")

    assert len(llm.calls) == 1
    assert response.claims[0].support_status == "supported"
    assert response.answer.endswith("[C1]")
    # One answer-model call, no extra model/token usage from NLI or judge.
    assert response.token_usage.prompt_tokens == 100
    assert response.token_usage.completion_tokens == 20
    assert response.token_usage.total_tokens == 120


def test_online_modules_do_not_import_offline_semantics() -> None:
    import app.answer
    import app.llm
    import app.retrieval

    for module in (app.answer, app.retrieval, app.llm):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "claim_semantics" not in source
        assert "Erlangshen" not in source
        assert "RestrictedLLMJudge" not in source


# ---------------------------------------------------------------------------
# Optional real-model smoke test (local model; still no external API)
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("EVIDENCELAB_RUN_SLOW") != "1",
    reason="set EVIDENCELAB_RUN_SLOW=1 to run the local Erlangshen smoke test",
)
def test_real_erlangshen_smoke_when_enabled(review_records) -> None:
    record = next(item for item in review_records if item["id"] == "CS01")
    evidence = [
        EvidenceQuote(
            citation_id=item["citation_id"],
            quote=item["quote"],
            chunk_id=item["chunk_id"],
        )
        for item in record["evidence"]
    ]
    evaluator = ErlangshenNLIEvaluator(model_id=NLI_MODEL_ID)
    verdict = evaluator.evaluate(claim=record["claim"], evidence=evidence)
    if verdict.failed and "failed to load" in (
        verdict.failure_reason or ""
    ):
        pytest.skip(f"local Erlangshen model unavailable: {verdict.failure_reason}")

    assert verdict.failed is False
    assert verdict.label == "contradicted"
    assert verdict.details["joint"]["used"] is False
