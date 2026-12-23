"""Offline semantic support evaluation for Claims.

This module is an **offline evaluation helper only**. It is not imported by
the V1 online answer path and does not change the V1 claim contract:

- ``Claim.support_status`` keeps its structural meaning: ``supported`` means
  the Claim has at least one validated ``EvidenceLink``.
- The default answer path still calls the answer model once and never calls a
  Chinese NLI model or a second LLM judge online.
- Switching the online path to semantic verification would require a new V1/V2
  contract decision and is explicitly out of scope here.

Two evaluators are provided:

``ErlangshenNLIEvaluator``
    Local Chinese NLI (``IDEA-CCNL/Erlangshen-Roberta-110M-NLI``) with
    ``CONTRADICTION / NEUTRAL / ENTAILMENT`` labels. Each bound evidence quote
    is scored as the premise against the Claim as the hypothesis. Long evidence
    is split into sentence/line windows so no evidence content is silently
    truncated; the joint pass is used only when *all* bound evidence plus the
    Claim fit in one window, otherwise the joint pass is skipped (never
    truncated) and the per-evidence results are used.

``RestrictedLLMJudge``
    A restricted DeepSeek judge with a strict JSON label schema. It only sees
    the Claim and *all* bound evidence quotes and is instructed not to use
    external knowledge.

Both evaluators return a :class:`SemanticVerdict`. A model/API/parse failure
produces ``failed=True`` with ``label=None`` so failures are counted separately
and never folded into one of the three semantic labels.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Protocol, Sequence

from app import WORKSPACE_HF_HOME
from app.config import Settings, get_settings
from app.llm import CompletionClient, DeepSeekClient, LLMCompletion
from app.models import Claim, EvidenceLink, TokenUsage

SemanticLabel = Literal["supported", "contradicted", "insufficient"]

SEMANTIC_LABELS: tuple[SemanticLabel, ...] = (
    "supported",
    "contradicted",
    "insufficient",
)

NLI_MODEL_ID = "IDEA-CCNL/Erlangshen-Roberta-110M-NLI"
DEFAULT_HF_HOME = WORKSPACE_HF_HOME
NLI_MAX_LENGTH = 512

# Fixed before the review-set run; not tuned on the review set.
DEFAULT_ENTAILMENT_THRESHOLD = 0.60
DEFAULT_CONTRADICTION_THRESHOLD = 0.60

# Deterministic body-coverage audit threshold. Baseline-v1 claims are all at
# or above 0.758 bigram coverage; the constructed omission sample is at 0.25.
DEFAULT_COVERAGE_THRESHOLD = 0.60

JUDGE_MODEL_LABEL = "deepseek-chat"


# ---------------------------------------------------------------------------
# Shared input / output types
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvidenceQuote:
    """One actually bound evidence quote for a Claim.

    Mirrors the V1 ``EvidenceLink`` fields that matter for semantic evaluation
    (citation id, Chunk id, verbatim quote) and optionally carries the source.
    """

    citation_id: str
    quote: str
    chunk_id: str = ""
    source: str = ""
    corpus: str = ""

    @classmethod
    def from_link(
        cls,
        link: EvidenceLink,
        *,
        source: str = "",
        corpus: str = "",
    ) -> EvidenceQuote:
        return cls(
            citation_id=link.citation_id,
            quote=link.quote,
            chunk_id=link.chunk_id,
            source=source,
            corpus=corpus,
        )


def evidence_quotes_from_claim(
    claim: Claim,
    *,
    sources: Mapping[str, str] | None = None,
) -> list[EvidenceQuote]:
    """Convert the V1 EvidenceLinks of one Claim into evaluator input."""
    sources = sources or {}
    return [
        EvidenceQuote.from_link(
            link,
            source=sources.get(link.chunk_id, ""),
        )
        for link in claim.evidence
    ]


@dataclass(frozen=True, slots=True)
class SemanticVerdict:
    """One evaluator verdict. ``label is None`` means the judgement failed."""

    label: SemanticLabel | None
    failed: bool
    failure_reason: str | None = None
    confidence: float | None = None
    evidence_count: int = 0
    token_usage: TokenUsage | None = None
    estimated_cost: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    evaluator: str = ""
    model_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": self.label,
            "failed": self.failed,
            "failure_reason": self.failure_reason,
            "confidence": self.confidence,
            "evidence_count": self.evidence_count,
            "evaluator": self.evaluator,
            "model_version": self.model_version,
            "details": self.details,
        }
        if self.token_usage is not None:
            payload["token_usage"] = self.token_usage.model_dump()
        if self.estimated_cost is not None:
            payload["estimated_cost"] = self.estimated_cost
        return payload


class ClaimSemanticEvaluator(Protocol):
    """Common interface for offline semantic evaluators."""

    name: str
    model_version: str

    def evaluate(
        self,
        *,
        claim: str,
        evidence: Sequence[EvidenceQuote],
    ) -> SemanticVerdict: ...


def evaluate_claim_semantics(
    *,
    claim: str,
    evidence: Sequence[EvidenceQuote],
    evaluator: ClaimSemanticEvaluator,
) -> SemanticVerdict:
    """Evaluate one Claim against all of its bound evidence."""
    return evaluator.evaluate(claim=claim, evidence=evidence)


def _short(value: object, limit: int = 400) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


def _validate_claim(claim: str) -> str:
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim must be a non-empty string")
    return claim.strip()


def _validate_evidence(evidence: Sequence[EvidenceQuote]) -> None:
    citation_ids: list[str] = []
    for item in evidence:
        if not isinstance(item, EvidenceQuote):
            raise ValueError("evidence must contain EvidenceQuote items")
        if not item.citation_id or not item.citation_id.strip():
            raise ValueError("every evidence item needs a citation_id")
        if not isinstance(item.quote, str) or not item.quote.strip():
            raise ValueError(
                f"evidence {item.citation_id} has an empty quote"
            )
        citation_ids.append(item.citation_id)
    if len(set(citation_ids)) != len(citation_ids):
        raise ValueError("evidence citation IDs must be unique")


def _no_evidence_verdict(
    *,
    evaluator: str,
    model_version: str,
    evidence_count: int = 0,
) -> SemanticVerdict:
    return SemanticVerdict(
        label="insufficient",
        failed=False,
        failure_reason=None,
        confidence=None,
        evidence_count=evidence_count,
        details={"reason": "no_bound_evidence"},
        evaluator=evaluator,
        model_version=model_version,
    )


# ---------------------------------------------------------------------------
# Chinese NLI (Erlangshen)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NliScore:
    """NLI probabilities for one (premise, hypothesis) pair.

    ``windows`` is the number of evidence windows scored for this pair and
    ``truncated`` is true only when some content could not be covered. The
    bundled Erlangshen scorer splits long premises into windows and reports the
    maximum probability per label across windows, so ``truncated`` stays false
    for normal inputs.
    """

    contradiction: float
    neutral: float
    entailment: float
    windows: int = 1
    truncated: bool = False


NliScorer = Callable[[str, str], NliScore]


class NliModelError(RuntimeError):
    """Raised when the local NLI model or its dependencies are unavailable."""


class NliInputError(ValueError):
    """Raised when a Claim cannot be scored within the model token budget."""


def resolve_hf_model_version(
    model_id: str = NLI_MODEL_ID,
    *,
    hf_home: str | Path | None = None,
) -> str:
    """Return ``model_id@revision`` when the HF cache records a revision."""
    home = Path(
        hf_home
        if hf_home is not None
        else os.environ.get("HF_HOME") or DEFAULT_HF_HOME
    )
    repo_dir = home / "hub" / ("models--" + model_id.replace("/", "--"))
    ref_file = repo_dir / "refs" / "main"
    try:
        revision = ref_file.read_text(encoding="utf-8").strip()
    except OSError:
        return model_id
    if not revision:
        return model_id
    return f"{model_id}@{revision}"


def _check_probability(name: str, value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"NLI probability {name} is not numeric") from exc
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"NLI probability {name} is outside [0, 1]")
    return number


def _normalise_nli_score(score: object) -> NliScore:
    if not isinstance(score, NliScore):
        raise ValueError("NLI scorer must return an NliScore")
    windows = int(score.windows)
    if windows < 1:
        raise ValueError("NLI score windows must be at least 1")
    return NliScore(
        contradiction=_check_probability(
            "contradiction", score.contradiction
        ),
        neutral=_check_probability("neutral", score.neutral),
        entailment=_check_probability("entailment", score.entailment),
        windows=windows,
        truncated=bool(score.truncated),
    )


def _probabilities(score: NliScore) -> dict[str, float]:
    return {
        "contradiction": round(score.contradiction, 6),
        "neutral": round(score.neutral, 6),
        "entailment": round(score.entailment, 6),
    }


_UNIT_SPLIT_RE = re.compile(r"(?<=[。！？；;.!?\n])")


def _split_units(text: str) -> list[str]:
    """Split text into sentence/line units whose concatenation is ``text``."""
    units = [part for part in _UNIT_SPLIT_RE.split(text) if part]
    if units:
        return units
    return [text] if text else []


def _split_prefix_to_fit(
    blob: str,
    *,
    tokens_of: Callable[[str], int],
    budget: int,
) -> tuple[str, str]:
    """Return the longest character prefix that fits in ``budget`` tokens."""
    low, high = 0, len(blob)
    best = 0
    while low <= high:
        middle = (low + high) // 2
        if middle == 0 or tokens_of(blob[:middle]) <= budget:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    if best <= 0:
        return "", blob
    if best >= len(blob):
        return blob, ""
    return blob[:best], blob[best:]


def _pack_windows(
    text: str,
    *,
    tokens_of: Callable[[str], int],
    budget: int,
) -> list[str]:
    """Pack text units into token-bounded windows without dropping content."""
    units = _split_units(text)
    windows: list[str] = []
    current: list[str] = []

    def flush() -> None:
        nonlocal current
        if current:
            windows.append("".join(current))
            current = []

    for unit in units:
        candidate = "".join(current) + unit
        if current and tokens_of(candidate) > budget:
            flush()
            current = [unit]
        else:
            current.append(unit)
        while current and tokens_of("".join(current)) > budget:
            blob = "".join(current)
            left, right = _split_prefix_to_fit(
                blob,
                tokens_of=tokens_of,
                budget=budget,
            )
            if not left:
                raise NliInputError(
                    "evidence cannot fit in the NLI token budget"
                )
            windows.append(left)
            current = [right] if right else []
    flush()
    return [window for window in windows if window]


class _ErlangshenScorer:
    """Real local scorer; imported lazily so tests can inject a fake scorer."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        model: Any,
        label_indices: tuple[int, int, int],
        max_length: int,
        torch_module: Any,
    ) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self._contradiction_index, self._neutral_index, self._entailment_index = (
            label_indices
        )
        self.max_length = max_length
        self.torch = torch_module

    def _tokens(self, text: str) -> int:
        return len(
            self.tokenizer.encode(text, add_special_tokens=False)
        )

    def _score_window(self, premise: str, hypothesis: str) -> tuple[float, float, float]:
        encoded = self.tokenizer.encode(
            premise,
            hypothesis,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with self.torch.no_grad():
            logits = self.model(encoded).logits[0]
        probabilities = self.torch.softmax(logits, dim=-1)
        return (
            float(probabilities[self._contradiction_index]),
            float(probabilities[self._neutral_index]),
            float(probabilities[self._entailment_index]),
        )

    def __call__(self, premise: str, hypothesis: str) -> NliScore:
        claim_tokens = self._tokens(hypothesis)
        budget = self.max_length - claim_tokens - 3
        if budget < 1:
            raise NliInputError(
                "claim consumes the whole NLI token budget: "
                f"{claim_tokens} tokens"
            )
        if self._tokens(premise) <= budget:
            windows = [premise]
        else:
            windows = _pack_windows(
                premise,
                tokens_of=self._tokens,
                budget=budget,
            )
        if not windows:
            raise NliInputError("evidence quote has no content")

        scores = [
            self._score_window(window, hypothesis)
            for window in windows
        ]
        # A window that still needed truncation means content was dropped.
        truncated = any(
            self._tokens(window) > budget for window in windows
        )
        contradiction = max(score[0] for score in scores)
        neutral = max(score[1] for score in scores)
        entailment = max(score[2] for score in scores)
        return NliScore(
            contradiction=contradiction,
            neutral=neutral,
            entailment=entailment,
            windows=len(windows),
            truncated=truncated,
        )


def _load_erlangshen_scorer(
    *,
    model_id: str,
    hf_home: Path,
    local_files_only: bool,
    max_length: int,
) -> _ErlangshenScorer:
    os.environ.setdefault("HF_HOME", str(hf_home))
    try:
        import torch
        from transformers import (
            BertForSequenceClassification,
            BertTokenizer,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        raise NliModelError(
            "transformers/torch are required for the Chinese NLI evaluator: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    try:
        tokenizer = BertTokenizer.from_pretrained(
            model_id,
            local_files_only=local_files_only,
        )
        model = BertForSequenceClassification.from_pretrained(
            model_id,
            local_files_only=local_files_only,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        raise NliModelError(
            f"failed to load {model_id} from HF_HOME={hf_home}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    model.eval()
    id2label = {
        int(index): str(label).upper()
        for index, label in model.config.id2label.items()
    }
    by_name = {label: index for index, label in id2label.items()}
    required = {"CONTRADICTION", "NEUTRAL", "ENTAILMENT"}
    missing = required - set(by_name)
    if missing:
        raise NliModelError(
            "unexpected NLI label mapping "
            f"{sorted(id2label.values())}; missing {sorted(missing)}"
        )
    return _ErlangshenScorer(
        tokenizer=tokenizer,
        model=model,
        label_indices=(
            by_name["CONTRADICTION"],
            by_name["NEUTRAL"],
            by_name["ENTAILMENT"],
        ),
        max_length=max_length,
        torch_module=torch,
    )


class ErlangshenNLIEvaluator:
    """Offline Chinese NLI evaluator for Claim vs. bound evidence.

    Decision rule (fixed before the review-set run):

    1. For every bound evidence quote, score premise=quote vs.
       hypothesis=Claim. Long quotes are split into token-bounded
       sentence/line windows; every window is scored and the per-quote
       probability is the maximum over its windows.
    2. For multi-evidence Claims, also score the concatenation of *all* quotes
       as one joint premise, but only when it fits in a single model window.
       Otherwise the joint pass is skipped and recorded; it is never silently
       truncated.
    3. ``supported`` when at least one per-quote/joint entailment probability
       is >= 0.60 and no contradiction probability is >= 0.60.
       ``contradicted`` when at least one contradiction probability is
       >= 0.60 and no entailment probability is >= 0.60.
       ``insufficient`` when neither reaches 0.60, or when strong entailment
       and strong contradiction both exist (conflicting evidence).
    """

    name = "chinese_nli_erlangshen"

    def __init__(
        self,
        *,
        model_id: str = NLI_MODEL_ID,
        hf_home: str | Path | None = None,
        local_files_only: bool = True,
        max_length: int = NLI_MAX_LENGTH,
        entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
        contradiction_threshold: float = DEFAULT_CONTRADICTION_THRESHOLD,
        scorer: NliScorer | None = None,
        model_version: str | None = None,
    ) -> None:
        if not 32 <= int(max_length) <= NLI_MAX_LENGTH:
            raise ValueError(
                f"max_length must be between 32 and {NLI_MAX_LENGTH}"
            )
        if not 0.0 < float(entailment_threshold) <= 1.0:
            raise ValueError("entailment_threshold must be in (0, 1]")
        if not 0.0 < float(contradiction_threshold) <= 1.0:
            raise ValueError("contradiction_threshold must be in (0, 1]")
        self.model_id = model_id
        resolved_home = (
            Path(hf_home)
            if hf_home is not None
            else Path(os.environ.get("HF_HOME") or DEFAULT_HF_HOME)
        )
        self.hf_home = resolved_home
        self.local_files_only = local_files_only
        self.max_length = int(max_length)
        self.entailment_threshold = float(entailment_threshold)
        self.contradiction_threshold = float(contradiction_threshold)
        self._injected_scorer = scorer
        self._scorer: NliScorer | None = None
        self._load_error: str | None = None
        if model_version is not None:
            self.model_version = model_version
        elif scorer is not None:
            self.model_version = "fake-nli-scorer"
        else:
            self.model_version = resolve_hf_model_version(
                model_id,
                hf_home=resolved_home,
            )

    def _get_scorer(self) -> NliScorer:
        if self._injected_scorer is not None:
            return self._injected_scorer
        if self._scorer is not None:
            return self._scorer
        if self._load_error is not None:
            raise NliModelError(self._load_error)
        try:
            scorer = _load_erlangshen_scorer(
                model_id=self.model_id,
                hf_home=self.hf_home,
                local_files_only=self.local_files_only,
                max_length=self.max_length,
            )
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {_short(exc, 600)}"
            raise NliModelError(self._load_error) from exc
        self._scorer = scorer
        return scorer

    def _failed(
        self,
        reason: str,
        *,
        evidence_count: int,
    ) -> SemanticVerdict:
        return SemanticVerdict(
            label=None,
            failed=True,
            failure_reason=_short(reason, 500),
            confidence=None,
            evidence_count=evidence_count,
            details={},
            evaluator=self.name,
            model_version=self.model_version,
        )

    def evaluate(
        self,
        *,
        claim: str,
        evidence: Sequence[EvidenceQuote],
    ) -> SemanticVerdict:
        evidence = tuple(evidence)
        try:
            claim_text = _validate_claim(claim)
            _validate_evidence(evidence)
        except ValueError as exc:
            return self._failed(
                f"invalid_input: {exc}",
                evidence_count=len(evidence),
            )

        if not evidence:
            return _no_evidence_verdict(
                evaluator=self.name,
                model_version=self.model_version,
                evidence_count=0,
            )

        try:
            scorer = self._get_scorer()
            per_evidence: list[tuple[EvidenceQuote, NliScore]] = []
            for item in evidence:
                score = _normalise_nli_score(scorer(item.quote, claim_text))
                per_evidence.append((item, score))

            joint: NliScore | None = None
            joint_details: dict[str, Any]
            if len(evidence) > 1:
                joint_premise = "\n\n".join(
                    item.quote for item in evidence
                )
                joint_score = _normalise_nli_score(
                    scorer(joint_premise, claim_text)
                )
                if joint_score.truncated or joint_score.windows > 1:
                    joint_details = {
                        "used": False,
                        "reason": "joint_premise_exceeds_token_budget",
                        "windows": joint_score.windows,
                        "truncated": joint_score.truncated,
                    }
                else:
                    joint = joint_score
                    joint_details = {
                        "used": True,
                        "windows": joint_score.windows,
                        "truncated": False,
                        "probabilities": _probabilities(joint_score),
                    }
            else:
                joint_details = {
                    "used": False,
                    "reason": "single_evidence",
                }

            entailment_probs = [score.entailment for _, score in per_evidence]
            contradiction_probs = [
                score.contradiction for _, score in per_evidence
            ]
            neutral_probs = [score.neutral for _, score in per_evidence]
            if joint is not None:
                entailment_probs.append(joint.entailment)
                contradiction_probs.append(joint.contradiction)
                neutral_probs.append(joint.neutral)

            strong_entailment = [
                probability >= self.entailment_threshold
                for probability in entailment_probs
            ]
            strong_contradiction = [
                probability >= self.contradiction_threshold
                for probability in contradiction_probs
            ]
            has_entailment = any(strong_entailment)
            has_contradiction = any(strong_contradiction)
            best_entailment = max(entailment_probs)
            best_contradiction = max(contradiction_probs)

            if has_entailment and has_contradiction:
                label: SemanticLabel = "insufficient"
                reason = "evidence_conflict"
                confidence = min(best_entailment, best_contradiction)
            elif has_contradiction:
                label = "contradicted"
                reason = "contradiction_threshold_met"
                confidence = best_contradiction
            elif has_entailment:
                label = "supported"
                reason = "entailment_threshold_met"
                confidence = best_entailment
            else:
                label = "insufficient"
                reason = "no_threshold_met"
                confidence = max(neutral_probs) if neutral_probs else 0.0
        except Exception as exc:
            return self._failed(
                f"nli_error: {type(exc).__name__}: {exc}",
                evidence_count=len(evidence),
            )

        evidence_details: list[dict[str, Any]] = []
        for index, (item, score) in enumerate(per_evidence):
            evidence_details.append(
                {
                    "citation_id": item.citation_id,
                    "windows": score.windows,
                    "truncated": score.truncated,
                    "probabilities": _probabilities(score),
                    "strong_entailment": strong_entailment[index],
                    "strong_contradiction": strong_contradiction[index],
                }
            )
        details: dict[str, Any] = {
            "reason": reason,
            "evidence": evidence_details,
            "joint": joint_details,
            "best_entailment": round(best_entailment, 6),
            "best_contradiction": round(best_contradiction, 6),
            "evidence_conflict": bool(
                has_entailment and has_contradiction
            ),
        }
        if any(score.truncated for _, score in per_evidence):
            details["input_truncated"] = True

        return SemanticVerdict(
            label=label,
            failed=False,
            failure_reason=None,
            confidence=round(float(confidence), 6),
            evidence_count=len(evidence),
            details=details,
            evaluator=self.name,
            model_version=self.model_version,
        )


# ---------------------------------------------------------------------------
# Restricted LLM judge (DeepSeek)
# ---------------------------------------------------------------------------


JUDGE_SYSTEM_PROMPT = """你是 EvidenceLab 离线 Claim 语义支持度评测的受限裁判。
你只能依据用户消息中给出的“绑定证据”判断 Claim 的语义支持度，禁止使用任何外部知识、常识或未提供的资料。
你会收到一条 Claim 和它的全部绑定证据（每条带编号，如 [C1]）。必须逐条阅读全部证据后再判断，不能只看其中一条。

标签定义（只能三选一）：
- supported：全部绑定证据联合起来能够蕴含 Claim 的核心断言，且没有任何绑定证据与 Claim 冲突。
- contradicted：绑定证据明确否定 Claim 的核心断言（包括数字、数量、否定词、条件或结论被证据直接否定），且不存在同时明确支持该 Claim 的证据。
- insufficient：证据不足以判定 Claim 真伪（例如证据未提及该信息、缺少必要条件、需要外部知识，或证据只部分相关）；或者绑定证据之间相互冲突（有的明确支持 Claim、有的明确否定 Claim），此时不得静默采信一方，必须判 insufficient 并在 reason 中说明冲突。

判定规则：
1. 多段证据必须全部纳入判断，不得只看其中一条。
2. Claim 中只要包含一个被证据明确否定的关键断言（例如数字或条件被改错、把“不是”写成“是”、把“不能”写成“能”），判 contradicted。
3. Claim 省略证据中的限制条件、把“可能/概率”写成“必然/一定”、把示例写成强制要求时：若证据明确否定该说法，判 contradicted；若证据没有明确否定也没有明确支持，判 insufficient。
4. 绑定证据之间相互冲突（同时有明确支持与明确否定 Claim 的证据）时判 insufficient，并说明冲突。
5. 不得用“通常认为”“业界如此”“常识”等外部知识补全证据；证据没写的具体数值、默认值、协议名、实现细节不能当作已知。
6. 只依据绑定证据；证据与本 Claim 无关时判 insufficient。

只输出一个 JSON 对象，不要输出 Markdown 代码块或任何额外文字。字段必须且只能有 label、reason、evidence_ids 三个：
{"label": "supported|contradicted|insufficient", "reason": "一句中文理由，指出决定性的证据内容", "evidence_ids": ["C1"]}
evidence_ids 是决定性证据的编号数组，只能使用输入中出现的编号；判 supported 或 contradicted 时至少列出 1 个；判 insufficient 时列出相关证据编号，没有可列时用 []。"""


class JudgeOutputError(ValueError):
    """Raised when a judge response violates the strict label schema."""


@dataclass(frozen=True, slots=True)
class JudgeDecision:
    label: SemanticLabel
    reason: str
    evidence_ids: tuple[str, ...]


def _strip_code_fence(content: str) -> str:
    normalized = content.strip()
    if not normalized.startswith("```"):
        return normalized
    lines = normalized.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_judge_payload(
    content: str,
    *,
    valid_evidence_ids: Sequence[str],
) -> JudgeDecision:
    """Parse and strictly validate the judge JSON label schema."""
    normalized = _strip_code_fence(content)
    try:
        payload = json.loads(normalized)
    except json.JSONDecodeError as exc:
        raise JudgeOutputError("not_valid_json") from exc
    if not isinstance(payload, dict):
        raise JudgeOutputError("not_a_json_object")

    expected_keys = {"label", "reason", "evidence_ids"}
    actual_keys = set(payload)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise JudgeOutputError(
            f"schema_mismatch: missing={missing}; extra={extra}"
        )

    label = payload["label"]
    if not isinstance(label, str) or label not in SEMANTIC_LABELS:
        raise JudgeOutputError("invalid_label")
    reason = payload["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise JudgeOutputError("empty_reason")
    evidence_ids = payload["evidence_ids"]
    if not isinstance(evidence_ids, list) or any(
        not isinstance(item, str) for item in evidence_ids
    ):
        raise JudgeOutputError("invalid_evidence_ids")
    if len(set(evidence_ids)) != len(evidence_ids):
        raise JudgeOutputError("duplicate_evidence_ids")
    valid = set(valid_evidence_ids)
    unknown = [item for item in evidence_ids if item not in valid]
    if unknown:
        raise JudgeOutputError(
            "unknown_evidence_ids:" + ",".join(unknown)
        )
    if label in ("supported", "contradicted") and not evidence_ids:
        raise JudgeOutputError("missing_decisive_evidence")
    return JudgeDecision(
        label=label,  # type: ignore[arg-type]
        reason=reason.strip(),
        evidence_ids=tuple(evidence_ids),
    )


def build_judge_user_prompt(
    claim: str,
    evidence: Sequence[EvidenceQuote],
) -> str:
    """Build the judge prompt with *all* bound evidence quotes included."""
    blocks: list[str] = []
    for item in evidence:
        header = f"[{item.citation_id}]"
        if item.chunk_id:
            header += f" chunk_id={item.chunk_id}"
        blocks.append(header + "\n" + item.quote)
    return "\n".join(
        [
            "Claim：",
            claim,
            "",
            f"绑定证据（共 {len(evidence)} 条，必须全部阅读并纳入判断）：",
            "",
            "\n\n".join(blocks),
            "",
            "请严格按系统消息要求，只输出一个 JSON 对象。",
        ]
    )


class RestrictedLLMJudge:
    """Restricted DeepSeek judge with a strict JSON label schema.

    The judge receives only the Claim and every bound evidence quote. Token
    usage and estimated cost come from the configured settings exactly like
    the online answer path. Any call/parse/schema failure is reported as a
    failed verdict and is not counted as one of the three labels.
    """

    name = "restricted_llm_judge"

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: CompletionClient | None = None,
        model_version: str | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        if model_version is not None:
            self.model_version = model_version
        elif client is not None:
            self.model_version = str(
                getattr(client, "model_name", client.__class__.__name__)
            )
        else:
            self.model_version = (
                settings or get_settings()
            ).llm_model

    def _resolve_settings(self) -> Settings:
        if self._settings is None:
            self._settings = get_settings()
        return self._settings

    def _resolve_client(self) -> CompletionClient:
        if self._client is None:
            self._client = DeepSeekClient(self._resolve_settings())
        return self._client

    def _failed(
        self,
        reason: str,
        *,
        evidence_count: int,
        token_usage: TokenUsage | None = None,
        estimated_cost: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> SemanticVerdict:
        return SemanticVerdict(
            label=None,
            failed=True,
            failure_reason=_short(reason, 500),
            confidence=None,
            evidence_count=evidence_count,
            token_usage=token_usage,
            estimated_cost=estimated_cost,
            details=details or {},
            evaluator=self.name,
            model_version=self.model_version,
        )

    def evaluate(
        self,
        *,
        claim: str,
        evidence: Sequence[EvidenceQuote],
    ) -> SemanticVerdict:
        evidence = tuple(evidence)
        try:
            claim_text = _validate_claim(claim)
            _validate_evidence(evidence)
        except ValueError as exc:
            return self._failed(
                f"invalid_input: {exc}",
                evidence_count=len(evidence),
            )

        if not evidence:
            return _no_evidence_verdict(
                evaluator=self.name,
                model_version=self.model_version,
                evidence_count=0,
            )

        user_prompt = build_judge_user_prompt(claim_text, evidence)
        try:
            client = self._resolve_client()
            completion: LLMCompletion = client.complete(
                system_prompt=JUDGE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
        except Exception as exc:
            return self._failed(
                f"judge_call_error: {type(exc).__name__}: {exc}",
                evidence_count=len(evidence),
            )

        settings = self._resolve_settings()
        token_usage = completion.token_usage(settings)
        estimated_cost = float(token_usage.estimated_cost)
        details: dict[str, Any] = {
            "model": self.model_version,
            "prompt_evidence_ids": [
                item.citation_id for item in evidence
            ],
            "token_usage": token_usage.model_dump(),
            "estimated_cost": estimated_cost,
        }
        try:
            decision = parse_judge_payload(
                completion.content,
                valid_evidence_ids=[
                    item.citation_id for item in evidence
                ],
            )
        except JudgeOutputError as exc:
            details["raw_content"] = _short(completion.content, 4000)
            return self._failed(
                f"invalid_judge_output: {exc}",
                evidence_count=len(evidence),
                token_usage=token_usage,
                estimated_cost=estimated_cost,
                details=details,
            )

        details["reason"] = decision.reason
        details["evidence_ids"] = list(decision.evidence_ids)
        return SemanticVerdict(
            label=decision.label,
            failed=False,
            failure_reason=None,
            confidence=None,
            evidence_count=len(evidence),
            token_usage=token_usage,
            estimated_cost=estimated_cost,
            details=details,
            evaluator=self.name,
            model_version=self.model_version,
        )


# ---------------------------------------------------------------------------
# Deterministic body-coverage / omission audit
# ---------------------------------------------------------------------------


_CITATION_MARKER_RE = re.compile(r"\[C\d+\]")
_WHITESPACE_RE = re.compile(r"[\s\u3000]+")
_COVERAGE_STRIP_RE = re.compile(
    r"[，。、；：！？,.;:!?\"“”‘’（）()《》\[\]{}—\-–_/\\|>#*]"
)


def strip_citation_markers(text: str) -> str:
    return _CITATION_MARKER_RE.sub("", text)


def normalize_for_coverage(text: str) -> str:
    """Normalize text for deterministic body-coverage comparison."""
    value = strip_citation_markers(text)
    value = value.replace("`", "")
    value = unicodedata.normalize("NFKC", value).casefold()
    value = _WHITESPACE_RE.sub("", value)
    value = _COVERAGE_STRIP_RE.sub("", value)
    return value


def _bigrams(value: str) -> set[str]:
    if len(value) > 1:
        return {value[index : index + 2] for index in range(len(value) - 1)}
    return {value} if value else set()


def character_bigram_coverage(claim_text: str, answer_text: str) -> float:
    """Share of the normalized Claim bigrams also present in the answer."""
    claim_bigrams = _bigrams(normalize_for_coverage(claim_text))
    if not claim_bigrams:
        return 0.0
    answer_bigrams = _bigrams(normalize_for_coverage(answer_text))
    return len(claim_bigrams & answer_bigrams) / len(claim_bigrams)


@dataclass(frozen=True, slots=True)
class ClaimBodyItem:
    claim_id: str
    text: str
    citation_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClaimBodyCoverage:
    claim_id: str
    text: str
    in_body_exact: bool
    bigram_coverage: float
    covered: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "text": self.text,
            "in_body_exact": self.in_body_exact,
            "bigram_coverage": round(self.bigram_coverage, 6),
            "covered": self.covered,
        }


@dataclass(frozen=True, slots=True)
class BodyCoverageAudit:
    claims: tuple[ClaimBodyCoverage, ...]
    omitted_claim_ids: tuple[str, ...]
    threshold: float
    body_citation_ids: tuple[str, ...]
    claim_citation_ids: tuple[str, ...]
    marker_set_matches: bool

    @property
    def all_covered(self) -> bool:
        return not self.omitted_claim_ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "marker_set_matches": self.marker_set_matches,
            "body_citation_ids": list(self.body_citation_ids),
            "claim_citation_ids": list(self.claim_citation_ids),
            "omitted_claim_ids": list(self.omitted_claim_ids),
            "all_covered": self.all_covered,
            "claims": [claim.to_dict() for claim in self.claims],
        }


def claim_body_items(
    claims: Sequence[Claim | ClaimBodyItem | Mapping[str, Any]],
) -> list[ClaimBodyItem]:
    """Normalize V1 Claims or baseline JSON payloads for the body audit."""
    items: list[ClaimBodyItem] = []
    for index, claim in enumerate(claims, start=1):
        if isinstance(claim, ClaimBodyItem):
            items.append(claim)
        elif isinstance(claim, Claim):
            citation_ids = tuple(
                dict.fromkeys(link.citation_id for link in claim.evidence)
            )
            items.append(
                ClaimBodyItem(
                    claim_id=claim.claim_id,
                    text=claim.text,
                    citation_ids=citation_ids,
                )
            )
        elif isinstance(claim, Mapping):
            claim_id = str(claim.get("claim_id") or f"claim_{index}")
            text = str(claim.get("text", ""))
            raw_links = claim.get("evidence") or []
            citation_ids = tuple(
                dict.fromkeys(
                    str(link.get("citation_id"))
                    for link in raw_links
                    if isinstance(link, Mapping) and link.get("citation_id")
                )
            )
            items.append(
                ClaimBodyItem(
                    claim_id=claim_id,
                    text=text,
                    citation_ids=citation_ids,
                )
            )
        else:
            raise TypeError(
                "claims must be Claim, ClaimBodyItem, or mapping items"
            )
    return items


def audit_answer_body_coverage(
    answer: str,
    claims: Sequence[Claim | ClaimBodyItem | Mapping[str, Any]],
    *,
    threshold: float = DEFAULT_COVERAGE_THRESHOLD,
) -> BodyCoverageAudit:
    """Audit whether every Claim's content appears in the answer body.

    This is a deterministic, normalization-based coverage check. It detects
    Claims whose *citation markers* are consistent with the answer but whose
    *content* is missing from the answer body. V1's structural checker does
    not perform this check; see ``docs/claim-contract.md``.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("coverage threshold must be in [0, 1]")
    items = claim_body_items(claims)
    answer_normalized = normalize_for_coverage(answer)
    body_citation_ids = tuple(
        dict.fromkeys(
            marker.strip("[]")
            for marker in _CITATION_MARKER_RE.findall(answer)
        )
    )
    claim_citation_ids = tuple(
        dict.fromkeys(
            citation_id
            for item in items
            for citation_id in item.citation_ids
        )
    )
    coverages: list[ClaimBodyCoverage] = []
    for item in items:
        normalized_claim = normalize_for_coverage(item.text)
        in_body_exact = bool(normalized_claim) and (
            normalized_claim in answer_normalized
        )
        coverage = character_bigram_coverage(item.text, answer)
        covered = in_body_exact or coverage >= threshold
        coverages.append(
            ClaimBodyCoverage(
                claim_id=item.claim_id,
                text=item.text,
                in_body_exact=in_body_exact,
                bigram_coverage=coverage,
                covered=covered,
            )
        )
    omitted = tuple(
        coverage.claim_id
        for coverage in coverages
        if not coverage.covered
    )
    return BodyCoverageAudit(
        claims=tuple(coverages),
        omitted_claim_ids=omitted,
        threshold=threshold,
        body_citation_ids=body_citation_ids,
        claim_citation_ids=claim_citation_ids,
        marker_set_matches=set(body_citation_ids)
        == set(claim_citation_ids),
    )
