"""Evidence-constrained answer generation and citation validation."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
from time import perf_counter
from typing import Any, Callable, NoReturn
from uuid import uuid4

from app.config import Settings
from app.evidence import ClaimEvidenceChecker, ParsedClaim
from app.evidence_gate import evaluate_evidence_gate, mark_model_called
from app.llm import CompletionClient, DeepSeekClient, LLMError
from app.metadata_store import MetadataStore
from app.models import (
    AnswerResponse,
    Claim,
    Citation,
    RetrievalHit,
    RetrievalTrace,
    TokenUsage,
)
from app.retrieval import RetrievalService

INSUFFICIENT_EVIDENCE_ANSWER = "现有资料不足以回答该问题。"

ProgressCallback = Callable[[str, str, dict[str, Any]], None]


class AnswerCancelled(RuntimeError):
    """Raised when a streaming request is cancelled or disconnected."""

    def __init__(self, trace_id: str | None = None) -> None:
        super().__init__("answer request cancelled")
        self.trace_id = trace_id


@dataclass(frozen=True, slots=True)
class PreparedAnswer:
    """Retrieval + gate result before any answer-model call."""

    trace: RetrievalTrace
    gate: dict[str, Any] | None
    early_response: AnswerResponse | None
    started_at: float


def _emit(
    progress: ProgressCallback | None,
    stage: str,
    status: str,
    extra: dict[str, Any] | None = None,
) -> None:
    if progress is None:
        return
    try:
        progress(stage, status, extra or {})
    except Exception:
        pass

SYSTEM_PROMPT = """你是一个证据约束的检索问答助手。
只能依据用户消息中提供的证据回答，不能使用外部知识补充事实。
回答必须返回 JSON 对象，格式如下：
{"answer": "回答正文", "claims": [{"text": "一条事实性 Claim", "citation_ids": ["C1"]}]}

规则：
1. 每一个事实性回答都必须在正文中标注对应的证据编号，如 [C1]。
2. claims 中的每一条只能是事实性 Claim，不能把过渡句拆成没有证据的 Claim。
3. citation_ids 只能使用上下文中实际存在的编号，且不能编造。
4. answer 中出现的所有 [Cx] 必须完整出现在 claims.citation_ids 中，且不能多也不能少。
5. 如果证据不足、相互冲突或无法支持结论，返回：
   {"answer": "现有资料不足以回答该问题。", "claims": []}
6. 不要输出 JSON 之外的文字，不要输出 Markdown 代码块。
"""


class AnswerService:
    """Retrieve evidence, ask DeepSeek, and validate returned citations."""

    def __init__(
        self,
        *,
        settings: Settings,
        retrieval_service: RetrievalService,
        metadata_store: MetadataStore,
        llm_client: CompletionClient | None = None,
    ) -> None:
        self.settings = settings
        self.retrieval_service = retrieval_service
        self.metadata_store = metadata_store
        self.llm_client = llm_client
        self.evidence_checker = ClaimEvidenceChecker(
            chunk_lookup=metadata_store.get_chunk
        )
        self.last_trace_id: str | None = None

    def prepare(
        self,
        query: str,
        *,
        top_k: int | None = None,
        progress: ProgressCallback | None = None,
        cancel_check: Callable[[], bool] | None = None,
        queue_ms: float = 0.0,
        persist_retrieval: bool = False,
    ) -> PreparedAnswer:
        """Retrieve and apply the evidence gate without calling the LLM."""
        # The request's end-to-end clock includes time spent waiting in the
        # bounded request queue; ``timings_ms['queue']`` records it separately.
        started_at = perf_counter() - max(0.0, float(queue_ms)) / 1000.0
        retrieve_kwargs: dict[str, Any] = {
            "top_k": top_k,
            "persist": persist_retrieval,
        }
        try:
            parameters = inspect.signature(
                self.retrieval_service.retrieve
            ).parameters
        except (TypeError, ValueError):
            parameters = {}
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if accepts_kwargs or "queue_ms" in parameters:
            retrieve_kwargs["queue_ms"] = queue_ms
        if accepts_kwargs or "progress" in parameters:
            retrieve_kwargs["progress"] = progress
        trace = self.retrieval_service.retrieve(query, **retrieve_kwargs)
        self.last_trace_id = trace.trace_id
        if cancel_check is not None and cancel_check():
            self._cancel(trace, None, started_at, progress)

        _emit(progress, "gate", "started", {"trace_id": trace.trace_id})
        gate_started = perf_counter()
        gate = evaluate_evidence_gate(trace, self.settings)
        gate_ms = (perf_counter() - gate_started) * 1000.0
        timings = dict(trace.timings_ms or trace.config.get("timings_ms", {}))
        timings["evidence_gate"] = gate_ms
        if queue_ms and "queue" not in timings:
            timings["queue"] = float(queue_ms)
        trace = trace.model_copy(
            update={
                "timings_ms": timings,
                "config": {**trace.config, "timings_ms": timings},
            }
        )
        _emit(
            progress,
            "gate",
            "completed",
            {
                "elapsed_ms": gate_ms,
                "decision": gate["decision"] if gate else "disabled",
                "trace_id": trace.trace_id,
            },
        )

        if not trace.selected_hits:
            return PreparedAnswer(
                trace=trace,
                gate=gate,
                early_response=self._save_result(
                    trace=trace,
                    answer=INSUFFICIENT_EVIDENCE_ANSWER,
                    citations=[],
                    claims=[],
                    trace_claims=[],
                    token_usage=TokenUsage(),
                    errors=trace.errors + ["insufficient_evidence"],
                    latencies=timings,
                    started_at=started_at,
                    evidence_gate=gate,
                    progress=progress,
                ),
                started_at=started_at,
            )

        if gate is not None and gate["decision"] == "refuse":
            # The fixed refusal is a normal gate outcome, not a runtime error:
            # no answer model call, no tokens, no Claims or citations.
            return PreparedAnswer(
                trace=trace,
                gate=gate,
                early_response=self._save_result(
                    trace=trace,
                    answer=INSUFFICIENT_EVIDENCE_ANSWER,
                    citations=[],
                    claims=[],
                    trace_claims=[],
                    token_usage=TokenUsage(),
                    errors=trace.errors,
                    latencies=timings,
                    started_at=started_at,
                    evidence_gate=gate,
                    progress=progress,
                ),
                started_at=started_at,
            )

        return PreparedAnswer(
            trace=trace,
            gate=gate,
            early_response=None,
            started_at=started_at,
        )

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        progress: ProgressCallback | None = None,
        cancel_check: Callable[[], bool] | None = None,
        queue_ms: float = 0.0,
    ) -> AnswerResponse:
        """Answer a query with chunk-level citations and one full trace."""
        prepared = self.prepare(
            query,
            top_k=top_k,
            progress=progress,
            cancel_check=cancel_check,
            queue_ms=queue_ms,
        )
        if prepared.early_response is not None:
            return prepared.early_response
        if cancel_check is not None and cancel_check():
            self._cancel(
                prepared.trace,
                prepared.gate,
                prepared.started_at,
                progress,
            )

        gate = prepared.gate
        if gate is not None:
            gate = mark_model_called(gate, called=True)

        _emit(
            progress,
            "generate",
            "started",
            {"trace_id": prepared.trace.trace_id},
        )
        llm_started = perf_counter()
        try:
            completion = self._resolve_llm_client().complete(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=self._build_user_prompt(prepared.trace),
            )
        except LLMError as exc:
            timings = dict(
                prepared.trace.timings_ms
                or prepared.trace.config.get("timings_ms", {})
            )
            timings["llm_generation"] = (
                perf_counter() - llm_started
            ) * 1000.0
            timings["total"] = (
                perf_counter() - prepared.started_at
            ) * 1000.0
            failed_trace = prepared.trace.model_copy(
                update={
                    "latency_ms": timings["total"],
                    "errors": prepared.trace.errors + [f"llm_error:{exc}"],
                    "evidence_gate": gate,
                    "timings_ms": timings,
                    "config": {
                        **prepared.trace.config,
                        "timings_ms": timings,
                    },
                }
            )
            _emit(
                progress,
                "generate",
                "failed",
                {"error": str(exc), "trace_id": prepared.trace.trace_id},
            )
            self.metadata_store.save_trace(failed_trace)
            raise

        llm_ms = (perf_counter() - llm_started) * 1000.0
        _emit(
            progress,
            "generate",
            "completed",
            {"elapsed_ms": llm_ms, "trace_id": prepared.trace.trace_id},
        )
        if cancel_check is not None and cancel_check():
            self._cancel(
                prepared.trace,
                gate,
                prepared.started_at,
                progress,
                token_usage=completion.token_usage(self.settings),
                extra_timings={"llm_generation": llm_ms},
            )
        return self.finalize(
            prepared,
            completion,
            llm_ms=llm_ms,
            progress=progress,
            gate=gate,
        )

    def finalize(
        self,
        prepared: PreparedAnswer,
        completion: Any,
        *,
        llm_ms: float = 0.0,
        progress: ProgressCallback | None = None,
        gate: dict[str, Any] | None = None,
    ) -> AnswerResponse:
        """Validate a completion, build citations and persist one trace."""
        trace = prepared.trace
        if gate is None:
            gate = prepared.gate
        started_at = prepared.started_at
        timings = dict(trace.timings_ms or trace.config.get("timings_ms", {}))
        timings["llm_generation"] = float(llm_ms)
        token_usage = completion.token_usage(self.settings)

        _emit(progress, "validate", "started", {"trace_id": trace.trace_id})
        validation_started = perf_counter()
        try:
            answer, parsed_claims = _parse_model_payload(completion.content)
        except ValueError as exc:
            timings["claim_validation"] = (
                perf_counter() - validation_started
            ) * 1000.0
            _emit(
                progress,
                "validate",
                "failed",
                {
                    "error": str(exc),
                    "trace_id": trace.trace_id,
                },
            )
            return self._save_result(
                trace=trace,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                citations=[],
                claims=[],
                trace_claims=[],
                token_usage=token_usage,
                errors=trace.errors + [f"invalid_model_response:{exc}"],
                latencies=timings,
                started_at=started_at,
                evidence_gate=gate,
                progress=progress,
            )

        checked = self.evidence_checker.check(
            answer=answer,
            parsed_claims=parsed_claims,
            selected_hits=trace.selected_hits,
            is_refusal=answer == INSUFFICIENT_EVIDENCE_ANSWER,
        )
        timings["claim_validation"] = (
            perf_counter() - validation_started
        ) * 1000.0
        _emit(
            progress,
            "validate",
            "completed" if checked.is_valid else "failed",
            {
                "elapsed_ms": timings["claim_validation"],
                "valid": checked.is_valid,
                "errors": checked.errors,
                "trace_id": trace.trace_id,
            },
        )
        if not checked.is_valid:
            return self._save_result(
                trace=trace,
                answer=INSUFFICIENT_EVIDENCE_ANSWER,
                citations=[],
                claims=[],
                trace_claims=checked.claims,
                token_usage=token_usage,
                errors=trace.errors + checked.errors,
                latencies=timings,
                started_at=started_at,
                evidence_gate=gate,
                progress=progress,
            )

        if answer == INSUFFICIENT_EVIDENCE_ANSWER:
            return self._save_result(
                trace=trace,
                answer=answer,
                citations=[],
                claims=[],
                trace_claims=[],
                token_usage=token_usage,
                errors=trace.errors,
                latencies=timings,
                started_at=started_at,
                evidence_gate=gate,
                progress=progress,
            )

        selected_by_id = {
            f"C{index}": hit
            for index, hit in enumerate(trace.selected_hits, start=1)
        }
        citations = [
            self._build_citation(citation_id, selected_by_id[citation_id])
            for citation_id in checked.citation_ids
        ]
        return self._save_result(
            trace=trace,
            answer=answer,
            citations=citations,
            claims=checked.claims,
            trace_claims=checked.claims,
            token_usage=token_usage,
            errors=trace.errors,
            latencies=timings,
            started_at=started_at,
            evidence_gate=gate,
            progress=progress,
        )

    def record_llm_failure(
        self,
        prepared: PreparedAnswer,
        *,
        gate: dict[str, Any] | None,
        llm_ms: float,
        error: Exception,
        progress: ProgressCallback | None = None,
    ) -> NoReturn:
        """Persist a failed generation trace and re-raise the LLM error."""
        timings = dict(
            prepared.trace.timings_ms
            or prepared.trace.config.get("timings_ms", {})
        )
        timings["llm_generation"] = float(llm_ms)
        timings["total"] = (
            perf_counter() - prepared.started_at
        ) * 1000.0
        failed_trace = prepared.trace.model_copy(
            update={
                "latency_ms": timings["total"],
                "errors": prepared.trace.errors + [f"llm_error:{error}"],
                "evidence_gate": gate,
                "timings_ms": timings,
                "config": {
                    **prepared.trace.config,
                    "timings_ms": timings,
                },
            }
        )
        _emit(
            progress,
            "generate",
            "failed",
            {"error": str(error), "trace_id": prepared.trace.trace_id},
        )
        self.metadata_store.save_trace(failed_trace)
        raise error

    def _cancel(
        self,
        trace: RetrievalTrace,
        gate: dict[str, Any] | None,
        started_at: float,
        progress: ProgressCallback | None,
        *,
        token_usage: TokenUsage | None = None,
        extra_timings: dict[str, float] | None = None,
    ) -> NoReturn:
        timings = dict(trace.timings_ms or trace.config.get("timings_ms", {}))
        if extra_timings:
            timings.update(extra_timings)
        timings["total"] = (perf_counter() - started_at) * 1000.0
        cancelled_trace = trace.model_copy(
            update={
                "latency_ms": timings["total"],
                "errors": trace.errors + ["request_cancelled"],
                "evidence_gate": gate,
                "token_usage": token_usage or TokenUsage(),
                "timings_ms": timings,
                "config": {**trace.config, "timings_ms": timings},
            }
        )
        self.metadata_store.save_trace(cancelled_trace)
        _emit(
            progress,
            "cancelled",
            "completed",
            {"trace_id": trace.trace_id},
        )
        raise AnswerCancelled(trace.trace_id)

    def _build_user_prompt(self, trace: RetrievalTrace) -> str:
        context_blocks = []
        for index, hit in enumerate(trace.selected_hits, start=1):
            heading = " > ".join(hit.chunk.heading_path) or "(none)"
            source = str(hit.metadata.get("source", "(unknown)"))
            context_blocks.append(
                "\n".join(
                    [
                        f"[C{index}] source={source}",
                        f"heading={heading}",
                        (
                            "char_range="
                            f"[{hit.chunk.start_char}, {hit.chunk.end_char})"
                        ),
                        "text:",
                        hit.chunk.text,
                    ]
                )
            )

        return "\n\n".join(
            [
                f"问题：{trace.query}",
                "证据：",
                "\n\n".join(context_blocks),
            ]
        )

    def _resolve_llm_client(self) -> CompletionClient:
        if self.llm_client is None:
            self.llm_client = DeepSeekClient(self.settings)
        return self.llm_client

    def _build_citation(
        self,
        citation_id: str,
        hit: RetrievalHit,
    ) -> Citation:
        source = str(hit.metadata.get("source", ""))
        if not source:
            document = self.metadata_store.get_document(
                hit.chunk.document_id
            )
            if document is None:
                raise ValueError(
                    f"citation chunk has no document: {hit.chunk.chunk_id}"
                )
            source = document.source

        return Citation(
            citation_id=citation_id,
            chunk_id=hit.chunk.chunk_id,
            source=source,
            heading_path=hit.chunk.heading_path,
            quote=hit.chunk.text,
            start_char=hit.chunk.start_char,
            end_char=hit.chunk.end_char,
            provenance=hit.chunk.provenance,
        )

    def _save_result(
        self,
        *,
        trace: RetrievalTrace,
        answer: str,
        citations: list[Citation],
        claims: list[Claim],
        trace_claims: list[Claim],
        token_usage: TokenUsage,
        errors: list[str],
        latencies: dict[str, float] | None = None,
        started_at: float | None = None,
        evidence_gate: dict[str, object] | None = None,
        progress: ProgressCallback | None = None,
    ) -> AnswerResponse:
        answer_id = f"answer_{uuid4().hex}"
        timings = dict(latencies or {})
        pre_save_total = (
            (perf_counter() - started_at) * 1000.0
            if started_at is not None
            else float(timings.get("total", 0.0))
        )
        _emit(
            progress,
            "persist",
            "started",
            {"trace_id": trace.trace_id},
        )
        persist_started = perf_counter()
        completed_trace = trace.model_copy(
            update={
                "answer_id": answer_id,
                "answer": answer,
                "citations": citations,
                "claims": trace_claims,
                "token_usage": token_usage,
                "errors": errors,
                "latency_ms": pre_save_total,
                "model": self._model_name,
                "evidence_gate": evidence_gate,
                "timings_ms": timings,
                "config": {**trace.config, "timings_ms": timings},
            }
        )
        self.metadata_store.save_trace(completed_trace)
        timings["persistence"] = (
            perf_counter() - persist_started
        ) * 1000.0
        total = pre_save_total + timings["persistence"]
        timings["total"] = total
        completed_trace = completed_trace.model_copy(
            update={
                "latency_ms": total,
                "timings_ms": timings,
                "config": {**completed_trace.config, "timings_ms": timings},
            }
        )
        # Second write records the exact persistence/total timing in the
        # canonical trace; the first write already made the answer durable.
        self.metadata_store.save_trace(completed_trace)
        _emit(
            progress,
            "persist",
            "completed",
            {
                "elapsed_ms": timings["persistence"],
                "trace_id": trace.trace_id,
                "answer_id": answer_id,
            },
        )
        return AnswerResponse(
            answer_id=answer_id,
            query=trace.query,
            answer=answer,
            citations=citations,
            claims=claims,
            trace_id=trace.trace_id,
            model=self._model_name,
            latency_ms=total,
            token_usage=token_usage,
            evidence_gate=evidence_gate,
            timings_ms=timings,
        )

    @property
    def _model_name(self) -> str:
        if self.llm_client is None:
            return self.settings.llm_model
        return self.llm_client.model_name


def _parse_model_payload(content: str) -> tuple[str, list[ParsedClaim]]:
    normalized = content.strip()
    if normalized.startswith("```"):
        lines = normalized.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        normalized = "\n".join(lines).strip()

    try:
        payload = json.loads(normalized)
    except json.JSONDecodeError as exc:
        raise ValueError("model output is not valid JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("model output must be a JSON object")

    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("model output has no non-empty answer")

    raw_claims = payload.get("claims")
    if raw_claims is None:
        return answer.strip(), _parse_legacy_citations(payload)
    if not isinstance(raw_claims, list):
        raise ValueError("model output claims must be a list")

    parsed_claims: list[ParsedClaim] = []
    for index, raw_claim in enumerate(raw_claims, start=1):
        if not isinstance(raw_claim, dict):
            raise ValueError(f"claim {index} must be a JSON object")
        text = raw_claim.get("text")
        citation_ids = raw_claim.get("citation_ids")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"claim {index} has no non-empty text")
        if not isinstance(citation_ids, list) or any(
            not isinstance(citation_id, str)
            for citation_id in citation_ids
        ):
            raise ValueError(
                f"claim {index} citation_ids must be a string list"
            )
        parsed_claims.append(
            ParsedClaim(
                text=text.strip(),
                citation_ids=tuple(dict.fromkeys(citation_ids)),
            )
        )

    return answer.strip(), parsed_claims


def _parse_legacy_citations(payload: dict[str, object]) -> list[ParsedClaim]:
    citations = payload.get("citations")
    if not isinstance(citations, list) or any(
        not isinstance(citation, str) for citation in citations
    ):
        raise ValueError("model output needs claims or a citations list")
    answer = str(payload["answer"]).strip()
    return [
        ParsedClaim(
            text=answer,
            citation_ids=tuple(dict.fromkeys(citations)),
        )
    ]
