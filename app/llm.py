"""DeepSeek chat client with timeout and retry controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

from app.config import Settings
from app.models import TokenUsage


class LLMConfigurationError(ValueError):
    """Raised when the answer model is not configured."""


class LLMError(RuntimeError):
    """Raised when the answer model fails after configured retries."""


@dataclass(frozen=True)
class LLMCompletion:
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def token_usage(self, settings: Settings) -> TokenUsage:
        estimated_cost = (
            self.prompt_tokens
            * settings.llm_input_cost_per_million_tokens
            + self.completion_tokens
            * settings.llm_output_cost_per_million_tokens
        ) / 1_000_000
        return TokenUsage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            estimated_cost=estimated_cost,
        )


class CompletionClient(Protocol):
    model_name: str

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCompletion: ...


class DeepSeekClient:
    """Small OpenAI-compatible client configured for DeepSeek."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: OpenAI | None = None,
    ) -> None:
        if client is None and not settings.llm_api_key:
            raise LLMConfigurationError(
                "EVIDENCELAB_LLM_API_KEY is required for answers"
            )

        self.settings = settings
        self.model_name = settings.llm_model
        self.client = client or OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.request_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCompletion:
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.settings.llm_temperature,
                response_format={"type": "json_object"},
                max_tokens=self.settings.llm_max_output_tokens,
            )
        except Exception as exc:
            raise LLMError(f"DeepSeek request failed: {exc}") from exc

        if not response.choices:
            raise LLMError("DeepSeek returned no completion choices")

        content = response.choices[0].message.content
        if not content:
            raise LLMError("DeepSeek returned empty content")

        usage = response.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(
            getattr(usage, "completion_tokens", 0) or 0
        )
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens

        return LLMCompletion(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
