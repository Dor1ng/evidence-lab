"""Async DeepSeek client with connection reuse, deadline and retry budget."""

from __future__ import annotations

import asyncio
from time import monotonic
from typing import Any

import httpx
from openai import AsyncOpenAI

from app.config import Settings
from app.llm import LLMCompletion, LLMConfigurationError, LLMError


class AsyncDeepSeekClient:
    """OpenAI-compatible async client with one shared connection pool.

    The SDK's own retry loop is disabled (``max_retries=0``); this class owns a
    single explicit retry loop bounded by both ``llm_max_retries`` and
    ``llm_total_deadline_seconds``.  That prevents a timeout at the SDK layer
    from being multiplied by another retry loop and duplicating model calls.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if client is None and not settings.llm_api_key:
            raise LLMConfigurationError(
                "EVIDENCELAB_LLM_API_KEY is required for answers"
            )
        self.settings = settings
        self.model_name = settings.llm_model
        self._owns_http = False
        self._owns_client = False
        if client is None:
            if http_client is None:
                limits = httpx.Limits(
                    max_connections=settings.llm_async_max_connections,
                    max_keepalive_connections=(
                        settings.llm_async_max_keepalive_connections
                    ),
                )
                http_client = httpx.AsyncClient(
                    limits=limits,
                    timeout=settings.request_timeout_seconds,
                )
                self._owns_http = True
            self._http_client = http_client
            client = AsyncOpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                timeout=settings.request_timeout_seconds,
                max_retries=0,
                http_client=http_client,
            )
            self._owns_client = True
        else:
            self._http_client = http_client
        self.client = client

    async def acomplete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCompletion:
        """Call the model once plus bounded retries within one deadline."""
        deadline = monotonic() + self.settings.llm_total_deadline_seconds
        max_attempts = self.settings.llm_max_retries + 1
        last_error: Exception | None = None
        for attempt in range(max_attempts):
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            timeout = min(self.settings.request_timeout_seconds, remaining)
            try:
                response = await asyncio.wait_for(
                    self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=self.settings.llm_temperature,
                        response_format={"type": "json_object"},
                        max_tokens=self.settings.llm_max_output_tokens,
                    ),
                    timeout=timeout,
                )
            except Exception as exc:
                last_error = exc
                if _non_retryable(exc):
                    break
                if attempt + 1 >= max_attempts:
                    break
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                backoff = min(0.25 * (2**attempt), max(0.0, remaining - 0.05))
                if backoff > 0:
                    await asyncio.sleep(backoff)
                continue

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
        raise LLMError(
            f"DeepSeek async request failed after budget: {last_error}"
        )

    async def aclose(self) -> None:
        """Close owned connection pool; safe to call more than once."""
        if self._owns_client:
            try:
                await self.client.close()
            except Exception:
                pass
        if self._owns_http and self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception:
                pass


def _non_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and 400 <= status < 500 and status != 429:
        return True
    name = type(exc).__name__
    return name in {
        "AuthenticationError",
        "PermissionDeniedError",
        "BadRequestError",
        "NotFoundError",
        "UnprocessableEntityError",
    }
