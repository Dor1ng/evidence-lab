from __future__ import annotations

import threading
import time

import pytest

from app.embedding_cache import CachedEmbedder, EmbeddingCache
from app.llm_async import AsyncDeepSeekClient
from app.config import Settings
from app.llm import LLMConfigurationError, LLMError


class CountingEmbedder:
    def __init__(self, *, delay: float = 0.0) -> None:
        self.model_name = "counting-model"
        self.calls: list[str] = []
        self.delay = delay
        self.gate: threading.Event | None = None
        self.started = threading.Event()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, query: str) -> list[float]:
        self.calls.append(query)
        if self.gate is not None:
            self.started.set()
            self.gate.wait(timeout=10)
        if self.delay:
            time.sleep(self.delay)
        return [float(len(query)), 1.0]


def test_cache_hits_misses_and_key_components() -> None:
    embedder = CountingEmbedder()
    cached = CachedEmbedder(
        embedder,
        enabled=True,
        max_entries=10,
        model_version="m1",
        preprocess_version="p1",
    )

    first = cached.embed_query("query one")
    second = cached.embed_query("query one")
    third = cached.embed_query("query two")

    assert first == second == [9.0, 1.0]
    assert embedder.calls == ["query one", "query two"]
    assert cached.last_query_meta["cache_hit"] is False
    assert cached.snapshot()["hits"] == 1
    assert cached.snapshot()["misses"] == 2
    assert cached.snapshot()["requests"] == 3

    # Model/preprocess/actual-input are all part of the key.
    cache = EmbeddingCache(
        max_entries=10,
        model_version="m1",
        preprocess_version="p1",
    )
    key = cache.key_for("query one")
    assert key == EmbeddingCache(
        max_entries=10,
        model_version="m1",
        preprocess_version="p1",
    ).key_for("query one")
    assert key != EmbeddingCache(
        max_entries=10,
        model_version="m2",
        preprocess_version="p1",
    ).key_for("query one")
    assert key != EmbeddingCache(
        max_entries=10,
        model_version="m1",
        preprocess_version="p2",
    ).key_for("query one")
    assert key != EmbeddingCache(
        max_entries=10,
        model_version="m1",
        preprocess_version="p1",
    ).key_for("query two")


def test_cache_is_bounded_lru_and_evicts_oldest() -> None:
    embedder = CountingEmbedder()
    cached = CachedEmbedder(
        embedder,
        enabled=True,
        max_entries=2,
        model_version="m1",
        preprocess_version="p1",
    )
    cached.embed_query("a")
    cached.embed_query("b")
    cached.embed_query("a")  # refresh a as most recently used
    cached.embed_query("c")  # evicts b
    stats = cached.snapshot()
    assert stats["size"] == 2
    assert stats["evictions"] == 1
    cached.embed_query("b")
    assert embedder.calls.count("b") == 2
    assert cached.snapshot()["evictions"] == 2


@pytest.mark.integration
def test_concurrent_same_query_computes_once(monkeypatch) -> None:
    # Seven followers plus the test driver. The owner cannot populate the
    # cache until all followers have joined the same in-flight computation.
    joined = threading.Barrier(8, timeout=5)

    class ObservedEvent(threading.Event):
        def wait(self, timeout=None):
            joined.wait()
            return super().wait(timeout)

    monkeypatch.setattr("app.embedding_cache.Event", ObservedEvent)
    embedder = CountingEmbedder()
    embedder.gate = threading.Event()
    cached = CachedEmbedder(
        embedder,
        enabled=True,
        max_entries=10,
        model_version="m1",
        preprocess_version="p1",
    )
    results: list[list[float]] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            results.append(cached.embed_query("same concurrent query"))
        except BaseException as exc:  # pragma: no cover - test diagnostics
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    try:
        assert embedder.started.wait(timeout=10)
        joined.wait()
    finally:
        embedder.gate.set()
        for thread in threads:
            thread.join(timeout=10)

    assert not errors
    assert len(results) == 8
    assert all(result == [21.0, 1.0] for result in results)
    stats = cached.snapshot()
    assert len(embedder.calls) == 1
    assert stats["misses"] == 1
    assert stats["coalesced"] == 7
    assert stats["size"] == 1


def test_cache_disabled_never_caches() -> None:
    embedder = CountingEmbedder()
    cached = CachedEmbedder(
        embedder,
        enabled=False,
        max_entries=10,
        model_version="m1",
        preprocess_version="p1",
    )
    cached.embed_query("x")
    cached.embed_query("x")
    stats = cached.snapshot()
    assert len(embedder.calls) == 2
    assert stats["enabled"] is False
    assert stats["hits"] == 0
    assert stats["misses"] == 2


# ---------------------------------------------------------------------------
# Async LLM client
# ---------------------------------------------------------------------------


class FakeUsage:
    def __init__(self, prompt=11, completion=7):
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = prompt + completion


class FakeMessage:
    def __init__(self, content: str = '{"answer":"ok","claims":[]}'):
        self.content = content


class FakeChoice:
    def __init__(self, content: str = '{"answer":"ok","claims":[]}'):
        self.message = FakeMessage(content)


class FakeResponse:
    def __init__(self, content: str = '{"answer":"ok","claims":[]}'):
        self.choices = [FakeChoice(content)]
        self.usage = FakeUsage()


class FakeAsyncCompletions:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeAsyncClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.chat = type(
            "Chat",
            (),
            {"completions": FakeAsyncCompletions(outcomes)},
        )()


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "llm_api_key": "test-key",
        "llm_max_retries": 2,
        "request_timeout_seconds": 2,
        "llm_total_deadline_seconds": 5.0,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


@pytest.mark.integration
def test_async_client_retries_then_succeeds_within_budget() -> None:
    import asyncio

    fake = FakeAsyncClient(
        [TimeoutError("first"), TimeoutError("second"), FakeResponse()]
    )
    client = AsyncDeepSeekClient(make_settings(), client=fake)

    async def run():
        return await client.acomplete(system_prompt="s", user_prompt="u")

    completion = asyncio.run(run())
    assert completion.content == '{"answer":"ok","claims":[]}'
    assert completion.total_tokens == 18
    assert fake.chat.completions.calls == 3


@pytest.mark.integration
def test_async_client_does_not_retry_non_retryable_error() -> None:
    import asyncio

    class AuthError(Exception):
        status_code = 401

    fake = FakeAsyncClient([AuthError("bad key")])
    client = AsyncDeepSeekClient(make_settings(), client=fake)

    async def run():
        await client.acomplete(system_prompt="s", user_prompt="u")

    with pytest.raises(LLMError, match="bad key"):
        asyncio.run(run())
    assert fake.chat.completions.calls == 1


@pytest.mark.integration
def test_async_client_retry_budget_is_bounded() -> None:
    import asyncio

    fake = FakeAsyncClient([TimeoutError("x")] * 5)
    client = AsyncDeepSeekClient(make_settings(), client=fake)

    async def run():
        await client.acomplete(system_prompt="s", user_prompt="u")

    with pytest.raises(LLMError):
        asyncio.run(run())
    assert fake.chat.completions.calls == 3


@pytest.mark.integration
def test_async_client_total_deadline_stops_retries() -> None:
    import asyncio

    class SlowCompletions:
        def __init__(self) -> None:
            self.calls = 0

        async def create(self, **kwargs):
            self.calls += 1
            await asyncio.sleep(0.5)
            return FakeResponse()

    completions = SlowCompletions()
    fake = type(
        "SlowClient",
        (),
        {"chat": type("Chat", (), {"completions": completions})()},
    )()
    client = AsyncDeepSeekClient(
        make_settings(
            llm_total_deadline_seconds=0.15,
            llm_max_retries=5,
            request_timeout_seconds=1,
        ),
        client=fake,
    )

    async def run():
        await client.acomplete(system_prompt="s", user_prompt="u")

    started = time.perf_counter()
    with pytest.raises(LLMError):
        asyncio.run(run())
    elapsed = time.perf_counter() - started
    assert completions.calls == 1
    assert elapsed < 0.4


@pytest.mark.integration
def test_async_client_requires_api_key() -> None:
    with pytest.raises(LLMConfigurationError):
        AsyncDeepSeekClient(Settings(_env_file=None, llm_api_key=None))
