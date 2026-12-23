from pathlib import Path
from types import SimpleNamespace

import pytest

import app.llm as llm_module
from app.config import Settings
from app.llm import DeepSeekClient, LLMConfigurationError, LLMError


class FakeCompletions:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"answer": "ok", "citations": []}'
                    )
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=12,
                completion_tokens=3,
                total_tokens=15,
            ),
        )


class FakeOpenAI:
    last_kwargs: dict = {}

    def __init__(self, **kwargs: object) -> None:
        type(self).last_kwargs = kwargs
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "metadata.db",
        chroma_path=tmp_path / "data" / "chroma",
        corpus_path=tmp_path / "data" / "corpus",
        llm_api_key="test-key",
        request_timeout_seconds=17,
        llm_max_retries=4,
        llm_input_cost_per_million_tokens=2.0,
        llm_output_cost_per_million_tokens=8.0,
    )


def test_deepseek_client_configures_timeout_and_retries(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(llm_module, "OpenAI", FakeOpenAI)
    settings = make_settings(tmp_path)

    client = DeepSeekClient(settings)
    completion = client.complete(
        system_prompt="system",
        user_prompt="user",
    )

    assert FakeOpenAI.last_kwargs == {
        "api_key": "test-key",
        "base_url": "https://api.deepseek.com",
        "timeout": 17,
        "max_retries": 4,
    }
    assert completion.total_tokens == 15
    assert completion.token_usage(settings).estimated_cost == pytest.approx(
        (12 * 2.0 + 3 * 8.0) / 1_000_000
    )


def test_deepseek_client_requires_api_key(tmp_path: Path) -> None:
    settings = make_settings(tmp_path).model_copy(
        update={"llm_api_key": None}
    )

    with pytest.raises(LLMConfigurationError):
        DeepSeekClient(settings)


def test_deepseek_client_wraps_request_errors(tmp_path: Path) -> None:
    class BrokenCompletions:
        def create(self, **kwargs: object) -> None:
            raise TimeoutError("timed out")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=BrokenCompletions())
    )
    client = DeepSeekClient(
        make_settings(tmp_path),
        client=fake_client,
    )

    with pytest.raises(LLMError, match="timed out"):
        client.complete(system_prompt="system", user_prompt="user")
