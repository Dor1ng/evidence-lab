import json
from pathlib import Path

import app.embedder as embedder_module
import pytest

from app.cli import main
from tests.support import FakeVectorResult
from tests.support import chunk_settings as make_settings

pytestmark = pytest.mark.integration


class FakeSentenceTransformer:
    def __init__(self, model_name: str, **kwargs: object) -> None:
        self.model_name = model_name
        self.kwargs = kwargs

    def encode(self, texts: list[str], **kwargs: object) -> FakeVectorResult:
        return FakeVectorResult(
            [[1.0, float(index), 0.25] for index, _ in enumerate(texts)]
        )


def test_cli_ingest_and_duplicate_skip(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        embedder_module,
        "SentenceTransformer",
        FakeSentenceTransformer,
    )
    settings = make_settings(tmp_path)
    source = tmp_path / "guide.md"
    source.write_text(
        "# CLI\n" + "导入、检索和引用。" * 25,
        encoding="utf-8",
    )

    first_exit = main(["ingest", str(source)], settings=settings)
    first_payload = json.loads(capsys.readouterr().out)
    second_exit = main(["ingest", str(source)], settings=settings)
    second_payload = json.loads(capsys.readouterr().out)

    assert first_exit == 0
    assert first_payload["status"] == "ok"
    assert first_payload["documents"] == 1
    assert first_payload["chunks"] > 0
    assert second_exit == 0
    assert second_payload["status"] == "skipped"
    assert second_payload["skipped"] == 1
