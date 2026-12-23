import app.embedder as embedder_module
from app.embedder import Embedder
from tests.support import FakeVectorResult


class FakeSentenceTransformer:
    calls: list[tuple] = []

    def __init__(self, model_name: str, **kwargs: object) -> None:
        self.calls.append(("init", model_name, kwargs))

    def encode(self, texts: list[str], **kwargs: object) -> FakeVectorResult:
        self.calls.append(("encode", list(texts), kwargs))
        return FakeVectorResult(
            [[1.0, float(index)] for index, _ in enumerate(texts)]
        )


def test_embedder_batches_documents_and_reuses_model_for_query(
    monkeypatch,
) -> None:
    FakeSentenceTransformer.calls = []
    monkeypatch.setattr(
        embedder_module,
        "SentenceTransformer",
        FakeSentenceTransformer,
    )

    embedder = Embedder("fake-model", local_files_only=True)
    documents = embedder.embed_documents(["甲", "乙"])
    query = embedder.embed_query("丙")

    assert documents == [[1.0, 0.0], [1.0, 1.0]]
    assert query == [1.0, 0.0]
    assert FakeSentenceTransformer.calls[0] == (
        "init",
        "fake-model",
        {"local_files_only": True},
    )
    assert FakeSentenceTransformer.calls[1][1] == ["甲", "乙"]
    assert FakeSentenceTransformer.calls[1][2] == {
        "normalize_embeddings": True,
        "batch_size": 32,
    }
    assert FakeSentenceTransformer.calls[2][1] == ["丙"]
