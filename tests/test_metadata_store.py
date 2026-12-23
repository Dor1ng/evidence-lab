from hashlib import sha256
from pathlib import Path

import pytest

from app.chunker import chunk_document
from app.config import Settings
from app.metadata_store import MetadataStore
from app.models import (
    Document,
    ExperimentConfig,
    ExperimentMetrics,
    ExperimentRun,
)

pytestmark = pytest.mark.integration


def make_document_and_chunks(
    text: str = "# 标题\n第一段证据。\n## 细节\n第二段证据。",
) -> tuple[Document, list]:
    content_sha256 = sha256(text.encode("utf-8")).hexdigest()
    document = Document(
        document_id="doc_" + content_sha256,
        source="guide.md",
        sha256=content_sha256,
        mime_type="text/markdown",
        title="标题",
        char_count=len(text),
    )
    result = chunk_document(
        document,
        text,
        chunk_size_chars=20,
        chunk_overlap_chars=5,
    )
    return result.document, result.chunks


def test_metadata_store_round_trip(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "metadata.db")
    document, chunks = make_document_and_chunks()

    store.save_document_and_chunks(document, chunks)

    assert store.has_document(document.document_id)
    assert store.get_document(document.document_id) == document
    assert store.list_chunks(document.document_id) == chunks
    assert store.list_chunks_with_documents() == [
        (chunk, document) for chunk in chunks
    ]
    assert store.get_chunk(chunks[0].chunk_id) == chunks[0]
    assert store.count_documents() == 1
    assert store.count_chunks() == len(chunks)


def test_metadata_store_is_idempotent(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "metadata.db")
    document, chunks = make_document_and_chunks()

    store.save_document_and_chunks(document, chunks)
    store.save_document_and_chunks(document, chunks)

    assert store.count_documents() == 1
    assert store.count_chunks() == len(chunks)


def test_metadata_store_persists_across_instances(tmp_path: Path) -> None:
    database_path = tmp_path / "metadata.db"
    document, chunks = make_document_and_chunks()
    MetadataStore(database_path).save_document_and_chunks(document, chunks)

    reopened = MetadataStore(database_path)

    assert reopened.get_document(document.document_id) == document
    assert reopened.list_chunks(document.document_id) == chunks


def test_metadata_store_persists_experiment_run(tmp_path: Path) -> None:
    store = MetadataStore(tmp_path / "metadata.db")
    settings = Settings(_env_file=None)
    config = ExperimentConfig(
        experiment_name="candidate-pool-20",
        collection="week6-v1",
        dataset_path="evals/datasets/questions.jsonl",
        dataset_sha256="a" * 64,
        corpus_sha256="b" * 64,
        code_revision="c" * 40,
        embedding_model=settings.embedding_model,
        answer_model=settings.llm_model,
        candidate_pool_size=20,
        top_k=settings.top_k,
        context_k=settings.context_k,
        rerank_mode=settings.rerank_mode,
        rerank_vector_weight=settings.rerank_vector_weight,
        rerank_lexical_weight=settings.rerank_lexical_weight,
        rrf_k=settings.rrf_k,
        temperature=settings.llm_temperature,
    )
    run = ExperimentRun(
        run_id="run-1",
        experiment_name=config.experiment_name,
        config=config,
        status="completed",
        artifact_path="evals/results/example.jsonl",
        metrics=ExperimentMetrics(
            question_count=50,
            strict_pass=32,
            answerable_pass=18,
            answerable_total=33,
            refusal_pass=14,
            refusal_total=17,
            recall_at_5_hits=29,
            recall_at_5_total=48,
            citation_valid=35,
            citation_total=35,
            supported_claims=51,
            total_claims=51,
            total_tokens=1000,
            estimated_cost=0.01,
            average_latency_ms=100.0,
            p95_latency_ms=200.0,
            error_count=0,
        ),
    )

    store.save_experiment_run(run)

    assert store.get_experiment_run("run-1") == run
    assert store.count_experiment_runs() == 1
