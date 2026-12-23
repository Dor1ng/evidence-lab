from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from app.answer import AnswerService
from app.ingestion import IngestError, IngestService
from app.knowledge_management import (
    DocumentNotFoundError,
    KnowledgeManagementService,
)
from app.llm import LLMCompletion
from app.metadata_store import MetadataStore
from app.retrieval import RetrievalService
from app.vector_store import VectorStore
from tests.document_samples import build_docx, build_pdf
from tests.support import collection_settings as make_settings

pytestmark = pytest.mark.integration


class FakeEmbedder:
    def __init__(
        self,
        *,
        fail_on: str | None = None,
        fail_times: int = 1,
    ) -> None:
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []
        self.fail_on = fail_on
        self.fail_times = fail_times
        self.failures = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls.append(list(texts))
        if self.fail_on is not None and self.failures < self.fail_times:
            if any(self.fail_on in text for text in texts):
                self.failures += 1
                raise RuntimeError("injected embedding failure")
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.query_calls.append(query)
        return [1.0, 0.0, 0.0]


class FakeLLM:
    model_name = "fake-llm"

    def __init__(self, answer: str = "证据结论 [C1]") -> None:
        self.answer_text = answer
        self.calls = 0

    def complete(self, *, system_prompt: str, user_prompt: str) -> LLMCompletion:
        self.calls += 1
        payload = {
            "answer": self.answer_text,
            "claims": [
                {"text": "证据结论", "citation_ids": ["C1"]},
            ],
        }
        return LLMCompletion(
            content=json.dumps(payload, ensure_ascii=False),
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        )


def make_stack(
    tmp_path: Path,
    *,
    collection: str = "kb-one",
    **overrides: object,
) -> SimpleNamespace:
    settings = make_settings(tmp_path, **overrides)
    embedder = FakeEmbedder()
    store = MetadataStore(settings.sqlite_path)
    vector_store = VectorStore(settings.chroma_path, collection)
    ingestion = IngestService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=vector_store,
    )
    management = KnowledgeManagementService(
        settings=settings,
        metadata_store=store,
        vector_stores={collection: vector_store},
        embedder=embedder,
    )
    retrieval = RetrievalService(
        settings=settings,
        embedder=embedder,
        metadata_store=store,
        vector_store=vector_store,
    )
    settings.corpus_path.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        settings=settings,
        embedder=embedder,
        store=store,
        vector_store=vector_store,
        ingestion=ingestion,
        management=management,
        retrieval=retrieval,
        collection=collection,
    )


def write_doc(root: Path, relative: str, text: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def ingest(
    stack: SimpleNamespace,
    relative: str,
    text: str,
    *,
    collection: str | None = None,
):
    path = write_doc(stack.settings.corpus_path, relative, text)
    if collection is None or collection == stack.collection:
        return stack.ingestion.ingest_path(
            path,
            source_root=stack.settings.corpus_path,
        )
    vector_store = stack.management.resolve_vector_store(collection)
    service = IngestService(
        settings=stack.settings,
        embedder=stack.embedder,
        metadata_store=stack.store,
        vector_store=vector_store,
    )
    return service.ingest_path(
        path,
        source_root=stack.settings.corpus_path,
    )


# ---------------------------------------------------------------------------
# Versioning and failure compensation
# ---------------------------------------------------------------------------


def test_update_switch_failure_rolls_back_to_previous_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stack = make_stack(tmp_path)
    first = ingest(stack, "guide.md", "# Guide\noldonlytoken 只存在第一版。")
    old_doc = first.document_id
    old_chunks = stack.store.list_chunks(old_doc)
    new_path = write_doc(
        stack.settings.corpus_path,
        "guide.md",
        "# Guide\nnewonlytoken 替换内容。",
    )

    original_set_active = stack.vector_store.set_active
    calls: list[tuple[list[str], bool]] = []

    def flaky_set_active(ids, *, active):
        calls.append((list(ids), active))
        if len(calls) == 2:
            raise RuntimeError("injected Chroma active switch failure")
        return original_set_active(ids, active=active)

    monkeypatch.setattr(stack.vector_store, "set_active", flaky_set_active)

    with pytest.raises(IngestError, match="Chroma active version"):
        stack.ingestion.ingest_path(
            new_path,
            source_root=stack.settings.corpus_path,
        )

    active = stack.store.get_active_document_by_path("kb-one", "guide.md")
    assert active is not None
    assert active["document"].document_id == old_doc
    assert stack.store.count_active_documents("kb-one") == 1
    assert stack.store.count_active_chunks("kb-one") == len(old_chunks)
    assert stack.store.fts_status("kb-one")["consistent"] is True
    assert stack.store.fts_search("kb-one", "oldonlytoken", limit=5)
    assert stack.store.fts_search("kb-one", "newonlytoken", limit=5) == []
    # Compensation restored the old Chroma flag; the staged new vectors are
    # inactive or removed and the old version still answers.
    old_ids = [chunk.chunk_id for chunk in old_chunks]
    raw = stack.vector_store.collection.get(ids=old_ids, include=["metadatas"])
    assert all(meta["active"] is True for meta in raw["metadatas"])
    trace = stack.retrieval.retrieve("newonlytoken")
    selected_ids = {hit.chunk.chunk_id for hit in trace.candidate_hits}
    assert old_ids[0] in selected_ids
    assert stack.store.get_active_document_by_path("kb-one", "guide.md")[
        "version"
    ] == 1

    monkeypatch.setattr(stack.vector_store, "set_active", original_set_active)
    retried = stack.ingestion.ingest_path(
        new_path,
        source_root=stack.settings.corpus_path,
    )
    assert retried.status == "updated"
    assert retried.version == 2
    assert retried.previous_document_id == old_doc
    assert stack.store.fts_search("kb-one", "oldonlytoken", limit=5) == []
    assert stack.store.fts_search("kb-one", "newonlytoken", limit=5)
    assert stack.store.fts_status("kb-one")["consistent"] is True


def test_embedding_failure_keeps_old_version_and_can_retry(
    tmp_path: Path,
) -> None:
    stack = make_stack(tmp_path)
    first = ingest(stack, "guide.md", "# Guide\noldstabletoken 旧版稳定内容。")
    stack.embedder.fail_on = "newfailtoken"
    path = write_doc(
        stack.settings.corpus_path,
        "guide.md",
        "# Guide\nnewfailtoken 新版失败内容。",
    )
    with pytest.raises(RuntimeError, match="injected embedding failure"):
        stack.ingestion.ingest_path(
            path,
            source_root=stack.settings.corpus_path,
        )

    active = stack.store.get_active_document_by_path("kb-one", "guide.md")
    assert active is not None
    assert active["document"].document_id == first.document_id
    assert stack.store.count_active_documents("kb-one") == 1
    assert stack.store.fts_search("kb-one", "oldstabletoken", limit=5)
    assert stack.store.fts_status("kb-one")["consistent"] is True

    stack.embedder.fail_on = None
    retried = stack.ingestion.ingest_path(
        path,
        source_root=stack.settings.corpus_path,
    )
    assert retried.status == "updated"
    assert retried.version == 2
    assert stack.store.fts_search("kb-one", "newfailtoken", limit=5)
    assert stack.store.fts_search("kb-one", "oldstabletoken", limit=5) == []


def test_duplicate_import_skips_without_embedding(tmp_path: Path) -> None:
    stack = make_stack(tmp_path)
    first = ingest(stack, "guide.md", "# Guide\n重复内容测试。")
    calls_after_first = len(stack.embedder.document_calls)
    second = ingest(stack, "guide.md", "# Guide\n重复内容测试。")

    assert first.status == "ok"
    assert second.status == "skipped"
    assert second.document_id == first.document_id
    assert len(stack.embedder.document_calls) == calls_after_first
    assert stack.store.count_active_documents("kb-one") == 1
    assert stack.store.count_active_chunks("kb-one") == first.chunks


def test_update_keeps_old_version_locatable_but_not_searchable(
    tmp_path: Path,
) -> None:
    stack = make_stack(tmp_path)
    first = ingest(stack, "guide.md", "# Guide\noldlocatetoken 旧版条款。")
    old_chunks = stack.store.list_chunks(first.document_id)
    second = ingest(stack, "guide.md", "# Guide\nnewlocatetoken 新版条款。")

    active_list = stack.management.list_documents("kb-one")
    all_list = stack.management.list_documents(
        "kb-one", include_inactive=True
    )
    assert active_list.total == 1
    assert active_list.documents[0].document_id == second.document_id
    assert active_list.documents[0].version == 2
    assert all_list.total == 2
    assert {item.version for item in all_list.documents} == {1, 2}

    located = stack.management.locate_chunk("kb-one", old_chunks[0].chunk_id)
    assert located.document.document_id == first.document_id
    assert located.document.is_active is False
    assert "oldlocatetoken" in located.content
    assert located.chunk.chunk_id == old_chunks[0].chunk_id

    trace = stack.retrieval.retrieve("oldlocatetoken")
    assert old_chunks[0].chunk_id not in {
        hit.chunk.chunk_id for hit in trace.raw_candidates
    }
    assert stack.store.fts_search("kb-one", "oldlocatetoken", limit=5) == []
    assert stack.store.fts_search("kb-one", "newlocatetoken", limit=5)


# ---------------------------------------------------------------------------
# Deletion, shared data and historical traces
# ---------------------------------------------------------------------------


def test_delete_document_preserves_other_kb_and_history(tmp_path: Path) -> None:
    stack = make_stack(tmp_path)
    shared = ingest(stack, "shared.md", "# Shared\n共享片段内容。")
    ingest(stack, "shared.md", "# Shared\n共享片段内容。", collection="kb-other")
    trace = stack.retrieval.retrieve("共享片段")
    old_chunk = stack.store.list_chunks(shared.document_id)[0]

    with pytest.raises(ValueError, match="confirm"):
        stack.management.delete_document(
            "kb-one",
            shared.document_id,
        )
    result = stack.management.delete_document(
        "kb-one",
        shared.document_id,
        confirm=True,
    )
    assert result.versions_removed == 1
    assert result.chunks_unbound == 1
    assert result.vectors_removed == 1
    assert result.traces_preserved is True

    # The other knowledge base still answers and can locate the shared chunk.
    other = stack.management.locate_chunk("kb-other", old_chunk.chunk_id)
    assert "共享片段内容" in other.content
    other_trace = RetrievalService(
        settings=stack.settings,
        embedder=stack.embedder,
        metadata_store=stack.store,
        vector_store=VectorStore(stack.settings.chroma_path, "kb-other"),
    ).retrieve("共享片段")
    assert other_trace.selected_hits
    # The deleted collection can no longer locate the chunk; the historical
    # trace is self-contained and remains readable.
    with pytest.raises(DocumentNotFoundError):
        stack.management.locate_chunk("kb-one", old_chunk.chunk_id)
    assert stack.store.get_trace(trace.trace_id) == trace
    # Global rows are retained by default (only the binding is removed).
    assert stack.store.get_chunk(old_chunk.chunk_id) is not None
    report = stack.store.chunk_reference_report(old_chunk.chunk_id)
    assert report["active_collections"] == ["kb-other"]
    assert report["trace_references"] >= 1

    # Deleting the remaining collection also preserves the trace/chunk rows.
    stack.management.delete_collection("kb-other", confirm=True)
    assert stack.store.get_trace(trace.trace_id) == trace
    assert stack.store.get_chunk(old_chunk.chunk_id) is not None
    assert stack.store.chunk_reference_report(old_chunk.chunk_id)[
        "safe_to_purge"
    ] is False


def test_delete_collection_rules_and_isolation(tmp_path: Path) -> None:
    stack = make_stack(tmp_path)
    stack.management.create_collection("kb-two", "second")
    ingest(stack, "one.md", "# One\n第一库内容。")
    ingest(stack, "two.md", "# Two\n第二库内容。", collection="kb-two")
    trace = stack.retrieval.retrieve("第一库内容")

    with pytest.raises(ValueError, match="confirm"):
        stack.management.delete_collection("kb-one")
    with pytest.raises(ValueError, match="default"):
        stack.management.delete_collection("default", confirm=True)

    deleted = stack.management.delete_collection("kb-one", confirm=True)
    assert deleted["collection"] == "kb-one"
    assert deleted["documents_removed"] == 1
    assert stack.store.has_collection("kb-one") is False
    assert stack.store.count_active_documents("kb-two") == 1
    assert stack.store.get_trace(trace.trace_id) == trace
    two = RetrievalService(
        settings=stack.settings,
        embedder=stack.embedder,
        metadata_store=stack.store,
        vector_store=VectorStore(stack.settings.chroma_path, "kb-two"),
    ).retrieve("第二库内容")
    assert two.selected_hits


# ---------------------------------------------------------------------------
# Pagination, preview, locate and reindex
# ---------------------------------------------------------------------------


def test_document_pagination_full_content_and_all_chunks(tmp_path: Path) -> None:
    stack = make_stack(tmp_path, chunk_size_chars=100, chunk_overlap_chars=20)
    for index in range(5):
        ingest(
            stack,
            f"docs/{index}.md",
            f"# Document {index}\n" + f"内容片段 {index}。" * 25,
        )

    first_page = stack.management.list_documents(
        "kb-one", page=1, page_size=2
    )
    second_page = stack.management.list_documents(
        "kb-one", page=2, page_size=2
    )
    third_page = stack.management.list_documents(
        "kb-one", page=3, page_size=2
    )
    assert first_page.total == 5
    assert first_page.pages == 3
    assert len(first_page.documents) == 2
    assert len(second_page.documents) == 2
    assert len(third_page.documents) == 1
    ids = [
        item.document_id
        for page in (first_page, second_page, third_page)
        for item in page.documents
    ]
    assert len(set(ids)) == 5

    target = first_page.documents[0]
    detail = stack.management.get_document("kb-one", target.document_id)
    assert detail.content.startswith("# Document")
    chunks = stack.store.list_collection_chunks(
        "kb-one", document_id=target.document_id, active_only=True
    )
    assert [item.chunk_id for item in detail.chunks] == [
        item.chunk_id for item in chunks
    ]
    assert all(chunk.chunk_id.startswith("chunk_") for chunk in detail.chunks)
    assert len(detail.chunks) > 1
    for chunk in detail.chunks:
        located = stack.management.locate_chunk("kb-one", chunk.chunk_id)
        assert located.chunk.chunk_id == chunk.chunk_id
        assert located.location["start_char"] == chunk.start_char
        assert located.location["end_char"] == chunk.end_char
        assert located.content == detail.content


def test_reindex_restores_vectors_and_fts(tmp_path: Path) -> None:
    stack = make_stack(tmp_path)
    response = ingest(stack, "guide.md", "# Guide\n重索引测试内容。")
    chunk_ids = [chunk.chunk_id for chunk in stack.store.list_chunks(response.document_id)]
    stack.vector_store.delete_chunk_ids(chunk_ids)
    with sqlite3.connect(stack.settings.sqlite_path) as connection:
        connection.execute(
            f'DROP TABLE IF EXISTS "{stack.store.fts_status("kb-one")["fts_table"]}"'
        )
        connection.commit()
    assert stack.store.fts_status("kb-one")["consistent"] is False

    reindexed = stack.management.reindex_document(
        "kb-one",
        response.document_id,
    )

    assert reindexed.status == "ok"
    assert reindexed.version == 1
    assert reindexed.chunks == len(chunk_ids)
    assert stack.store.fts_status("kb-one")["consistent"] is True
    trace = stack.retrieval.retrieve("重索引测试内容")
    assert trace.selected_hits
    assert stack.vector_store.count() == len(chunk_ids)


# ---------------------------------------------------------------------------
# PDF/DOCX provenance through retrieval and cited answers
# ---------------------------------------------------------------------------


def test_restore_previous_version_keeps_both_versions_and_trace(
    tmp_path: Path,
) -> None:
    stack = make_stack(tmp_path)
    first = ingest(stack, "guide.md", "# Guide\noldonlytoken 旧版内容。")
    second = ingest(stack, "guide.md", "# Guide\nnewonlytoken 新版内容。")
    assert first.document_id and second.document_id
    old_chunks = stack.store.list_chunks_for_collection_document(
        stack.collection,
        first.document_id,
    )
    new_chunks = stack.store.list_chunks_for_collection_document(
        stack.collection,
        second.document_id,
    )
    assert old_chunks and new_chunks

    old_detail = stack.management.get_document(
        stack.collection,
        first.document_id,
    )
    assert old_detail.document.is_active is False
    restored = stack.management.restore_document_version(
        stack.collection,
        first.document_id,
    )
    assert restored.document.document_id == first.document_id
    assert restored.document.version == 1
    assert restored.document.is_active is True
    active = stack.store.get_active_document_by_path(
        stack.collection,
        "guide.md",
    )
    assert active is not None
    assert active["document"].document_id == first.document_id
    # Both history rows remain; the previously active version is inactive but
    # still queryable via document detail and version history.
    assert stack.store.get_collection_document(
        stack.collection,
        second.document_id,
    )["is_active"] is False
    assert {
        item["document"].document_id
        for item in stack.store.list_document_versions(
            stack.collection,
            "guide.md",
        )
    } == {first.document_id, second.document_id}
    assert stack.store.fts_search(stack.collection, "oldonlytoken", limit=5)
    assert not stack.store.fts_search(stack.collection, "newonlytoken", limit=5)
    trace = stack.retrieval.retrieve("oldonlytoken")
    assert trace.selected_hits
    raw_old = stack.vector_store.collection.get(
        ids=old_chunks,
        include=["metadatas"],
    )
    raw_new = stack.vector_store.collection.get(
        ids=new_chunks,
        include=["metadatas"],
    )
    assert all(meta["active"] is True for meta in raw_old["metadatas"])
    assert all(meta["active"] is False for meta in raw_new["metadatas"])

    # Switching forward again uses the same operator path and keeps history.
    restored_new = stack.management.restore_document_version(
        stack.collection,
        second.document_id,
    )
    assert restored_new.document.document_id == second.document_id
    assert restored_new.document.is_active is True
    assert stack.store.get_active_document_by_path(
        stack.collection,
        "guide.md",
    )["document"].document_id == second.document_id
    assert stack.store.fts_search(stack.collection, "newonlytoken", limit=5)
    assert not stack.store.fts_search(stack.collection, "oldonlytoken", limit=5)
    assert stack.store.fts_status(stack.collection)["consistent"] is True


def test_pdf_import_retrieval_locate_and_citation(tmp_path: Path) -> None:
    stack = make_stack(tmp_path, chunk_size_chars=100, chunk_overlap_chars=20)
    pdf_bytes = build_pdf(
        [
            "EvidenceLab PDF page one. " + "alpha " * 30,
            "EvidenceLab PDF page two. " + "beta " * 30,
        ],
        title="PDF Evidence",
    )
    path = stack.settings.corpus_path / "evidence.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pdf_bytes)

    response = stack.ingestion.ingest_path(
        path,
        source_root=stack.settings.corpus_path,
    )
    assert response.status == "ok"
    chunks = stack.store.list_chunks(response.document_id)
    beta_chunk = next(chunk for chunk in chunks if "beta" in chunk.text)
    assert beta_chunk.provenance["kind"] == "pdf_pages"
    assert 2 in beta_chunk.provenance["pages"]

    located = stack.management.locate_chunk("kb-one", beta_chunk.chunk_id)
    assert located.location["kind"] == "pdf_pages"
    assert 2 in located.location["pages"]
    assert "beta" in located.chunk.text

    trace = stack.retrieval.retrieve("EvidenceLab beta")
    assert any(
        "beta" in hit.chunk.text for hit in trace.selected_hits
    )
    answer = AnswerService(
        settings=stack.settings,
        retrieval_service=stack.retrieval,
        metadata_store=stack.store,
        llm_client=FakeLLM("EvidenceLab beta evidence [C1]"),
    ).answer("EvidenceLab beta")
    assert answer.citations
    assert answer.citations[0].provenance["kind"] == "pdf_pages"
    assert 2 in answer.citations[0].provenance["pages"]


def test_docx_import_retrieval_locate_and_citation(tmp_path: Path) -> None:
    stack = make_stack(tmp_path, chunk_size_chars=100, chunk_overlap_chars=20)
    docx_bytes = build_docx(
        [
            ("DOCX 证据文档", "Heading 1"),
            ("第一段说明检索与证据。", None),
            ("第二段说明引用与追溯，包含独特词蓝鲸。", None),
        ]
    )
    path = stack.settings.corpus_path / "evidence.docx"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(docx_bytes)

    response = stack.ingestion.ingest_path(
        path,
        source_root=stack.settings.corpus_path,
    )
    chunks = stack.store.list_chunks(response.document_id)
    target = next(chunk for chunk in chunks if "蓝鲸" in chunk.text)
    assert target.provenance["kind"] == "docx_paragraphs"
    assert target.provenance["paragraphs"]

    located = stack.management.locate_chunk("kb-one", target.chunk_id)
    assert located.location["kind"] == "docx_paragraphs"
    assert located.location["paragraphs"]
    assert "蓝鲸" in located.content

    stack.retrieval.retrieve("蓝鲸")
    answer = AnswerService(
        settings=stack.settings,
        retrieval_service=stack.retrieval,
        metadata_store=stack.store,
        llm_client=FakeLLM("蓝鲸证据结论 [C1]"),
    ).answer("蓝鲸")
    assert answer.citations
    assert answer.citations[0].provenance["kind"] == "docx_paragraphs"
    assert answer.citations[0].provenance["paragraphs"]
    assert "蓝鲸" in answer.citations[0].quote


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_fallback_keeps_only_active_version(tmp_path, monkeypatch, mode):
    stack = make_stack(tmp_path, retrieval_index_mode=mode)
    old = ingest(stack, "test.txt", "oldword oldversion")
    new = ingest(stack, "test.txt", "newversion")
    monkeypatch.setattr("app.retrieval.fts5_available", lambda: False)
    trace = stack.retrieval.retrieve("oldword", persist=False)
    assert trace.config["collection_mapping_used"]
    assert trace.config["lexical_backend"] == "legacy_coverage"
    assert {hit.chunk.document_id for hit in trace.selected_hits} == {new.document_id}
    assert old.document_id != new.document_id


def test_delete_failure_blocks_access_until_retry(tmp_path, monkeypatch):
    stack = make_stack(tmp_path)
    ingest(stack, "test.txt", "oldversion")
    ingest(stack, "test.txt", "newversion")

    def fail(*args):
        raise RuntimeError("delete failed")

    with monkeypatch.context() as patch:
        patch.setattr("app.knowledge_management.delete_collection_store", fail)
        with pytest.raises(RuntimeError, match="delete failed"):
            stack.management.delete_collection(stack.collection, confirm=True)
    reopened = make_stack(tmp_path, retrieval_index_mode="legacy")
    for service in (stack, reopened):
        with pytest.raises(ValueError, match="pending deletion"):
            service.retrieval.retrieve("oldversion")
        with pytest.raises(ValueError, match="pending deletion"):
            ingest(service, "another.txt", "other content")
    deleted = reopened.management.delete_collection(stack.collection, confirm=True)
    assert deleted["chroma_deleted"]
    assert not reopened.store.has_collection(stack.collection)
    reopened.store.require_available(stack.collection)
    assert not reopened.management.delete_collection(stack.collection, confirm=True)["chroma_deleted"]


def test_duplicate_repairs_only_missing_vectors(tmp_path):
    stack = make_stack(tmp_path)
    content = "test text for multiple chunks " * 14
    first = ingest(stack, "test.txt", content)
    chunks = stack.store.list_chunks(first.document_id)
    assert len(chunks) > 1
    stack.vector_store.delete_chunk_ids([chunks[0].chunk_id])
    repaired = ingest(stack, "test.txt", content)
    assert repaired.status == "repaired"
    assert repaired.version == first.version
    assert repaired.chunks == 1
    assert stack.embedder.document_calls[-1] == [chunks[0].text]
    assert stack.vector_store.contains_chunk_ids([chunk.chunk_id for chunk in chunks])
    assert ingest(stack, "test.txt", content).status == "skipped"
    assert len(stack.embedder.document_calls) == 2


def test_delete_retry_after_chroma_success_and_sqlite_failure(tmp_path, monkeypatch):
    stack = make_stack(tmp_path)
    ingest(stack, "retry.txt", "old version")

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("injected failure")

    with monkeypatch.context() as patch:
        patch.setattr(stack.store, "delete_collection_mapping", fail)
        with pytest.raises(sqlite3.OperationalError):
            stack.management.delete_collection(stack.collection, confirm=True)
    with pytest.raises(ValueError, match="pending deletion"):
        stack.store.delete_collection_mapping(stack.collection)
    result = stack.management.delete_collection(stack.collection, confirm=True)
    assert not result["chroma_deleted"]
    assert result["documents_removed"] == 1
    stack.store.require_available(stack.collection)


def test_delete_waits_for_queued_import(tmp_path):
    stack = make_stack(tmp_path)
    stack.store.create_import_job(
        job_id="job-1", collection=stack.collection, relative_paths=["test.txt"],
        fingerprint="test", staging_dir=str(tmp_path),
    )
    with pytest.raises(ValueError, match="active imports"):
        stack.management.delete_collection(stack.collection, confirm=True)
    stack.store.require_available(stack.collection)
