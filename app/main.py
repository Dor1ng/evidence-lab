"""FastAPI entry point for EvidenceLab."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any, AsyncIterator

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.answer import AnswerService
from app.chunker import ChunkingError
from app.concurrency import BoundedRequestPool, InferenceLimiter, QueueFullError
from app.config import Settings, get_settings
from app.embedder import Embedder, LazyEmbedder
from app.embedding_cache import CachedEmbedder
from app.import_jobs import ImportJobError, ImportJobService
from app.ingestion import IngestError, IngestService
from app.knowledge_bases import preview_knowledge_base, validate_collection_name
from app.knowledge_management import (
    CollectionExistsError,
    DocumentNotFoundError,
    KnowledgeManagementService,
    RestoreError,
)
from app.llm import CompletionClient, LLMConfigurationError, LLMError
from app.llm_async import AsyncDeepSeekClient
from app.loader import DocumentLoadError, SUPPORTED_SUFFIXES
from app.metadata_store import CollectionDeletingError, MetadataStore
from app.models import (
    AnswerRequest,
    AnswerResponse,
    ChunkLocateResponse,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentListResponse,
    HealthResponse,
    ImportJobListResponse,
    ImportJobSummary,
    IngestResponse,
    KnowledgeBaseCreateRequest,
    KnowledgeBaseDeleteResponse,
    KnowledgeBaseListResponse,
    KnowledgeBasePreviewResponse,
    KnowledgeBaseSummary,
    ReindexResponse,
    RetrieveRequest,
    RetrieveResponse,
    RetrievalTrace,
)
from app.paths import safe_relative_path
from app.retrieval import RetrievalService
from app.streaming import answer_event_stream
from app.vector_store import VectorStore


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    llm_client: CompletionClient | None = None,
    metadata_store: MetadataStore | None = None,
    vector_store: VectorStore | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.ensure_directories()
        app.state.settings = settings
        app.state.started_at = monotonic()
        base_embedder = embedder or LazyEmbedder(
            settings.embedding_model,
            local_files_only=settings.embedding_local_files_only,
        )
        model_version = str(
            getattr(base_embedder, "model_version", None)
            or getattr(base_embedder, "model_name", None)
            or settings.embedding_model
        )
        app.state.embedder = CachedEmbedder(
            base_embedder,
            enabled=settings.embedding_cache_enabled,
            max_entries=settings.embedding_cache_max_entries,
            model_version=model_version,
            preprocess_version=settings.embedding_preprocess_version,
            model_name=settings.embedding_model,
        )
        app.state.llm_client = llm_client
        app.state.async_llm = None
        app.state.async_llm_owned = False
        app.state.metadata_store = metadata_store or MetadataStore(
            settings.sqlite_path
        )
        app.state.vector_stores = {}
        if vector_store is not None:
            app.state.vector_stores[vector_store.collection_name] = (
                vector_store
            )
        app.state.inference_limiter = InferenceLimiter(
            embedding_max=settings.embedding_max_concurrency,
            reranker_max=settings.reranker_max_concurrency,
        )
        app.state.request_pool = BoundedRequestPool(
            max_workers=settings.request_worker_threads,
            max_queue=settings.request_queue_limit,
            queue_timeout_seconds=settings.request_queue_timeout_seconds,
            mode=settings.request_execution_mode,
        )
        app.state.llm_semaphore = asyncio.Semaphore(
            settings.llm_max_concurrency
        )
        app.state.management = KnowledgeManagementService(
            settings=settings,
            metadata_store=app.state.metadata_store,
            vector_stores=app.state.vector_stores,
            embedder=app.state.embedder,
        )
        app.state.import_jobs = ImportJobService(
            settings=settings,
            metadata_store=app.state.metadata_store,
            embedder=app.state.embedder,
            vector_stores=app.state.vector_stores,
        )
        try:
            app.state.import_jobs.recover_and_resume()
        except Exception:
            # Recovery must never prevent the API from starting.
            pass
        try:
            yield
        finally:
            app.state.import_jobs.shutdown()
            app.state.request_pool.shutdown()
            if app.state.async_llm_owned and app.state.async_llm is not None:
                try:
                    await app.state.async_llm.aclose()
                except Exception:
                    pass

    application = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Evidence-first RAG workbench for technical documents.",
        lifespan=lifespan,
    )
    static_dir = Path(__file__).resolve().parent / "static"
    application.mount(
        "/static",
        StaticFiles(directory=static_dir),
        name="static",
    )

    def resolve_embedder() -> Any:
        return application.state.embedder

    def resolve_vector_store(collection: str) -> VectorStore:
        collection = validate_collection_name(collection)
        stores: dict[str, VectorStore] = application.state.vector_stores
        if collection not in stores:
            stores[collection] = VectorStore(
                settings.chroma_path,
                collection_name=collection,
            )
        return stores[collection]

    def build_retrieval_service(collection: str) -> RetrievalService:
        return RetrievalService(
            settings=settings,
            embedder=resolve_embedder(),
            metadata_store=application.state.metadata_store,
            vector_store=resolve_vector_store(collection),
            limiter=application.state.inference_limiter,
        )

    def build_ingest_service(collection: str) -> IngestService:
        return IngestService(
            settings=settings,
            embedder=resolve_embedder(),
            metadata_store=application.state.metadata_store,
            vector_store=resolve_vector_store(collection),
        )

    def build_answer_service(collection: str) -> AnswerService:
        return AnswerService(
            settings=settings,
            retrieval_service=build_retrieval_service(collection),
            metadata_store=application.state.metadata_store,
            llm_client=application.state.llm_client,
        )

    def management() -> KnowledgeManagementService:
        return application.state.management

    async def run_blocking(
        func: Any,
        *args: Any,
        on_queued: Any | None = None,
    ) -> tuple[Any, float]:
        try:
            return await application.state.request_pool.run(
                func,
                *args,
                on_queued=on_queued,
            )
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except CollectionDeletingError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    async def run_result(func: Any, *args: Any) -> Any:
        result, _queue_ms = await run_blocking(func, *args)
        return result

    async def resolve_async_llm() -> Any | None:
        if application.state.llm_client is not None:
            client = application.state.llm_client
            return client if hasattr(client, "acomplete") else None
        if not settings.llm_async_enabled:
            return None
        if application.state.async_llm is None:
            client = AsyncDeepSeekClient(settings)
            application.state.async_llm = client
            application.state.async_llm_owned = True
        return application.state.async_llm

    @application.get("/api/v1/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app=settings.app_name,
            environment=settings.environment,
            data_dir=str(settings.data_dir),
        )

    @application.get("/api/v1/research/config")
    async def research_config():
        return {"agent_base_url": settings.agent_base_url.rstrip("/")}

    @application.get("/api/v1/runtime/metrics")
    async def runtime_metrics() -> dict[str, Any]:
        embedder = application.state.embedder
        cache_snapshot = (
            embedder.snapshot() if hasattr(embedder, "snapshot") else {}
        )
        base = getattr(embedder, "base", None)
        return {
            "request_pool": application.state.request_pool.snapshot(),
            "inference_limiter": application.state.inference_limiter.snapshot(),
            "embedding_cache": cache_snapshot,
            "embedding_model_load_count": getattr(base, "load_count", None),
            "async_llm_enabled": bool(settings.llm_async_enabled),
            "llm_async_client_initialized": (
                application.state.async_llm is not None
            ),
            "request_execution_mode": settings.request_execution_mode,
            "uptime_seconds": monotonic() - application.state.started_at,
        }

    @application.get(
        "/api/v1/knowledge-bases",
        response_model=KnowledgeBaseListResponse,
    )
    async def knowledge_bases() -> KnowledgeBaseListResponse:
        def job() -> KnowledgeBaseListResponse:
            summaries = [
                KnowledgeBaseSummary(
                    collection=item["collection"],
                    document_count=item["document_count"],
                    chunk_count=item["chunk_count"],
                )
                for item in management().list_collection_summaries()
            ]
            return KnowledgeBaseListResponse(
                knowledge_bases=summaries,
                default_collection="default",
            )

        return await run_result(job)

    @application.post(
        "/api/v1/knowledge-bases",
        response_model=KnowledgeBaseSummary,
        status_code=201,
    )
    async def create_knowledge_base(
        request: KnowledgeBaseCreateRequest,
    ) -> KnowledgeBaseSummary:
        try:
            created = await run_result(
                lambda: management().create_collection(
                    request.collection,
                    request.description,
                )
            )
        except CollectionExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        return KnowledgeBaseSummary(
            collection=created["collection"],
            document_count=created["document_count"],
            chunk_count=created["chunk_count"],
        )

    @application.delete(
        "/api/v1/knowledge-bases/{collection}",
        response_model=KnowledgeBaseDeleteResponse,
    )
    async def delete_knowledge_base(
        collection: str,
        confirm: bool = Query(default=False),
    ) -> KnowledgeBaseDeleteResponse:
        try:
            deleted = await run_result(
                lambda: management().delete_collection(
                    collection,
                    confirm=confirm,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"failed to delete knowledge base: {exc}",
            ) from exc
        return KnowledgeBaseDeleteResponse(
            collection=deleted["collection"],
            documents_removed=deleted["documents_removed"],
            versions_removed=deleted["versions_removed"],
            chunks_removed=deleted["chunks_removed"],
            vectors_removed=deleted["vectors_removed"],
            traces_preserved=True,
        )

    @application.get(
        "/api/v1/knowledge-bases/{collection}/documents",
        response_model=DocumentListResponse,
    )
    async def list_documents(
        collection: str,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=200),
        include_inactive: bool = Query(default=False),
    ) -> DocumentListResponse:
        try:
            return await run_result(
                lambda: management().list_documents(
                    collection,
                    page=page,
                    page_size=page_size,
                    include_inactive=include_inactive,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get(
        "/api/v1/knowledge-bases/{collection}/documents/{document_id}",
        response_model=DocumentDetailResponse,
    )
    async def get_document(
        collection: str,
        document_id: str,
    ) -> DocumentDetailResponse:
        try:
            return await run_result(
                lambda: management().get_document(collection, document_id)
            )
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.get(
        "/api/v1/knowledge-bases/{collection}/chunks/{chunk_id}/locate",
        response_model=ChunkLocateResponse,
    )
    async def locate_chunk(
        collection: str,
        chunk_id: str,
    ) -> ChunkLocateResponse:
        try:
            return await run_result(
                lambda: management().locate_chunk(collection, chunk_id)
            )
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.delete(
        "/api/v1/knowledge-bases/{collection}/documents/{document_id}",
        response_model=DocumentDeleteResponse,
    )
    async def delete_document(
        collection: str,
        document_id: str,
        confirm: bool = Query(default=False),
    ) -> DocumentDeleteResponse:
        try:
            return await run_result(
                lambda: management().delete_document(
                    collection,
                    document_id,
                    confirm=confirm,
                )
            )
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"failed to delete document: {exc}",
            ) from exc

    @application.post(
        "/api/v1/knowledge-bases/{collection}/documents/{document_id}/reindex",
        response_model=ReindexResponse,
    )
    async def reindex_document(
        collection: str,
        document_id: str,
    ) -> ReindexResponse:
        try:
            return await run_result(
                lambda: management().reindex_document(collection, document_id)
            )
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"failed to reindex document: {exc}",
            ) from exc

    @application.post(
        "/api/v1/knowledge-bases/{collection}/documents/{document_id}/restore",
        response_model=DocumentDetailResponse,
    )
    async def restore_document_version(
        collection: str,
        document_id: str,
    ) -> DocumentDetailResponse:
        try:
            return await run_result(
                lambda: management().restore_document_version(
                    collection,
                    document_id,
                )
            )
        except DocumentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except RestoreError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"failed to restore document version: {exc}",
            ) from exc

    @application.get(
        "/api/v1/knowledge-bases/{collection}/preview",
        response_model=KnowledgeBasePreviewResponse,
    )
    async def knowledge_base_preview(
        collection: str,
        max_chunks_per_document: int = Query(default=2, ge=1, le=10),
        max_documents: int = Query(default=100, ge=1, le=500),
    ) -> KnowledgeBasePreviewResponse:
        try:
            return await run_result(
                lambda: preview_knowledge_base(
                    settings.chroma_path,
                    collection,
                    max_chunks_per_document=max_chunks_per_document,
                    max_documents=max_documents,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @application.post(
        "/api/v1/knowledge-bases/{collection}/import-jobs",
        response_model=ImportJobSummary,
        status_code=202,
    )
    async def create_import_job(
        collection: str,
        files: list[UploadFile] = File(...),
    ) -> ImportJobSummary:
        try:
            collection = validate_collection_name(collection)
            payload: list[tuple[str, bytes]] = []
            for upload in files:
                content = await upload.read()
                if len(content) > settings.max_upload_bytes:
                    raise ValueError(
                        f"file exceeds max_upload_bytes: "
                        f"{upload.filename or 'upload'}"
                    )
                payload.append((upload.filename or "file", content))
            return await run_result(
                lambda: application.state.import_jobs.submit(
                    collection,
                    payload,
                )
            )
        except ImportJobError as exc:
            status = 404 if "not found" in str(exc).lower() else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @application.get(
        "/api/v1/import-jobs/{job_id}",
        response_model=ImportJobSummary,
    )
    async def get_import_job(job_id: str) -> ImportJobSummary:
        try:
            return await run_result(
                lambda: application.state.import_jobs.get(job_id)
            )
        except ImportJobError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @application.post(
        "/api/v1/import-jobs/{job_id}/retry",
        response_model=ImportJobSummary,
        status_code=202,
    )
    async def retry_import_job(job_id: str) -> ImportJobSummary:
        try:
            return await run_result(
                lambda: application.state.import_jobs.retry(job_id)
            )
        except ImportJobError as exc:
            status = 404 if "not found" in str(exc).lower() else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @application.get(
        "/api/v1/knowledge-bases/{collection}/import-jobs",
        response_model=ImportJobListResponse,
    )
    async def list_import_jobs(
        collection: str,
        limit: int = Query(default=10, ge=1, le=100),
    ) -> ImportJobListResponse:
        try:
            validate_collection_name(collection)
            return await run_result(
                lambda: application.state.import_jobs.list(
                    collection=collection,
                    limit=limit,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

    @application.get("/", include_in_schema=False)
    def web_ui() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @application.post(
        "/api/v1/ingest",
        response_model=IngestResponse,
    )
    async def ingest(
        file: UploadFile = File(...),
        collection: str = Form(default="default"),
    ) -> IngestResponse:
        relative_path: Path | None = None
        content: bytes = b""
        try:
            relative_path = safe_relative_path(file.filename or "")
            if relative_path.suffix.lower() not in SUPPORTED_SUFFIXES:
                supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
                raise ValueError(
                    f"unsupported document extension; expected one of: "
                    f"{supported}"
                )
            collection = validate_collection_name(collection)
            content = await file.read(settings.max_upload_bytes + 1)
            if len(content) > settings.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        "uploaded file exceeds max_upload_bytes "
                        f"({settings.max_upload_bytes} bytes)"
                    ),
                )

            def job() -> IngestResponse:
                assert relative_path is not None
                with TemporaryDirectory(
                    prefix="evidence-lab-ingest-"
                ) as temp_dir:
                    upload_path = Path(temp_dir) / relative_path
                    upload_path.parent.mkdir(parents=True, exist_ok=True)
                    upload_path.write_bytes(content)
                    return build_ingest_service(collection).ingest_path(
                        upload_path,
                        source_root=temp_dir,
                    )

            return await run_result(job)
        except HTTPException:
            raise
        except QueueFullError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except DocumentLoadError as exc:
            code = getattr(exc, "code", "")
            status = 413 if code == "too_large" else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        except (ChunkingError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except IngestError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"failed to ingest uploaded file: {exc}",
            ) from exc

    @application.post(
        "/api/v1/retrieve",
        response_model=RetrieveResponse,
    )
    async def retrieve(request: RetrieveRequest) -> RetrieveResponse:
        queue_box = {"ms": 0.0}

        def job() -> RetrievalTrace:
            return build_retrieval_service(request.collection).retrieve(
                request.query,
                top_k=request.top_k,
                queue_ms=queue_box["ms"],
            )

        trace, _queue_ms = await run_blocking(
            job,
            on_queued=lambda ms: queue_box.__setitem__("ms", ms),
        )
        return RetrieveResponse(
            query=trace.query,
            hits=trace.candidate_hits,
            trace_id=trace.trace_id,
        )

    @application.post(
        "/api/v1/answer",
        response_model=AnswerResponse,
    )
    async def answer(request: AnswerRequest) -> AnswerResponse:
        queue_box = {"ms": 0.0}

        def job() -> AnswerResponse:
            service = build_answer_service(request.collection)
            return service.answer(
                request.query,
                top_k=request.top_k,
                queue_ms=queue_box["ms"],
            )

        try:
            response, _queue_ms = await run_blocking(
                job,
                on_queued=lambda ms: queue_box.__setitem__("ms", ms),
            )
            return response
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @application.post("/api/v1/answer/stream")
    async def answer_stream(
        request: AnswerRequest,
        http_request: Request,
    ) -> StreamingResponse:
        service = build_answer_service(request.collection)
        stream = answer_event_stream(
            request=http_request,
            service=service,
            request_pool=application.state.request_pool,
            resolve_async_llm=resolve_async_llm,
            llm_semaphore=application.state.llm_semaphore,
            query=request.query,
            top_k=request.top_k,
            heartbeat_seconds=settings.sse_heartbeat_seconds,
        )
        return StreamingResponse(
            stream,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @application.get(
        "/api/v1/traces/{trace_id}",
        response_model=RetrievalTrace,
    )
    async def get_trace(trace_id: str) -> RetrievalTrace:
        trace = application.state.metadata_store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="trace not found")
        return trace

    return application


def _safe_upload_relative_path(filename: str) -> Path:
    """Backward-compatible wrapper retained for existing callers/tests."""
    return safe_relative_path(filename)


app = create_app()
