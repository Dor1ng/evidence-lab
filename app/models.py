"""Domain and API models shared by the ingestion and retrieval pipeline."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class DomainModel(BaseModel):
    """Base model that rejects silent field-name mistakes."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Document(DomainModel):
    document_id: str
    source: str
    sha256: str
    mime_type: str
    title: str | None = None
    char_count: int = Field(ge=0)
    chunk_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(DomainModel):
    chunk_id: str
    document_id: str
    ordinal: int = Field(ge=0)
    text: str
    heading_path: list[str] = Field(default_factory=list)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    sha256: str
    character_count: int = Field(ge=1)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_offsets(self) -> Chunk:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        if self.character_count != self.end_char - self.start_char:
            raise ValueError("character_count must equal end_char - start_char")
        return self


class RetrievalHit(DomainModel):
    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
    retriever: str = "vector"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(DomainModel):
    citation_id: str
    chunk_id: str
    source: str
    heading_path: list[str] = Field(default_factory=list)
    quote: str
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_offsets(self) -> Citation:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class EvidenceLink(DomainModel):
    citation_id: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    support_type: Literal["direct"] = "direct"

    @model_validator(mode="after")
    def validate_offsets(self) -> EvidenceLink:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        return self


class Claim(DomainModel):
    claim_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    support_status: Literal["supported", "unsupported"]
    evidence: list[EvidenceLink] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_support_consistency(self) -> Claim:
        if self.support_status == "supported" and not self.evidence:
            raise ValueError("supported claims must include evidence")
        if self.support_status == "unsupported" and self.evidence:
            raise ValueError("unsupported claims must not include evidence")
        return self


class TokenUsage(DomainModel):
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost: float = Field(default=0, ge=0)


class RetrievalTrace(DomainModel):
    trace_id: str
    query: str
    collection: str = "default"
    config: dict[str, Any] = Field(default_factory=dict)
    raw_candidates: list[RetrievalHit] = Field(default_factory=list)
    reranked_hits: list[RetrievalHit] = Field(default_factory=list)
    # Ranked hits returned after reranking. The pre-rerank vector pool size is
    # recorded separately in config["candidate_pool_size"].
    candidate_hits: list[RetrievalHit] = Field(default_factory=list)
    selected_hits: list[RetrievalHit] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    latency_ms: float = Field(default=0, ge=0)
    model: str | None = None
    errors: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    rerank: dict[str, Any] = Field(default_factory=dict)
    evidence_gate: dict[str, Any] | None = None
    answer_id: str | None = None
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    token_usage: TokenUsage | None = None


class ExperimentConfig(DomainModel):
    experiment_name: str = Field(min_length=1)
    collection: str = Field(min_length=1)
    dataset_path: str
    dataset_sha256: str
    dataset_split: str = "all"
    evaluation_mode: Literal["full", "retrieval"] = "full"
    corpus_sha256: str
    code_revision: str | None = None
    embedding_model: str
    answer_model: str
    candidate_pool_size: int = Field(ge=1)
    top_k: int = Field(ge=1)
    context_k: int = Field(ge=1)
    rerank_mode: Literal["none", "linear", "rrf", "cross_encoder"]
    rerank_vector_weight: float = Field(ge=0, le=1)
    rerank_lexical_weight: float = Field(ge=0, le=1)
    lexical_recall_enabled: bool = True
    retrieval_index_mode: Literal["auto", "legacy", "fts"] = "auto"
    fts_shortlist_size: int = Field(default=200, ge=5, le=5000)
    fts_ranking_mode: Literal["coverage", "bm25", "bilingual"] = "coverage"
    lexical_heading_weight: float = Field(default=0.2, ge=0, le=1)
    source_diversity_penalty: float = Field(default=0.05, ge=0, le=1)
    context_dedup_enabled: bool = True
    rrf_k: int = Field(default=60, ge=1)
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_model_revision: str = "main"
    rerank_max_length: int = Field(default=512, ge=32, le=2048)
    rerank_batch_size: int = Field(default=16, ge=1, le=256)
    rerank_device: str = "auto"
    rerank_fallback: Literal["linear", "error"] = "linear"
    evidence_gate_enabled: bool = False
    evidence_gate_score_source: Literal[
        "auto",
        "cross_encoder",
        "vector",
    ] = "auto"
    evidence_gate_low_threshold: float | None = None
    evidence_gate_high_threshold: float | None = None
    evidence_gate_vector_low_threshold: float | None = None
    evidence_gate_vector_high_threshold: float | None = None
    evidence_gate_cross_encoder_low_threshold: float | None = None
    evidence_gate_cross_encoder_high_threshold: float | None = None
    evidence_gate_threshold_version: str = "uncalibrated"
    temperature: float = Field(default=0, ge=0, le=2)
    repeat_index: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_context_size(self) -> ExperimentConfig:
        if self.context_k > self.top_k:
            raise ValueError("context_k must not exceed top_k")
        return self


class ExperimentMetrics(DomainModel):
    question_count: int = Field(ge=0)
    strict_pass: int = Field(ge=0)
    answerable_pass: int = Field(ge=0)
    answerable_total: int = Field(ge=0)
    refusal_pass: int = Field(ge=0)
    refusal_total: int = Field(ge=0)
    recall_at_5_hits: int = Field(ge=0)
    recall_at_5_total: int = Field(ge=0)
    citation_valid: int = Field(ge=0)
    citation_total: int = Field(ge=0)
    supported_claims: int = Field(ge=0)
    total_claims: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    estimated_cost: float = Field(ge=0)
    average_latency_ms: float = Field(ge=0)
    p95_latency_ms: float = Field(ge=0)
    error_count: int = Field(ge=0)


class ExperimentRun(DomainModel):
    run_id: str = Field(min_length=1)
    experiment_name: str = Field(min_length=1)
    config: ExperimentConfig
    status: Literal["completed", "partial", "failed"]
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    artifact_path: str | None = None
    metrics: ExperimentMetrics | None = None
    error: str | None = None


class AnswerResponse(DomainModel):
    answer_id: str
    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    trace_id: str
    model: str
    latency_ms: float = Field(ge=0)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    evidence_gate: dict[str, Any] | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)


class KnowledgeBaseSummary(DomainModel):
    collection: str = Field(min_length=1)
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)


class KnowledgeBaseListResponse(DomainModel):
    knowledge_bases: list[KnowledgeBaseSummary] = Field(default_factory=list)
    default_collection: str = "default"


class KnowledgeBaseChunkPreview(DomainModel):
    chunk_id: str = Field(min_length=1)
    ordinal: int = Field(ge=0)
    heading_path: list[str] = Field(default_factory=list)
    text: str
    start_char: int = Field(default=0, ge=0)
    end_char: int = Field(default=0, ge=0)
    provenance: dict[str, Any] = Field(default_factory=dict)


class KnowledgeBaseDocumentPreview(DomainModel):
    document_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    title: str | None = None
    mime_type: str = ""
    chunk_count: int = Field(ge=0)
    chunks: list[KnowledgeBaseChunkPreview] = Field(default_factory=list)


class KnowledgeBasePreviewResponse(DomainModel):
    collection: str = Field(min_length=1)
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    documents: list[KnowledgeBaseDocumentPreview] = Field(default_factory=list)
    documents_truncated: int = Field(default=0, ge=0)


class DocumentDetailResponse(BaseModel):
    collection: str
    document: DocumentSummary
    content: str
    chunks: list[KnowledgeBaseChunkPreview] = Field(default_factory=list)
    versions: list[DocumentSummary] = Field(default_factory=list)


class ChunkLocateResponse(BaseModel):
    collection: str
    document: DocumentSummary
    chunk: KnowledgeBaseChunkPreview
    content: str
    location: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(DomainModel):
    status: str
    collection: str = "default"
    documents: int = Field(default=0, ge=0)
    chunks: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    document_id: str | None = None
    logical_path: str | None = None
    version: int | None = Field(default=None, ge=1)
    previous_document_id: str | None = None
    message: str | None = None


class KnowledgeBaseCreateRequest(BaseModel):
    collection: str = Field(min_length=3, max_length=63)
    description: str = Field(default="", max_length=500)


class KnowledgeBaseDeleteResponse(BaseModel):
    collection: str
    documents_removed: int = Field(ge=0)
    versions_removed: int = Field(ge=0)
    chunks_removed: int = Field(ge=0)
    vectors_removed: int = Field(ge=0)
    traces_preserved: bool = True


class DocumentSummary(BaseModel):
    document_id: str
    source: str
    logical_path: str
    title: str | None = None
    mime_type: str = ""
    chunk_count: int = Field(ge=0)
    version: int = Field(ge=1)
    is_active: bool = True
    added_at: str
    updated_at: str
    sha256: str = ""


class DocumentListResponse(BaseModel):
    collection: str
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)
    total: int = Field(ge=0)
    pages: int = Field(ge=0)
    documents: list[DocumentSummary] = Field(default_factory=list)


class DocumentDeleteResponse(BaseModel):
    collection: str
    document_id: str
    versions_removed: int = Field(ge=0)
    chunks_unbound: int = Field(ge=0)
    vectors_removed: int = Field(ge=0)
    traces_preserved: bool = True


class ReindexResponse(BaseModel):
    collection: str
    document_id: str
    status: str
    version: int | None = None
    chunks: int = Field(ge=0)
    vectors: int = Field(ge=0)
    message: str | None = None


class ImportJobFileStatus(BaseModel):
    relative_path: str
    status: str
    message: str | None = None
    document_id: str | None = None
    chunks: int = Field(default=0, ge=0)
    attempts: int = Field(default=0, ge=0)
    updated_at: str | None = None


class ImportJobSummary(BaseModel):
    job_id: str
    collection: str
    status: str
    total_files: int = Field(default=0, ge=0)
    processed_files: int = Field(default=0, ge=0)
    succeeded: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    retry_of: str | None = None
    error: str | None = None
    files: list[ImportJobFileStatus] = Field(default_factory=list)
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    deduplicated: bool = False


class ImportJobListResponse(BaseModel):
    jobs: list[ImportJobSummary] = Field(default_factory=list)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    collection: str = "default"
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of reranked hits to return.",
    )


class RetrieveResponse(BaseModel):
    query: str
    hits: list[RetrievalHit]
    trace_id: str


class AnswerRequest(RetrieveRequest):
    session_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    app: str
    environment: str
    data_dir: str
