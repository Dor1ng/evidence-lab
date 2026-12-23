"""Environment-backed application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Runtime settings loaded from a local .env or process environment."""

    app_name: str = "EvidenceLab"
    agent_base_url: str = "http://127.0.0.1:8001"
    environment: str = "development"
    data_dir: Path = PROJECT_ROOT / "data"
    sqlite_path: Path = PROJECT_ROOT / "data" / "evidence_lab.db"
    chroma_path: Path = PROJECT_ROOT / "data" / "chroma"
    corpus_path: Path = PROJECT_ROOT / "data" / "corpus"

    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_api_key: str | None = None
    request_timeout_seconds: int = Field(default=60, ge=1, le=300)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_max_output_tokens: int = Field(default=800, ge=1, le=8192)
    llm_temperature: float = Field(default=0.0, ge=0, le=2)
    llm_input_cost_per_million_tokens: float = Field(default=2.0, ge=0)
    llm_output_cost_per_million_tokens: float = Field(default=8.0, ge=0)

    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_local_files_only: bool = True
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of reranked hits returned by retrieval APIs.",
    )
    candidate_pool_size: int | None = Field(
        default=None,
        ge=1,
        le=10_000,
        description="Optional pre-rerank candidate pool size override.",
    )
    context_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of ranked hits selected for the answer context.",
    )
    rerank_mode: Literal["none", "linear", "rrf", "cross_encoder"] = Field(
        default="linear",
        description=(
            "Reranking strategy: merge-only none, weighted linear score, "
            "reciprocal rank fusion, or a cross-encoder."
        ),
    )
    rerank_model: str = Field(
        default="BAAI/bge-reranker-base",
        min_length=1,
        description="Cross-encoder model id used when rerank_mode=cross_encoder.",
    )
    rerank_model_revision: str = Field(
        default="main",
        description=(
            "Cross-encoder model revision. It is part of the scorer cache key "
            "and is recorded with every rerank result."
        ),
    )
    rerank_max_length: int = Field(
        default=512,
        ge=32,
        le=2048,
        description="Maximum cross-encoder input length in tokens.",
    )
    rerank_batch_size: int = Field(
        default=16,
        ge=1,
        le=256,
        description="Batch size for cross-encoder scoring.",
    )
    rerank_device: str = Field(
        default="auto",
        min_length=1,
        description="Cross-encoder device: auto, cpu, cuda, or cuda:N.",
    )
    rerank_local_files_only: bool = Field(
        default=False,
        description="Load the cross-encoder only from the local Hugging Face cache.",
    )
    rerank_fallback: Literal["linear", "error"] = Field(
        default="linear",
        description=(
            "Behavior when the cross-encoder is unavailable: fall back to the "
            "linear reranker or propagate the error."
        ),
    )
    rerank_vector_weight: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Weight applied to the normalized vector score.",
    )
    rerank_lexical_weight: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Weight applied to the normalized lexical score.",
    )
    lexical_recall_enabled: bool = Field(
        default=True,
        description=(
            "Merge metadata-backed lexical candidates with vector candidates "
            "before reranking."
        ),
    )
    retrieval_index_mode: Literal["auto", "legacy", "fts"] = Field(
        default="auto",
        description=(
            "Lexical/candidate index backend. auto uses the collection-scoped "
            "FTS5/BM25 path when the collection mapping and FTS table exist, "
            "otherwise falls back to the legacy full-scan path; legacy forces "
            "the pre-task-04 path; fts requires a migrated collection."
        ),
    )
    fts_shortlist_size: int = Field(
        default=200,
        ge=5,
        le=5000,
        description=(
            "Number of collection-scoped BM25 rows fetched before the "
            "optional coverage rerank and final lexical truncation."
        ),
    )
    fts_ranking_mode: Literal["coverage", "bm25", "bilingual"] = Field(
        default="coverage",
        description=(
            "coverage: BM25 top-N shortlist followed by the existing "
            "equal-weight body/heading coverage score (quality-preserving "
            "default); bilingual: grouped Chinese-English concepts; bm25: pure FTS5 BM25 order (comparison / failure "
            "analysis)."
        ),
    )
    lexical_heading_weight: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description="Heading share of the lexical candidate score.",
    )
    source_diversity_penalty: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description=(
            "Optional penalty applied when the same source appears repeatedly "
            "during reranking."
        ),
    )
    context_dedup_enabled: bool = Field(
        default=True,
        description=(
            "Remove exact duplicate normalized Chunk text while selecting the "
            "answer context."
        ),
    )
    rrf_k: int = Field(
        default=60,
        ge=1,
        description="Rank constant used by reciprocal rank fusion.",
    )
    evidence_gate_enabled: bool = Field(
        default=False,
        description=(
            "Enable the pre-answer evidence sufficiency gate. Off by default "
            "so the V1 answer path is unchanged."
        ),
    )
    evidence_gate_score_source: Literal[
        "auto",
        "cross_encoder",
        "vector",
    ] = Field(
        default="auto",
        description=(
            "Raw score used by the gate. auto prefers the cross-encoder raw "
            "score when that reranker actually ran, then raw vector similarity."
        ),
    )
    evidence_gate_low_threshold: float | None = Field(
        default=None,
        description=(
            "Optional generic low threshold. Scores strictly below it are "
            "refused before the answer model is called. Overrides only the "
            "per-source low threshold when set."
        ),
    )
    evidence_gate_high_threshold: float | None = Field(
        default=None,
        description=(
            "Optional generic high threshold. Scores in [low, high) are the "
            "grey zone; scores at or above it are answered normally. "
            "Overrides only the per-source high threshold when set. Defaults "
            "to the resolved low threshold when neither is configured."
        ),
    )
    evidence_gate_vector_low_threshold: float | None = Field(
        default=None,
        description="Low threshold for raw vector similarity (dev-calibrated).",
    )
    evidence_gate_vector_high_threshold: float | None = Field(
        default=None,
        description="High threshold for raw vector similarity (dev-calibrated).",
    )
    evidence_gate_cross_encoder_low_threshold: float | None = Field(
        default=None,
        description="Low threshold for the raw cross-encoder score.",
    )
    evidence_gate_cross_encoder_high_threshold: float | None = Field(
        default=None,
        description="High threshold for the raw cross-encoder score.",
    )
    evidence_gate_threshold_version: str = Field(
        default="uncalibrated",
        description=(
            "Calibration profile identifier recorded with every gate decision."
        ),
    )
    chunk_size_chars: int = Field(default=600, ge=100, le=5000)
    chunk_overlap_chars: int = Field(default=100, ge=0, le=1000)
    max_upload_bytes: int = Field(
        default=50 * 1024 * 1024,
        ge=1,
        description="Maximum accepted upload/document size in bytes.",
    )
    pdf_max_pages: int = Field(
        default=200,
        ge=1,
        description="Maximum PDF pages processed per document.",
    )
    document_processing_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=600,
        description="Per-document parsing timeout for PDF/DOCX loaders.",
    )
    import_staging_dir: Path = PROJECT_ROOT / ".runtime" / "import_staging"
    import_job_workers: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Bounded worker count for background import jobs.",
    )

    # --- Task 06: bounded concurrency, caching, async LLM and SSE ---
    request_execution_mode: Literal["pool", "inline"] = Field(
        default="pool",
        description=(
            "pool: run blocking retrieval/generation in a bounded worker pool "
            "(task 06); inline: execute on the event loop (pre-task-06 "
            "control for load comparisons)."
        ),
    )
    request_worker_threads: int = Field(default=4, ge=1, le=32)
    request_queue_limit: int = Field(default=32, ge=1, le=512)
    request_queue_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        le=120,
    )
    embedding_max_concurrency: int = Field(default=2, ge=1, le=16)
    reranker_max_concurrency: int = Field(default=1, ge=1, le=8)
    embedding_cache_enabled: bool = Field(default=True)
    embedding_cache_max_entries: int = Field(default=256, ge=1, le=10000)
    embedding_preprocess_version: str = Field(
        default="query-expansion-v1",
        min_length=1,
    )
    llm_async_enabled: bool = Field(default=True)
    llm_total_deadline_seconds: float = Field(
        default=90.0,
        gt=0,
        le=600,
    )
    llm_async_max_connections: int = Field(default=20, ge=1, le=200)
    llm_async_max_keepalive_connections: int = Field(default=10, ge=0, le=200)
    llm_max_concurrency: int = Field(default=8, ge=1, le=64)
    sse_heartbeat_seconds: float = Field(default=15.0, gt=0, le=120)

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="EVIDENCELAB_",
        extra="ignore",
    )

    def ensure_directories(self) -> None:
        """Create runtime directories without touching source-controlled files."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self.corpus_path.mkdir(parents=True, exist_ok=True)
        self.import_staging_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
