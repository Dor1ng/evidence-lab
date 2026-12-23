from pathlib import Path

from app.config import Settings


def test_settings_create_runtime_directories(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sqlite_path=tmp_path / "data" / "test.db",
        chroma_path=tmp_path / "data" / "chroma",
        corpus_path=tmp_path / "data" / "corpus",
    )

    settings.ensure_directories()

    assert settings.sqlite_path.parent.is_dir()
    assert settings.chroma_path.is_dir()
    assert settings.corpus_path.is_dir()


def test_defaults_match_v1_strategy() -> None:
    settings = Settings(_env_file=None)

    assert settings.top_k == 5
    assert settings.candidate_pool_size is None
    assert settings.context_k == 5
    assert settings.rerank_mode == "linear"
    assert settings.rerank_vector_weight == 0.5
    assert settings.rerank_lexical_weight == 0.5
    assert settings.lexical_recall_enabled is True
    assert settings.lexical_heading_weight == 0.2
    assert settings.source_diversity_penalty == 0.05
    assert settings.context_dedup_enabled is True
    assert settings.rrf_k == 60
    assert settings.chunk_size_chars == 600
    assert settings.chunk_overlap_chars == 100
    assert settings.embedding_local_files_only is True
    assert settings.llm_max_retries == 2
    assert settings.llm_max_output_tokens == 800
    assert settings.llm_temperature == 0
