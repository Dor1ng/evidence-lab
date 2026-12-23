"""Run the local UI with the evaluated bilingual retrieval profile."""

import os

import uvicorn


def main() -> None:
    # Apply only in this server process, before importing app.main.
    os.environ.update(
        EVIDENCELAB_RETRIEVAL_INDEX_MODE="auto",
        EVIDENCELAB_LEXICAL_RECALL_ENABLED="true",
        EVIDENCELAB_FTS_RANKING_MODE="bilingual",
        EVIDENCELAB_RERANK_MODE="linear",
        EVIDENCELAB_RERANK_VECTOR_WEIGHT="0.25",
        EVIDENCELAB_RERANK_LEXICAL_WEIGHT="0.75",
        EVIDENCELAB_SOURCE_DIVERSITY_PENALTY="0.025",
        EVIDENCELAB_CANDIDATE_POOL_SIZE="20",
        EVIDENCELAB_TOP_K="5",
        EVIDENCELAB_CONTEXT_K="3",
    )
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
