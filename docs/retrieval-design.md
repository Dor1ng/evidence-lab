# Retrieval design

## Pipeline

The retrieval path is:

`query normalization -> technical-term expansion -> vector + lexical recall
-> candidate merge -> hybrid rerank -> context selection`

The pre-rerank candidate pool size is
`min(max(top_k * 4, 20), collection_count)`. The retrieval response returns
the top `top_k` reranked hits, and the answer service selects the top
`context_k` of those hits for the model.

The service expands a query with:

- the normalized original query
- a compact keyword-only variant
- the joined terms used by lexical scoring

The compact variant comes from a general bilingual technical glossary. It
covers concepts such as retrieval, reranking, chunks, context, citations,
conflicts, refusal, timeout, retry, temperature, UI, and metrics. It does not
use whole benchmark-question templates, so an unknown user query remains
unchanged.

## Candidate generation

The vector store searches `min(max(top_k * 4, 20), collection_count)` vector
candidates before reranking. Candidate generation uses cosine similarity
against the configured embedding model.

In parallel, SQLite metadata provides a full-corpus lexical candidate list.
The lexical score combines body and heading coverage; the heading share is
controlled by `lexical_heading_weight`. Mixed Chinese/English queries use
language-aware coverage so an English source is not penalized merely because
the Chinese half of the query cannot match it.

Vector and lexical candidates are merged by reciprocal rank, capped to the
configured candidate pool, and then reranked. This allows a Chunk outside the
vector top-N to recover when the query has a strong exact term match.

## Hybrid reranking

The final score is:

`0.5 * normalized_vector_score + 0.5 * normalized_lexical_score`

The V1 default weights are `rerank_vector_weight=0.5` and
`rerank_lexical_weight=0.5`; both can be changed without changing code.

The lexical score combines the original query and its technical expansion
terms, with separate heading and body coverage. The original vector score is
retained as a tie-breaker.

When `source_diversity_penalty` is positive, the reranker discounts repeated
hits from the same source. The default is `0.05`.

Use temperature 0.2 when generating Claims.

## Context selection

The answer service sends the top 5 selected Chunks to the language model.
Context identifiers are assigned sequentially as `[C1]` through `[C5]`.
The model must cite only those identifiers.

When `context_dedup_enabled` is true, exact duplicates after whitespace and
case normalization are removed from the answer context. Duplicates are only
used as a fallback when the context would otherwise be shorter than
`context_k`.

## Claim mapping

The model returns a JSON object with an answer and a list of Claims. Each
Claim contains its text and citation IDs. The application maps those IDs to
stored Chunks and constructs canonical quotes and character offsets.

The model never supplies authoritative offsets. Offsets are copied from
SQLite metadata so invalid or hallucinated ranges cannot become citations.

The accepted payload, API response, and deterministic rejection rules are
frozen in [claim-contract.md](claim-contract.md).

## Failure behavior

- Missing selected evidence returns the shared refusal.
- Unknown citation IDs invalidate the model response.
- A factual Claim with no valid citation invalidates the response.
- A mismatch between answer markers and Claim citations invalidates the
  response.
- Rejected Claims remain visible in the persisted Trace for debugging.
