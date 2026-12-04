"""Part 4.6: cross-encoder reranking.

Embedding search scores the query and each chunk separately. A cross-encoder reads the query
and a chunk together, which is slower but more accurate, so it only rescores the ~10
candidates the hybrid search already found.
"""
from __future__ import annotations

from functools import lru_cache

import config


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANK_MODEL)  # free, local, ~90 MB, downloaded on first use


def rerank(query: str, candidate_ids: list[str], chunk_lookup: dict, top_n: int | None = 3,
           text_field: str = "contextualized_text") -> list[str]:
    """Reorder candidate_ids by cross-encoder score and return the top_n (all of them if top_n is None)."""
    if not candidate_ids:
        return []
    pairs = [(query, chunk_lookup[cid][text_field]) for cid in candidate_ids]
    scores = get_reranker().predict(pairs)
    ranked = sorted(zip(candidate_ids, scores), key=lambda x: -x[1])
    ids = [cid for cid, _ in ranked]
    return ids if top_n is None else ids[:top_n]
