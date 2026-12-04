"""Parts 4.3–4.5: embedding search (Chroma), contextual BM25, and Reciprocal Rank Fusion.

The guide builds module-level globals. This file wraps them in a HybridIndex class, so the
Part 7 ablations can build several indexes side by side (with or without contextual prefixes).
"""
from __future__ import annotations

import re
import uuid
from functools import lru_cache

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

import config


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL)  # free, local, ~90 MB, downloaded on first use


@lru_cache(maxsize=1)
def get_chroma_client():
    # In memory: the corpus is ~35 chunks and rebuilds in about a second, so persisting
    # it to disk would only add a way for the index to go stale.
    return chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; punctuation is dropped, so 'refund.' matches 'refund'."""
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge ranked lists without needing their scores on the same scale: score = Σ 1/(k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=lambda cid: -scores[cid])


class HybridIndex:
    """Vector index plus BM25 index over the same text field of the same chunks."""

    def __init__(self, chunks: list[dict], text_field: str = "contextualized_text"):
        self.chunks = chunks
        self.ids = [c["chunk_id"] for c in chunks]
        self.texts = [c[text_field] for c in chunks]

        # 4.3: embeddings in Chroma (cosine distance on normalised vectors)
        embeddings = get_embedder().encode(self.texts, normalize_embeddings=True).tolist()
        self.collection = get_chroma_client().get_or_create_collection(
            f"policies-{uuid.uuid4().hex[:8]}", metadata={"hnsw:space": "cosine"}
        )
        self.collection.add(ids=self.ids, embeddings=embeddings, documents=self.texts)

        # 4.4: contextual BM25 over the same (contextualised) text
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])

    def vector_search(self, query: str, k: int = 10) -> list[str]:
        q = get_embedder().encode([query], normalize_embeddings=True).tolist()
        return self.collection.query(query_embeddings=q, n_results=min(k, len(self.ids)))["ids"][0]

    def bm25_search(self, query: str, k: int = 10) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.ids)), key=lambda i: -scores[i])
        return [self.ids[i] for i in ranked[:k]]

    def hybrid_search(self, query: str, k: int = 10) -> list[str]:
        """4.5: fuse the vector and BM25 rankings with RRF."""
        return reciprocal_rank_fusion([self.vector_search(query, k), self.bm25_search(query, k)])[:k]
