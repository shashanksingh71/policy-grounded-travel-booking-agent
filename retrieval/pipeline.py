"""The full retrieval pipeline: chunk -> contextualise -> embed + BM25 -> RRF fuse -> rerank.

Each stage can be switched off with RetrievalConfig. The Part 7 ablations use this to measure
what each stage actually contributes.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import config
from retrieval.chunking import chunk_all, load_policy_documents
from retrieval.contextual import attach_contexts
from retrieval.hybrid_search import HybridIndex
from retrieval.rerank import rerank


@dataclass(frozen=True)
class RetrievalConfig:
    use_context: bool = True  # embed/index the chunks with their contextual prefixes
    use_hybrid: bool = True  # BM25 + vectors with RRF (False = vectors only)
    use_rerank: bool = True  # cross-encoder over the fused candidates
    k: int = config.RETRIEVE_K
    top_n: int = config.TOP_N

    @property
    def name(self) -> str:
        parts = ["contextual" if self.use_context else "plain",
                 "hybrid" if self.use_hybrid else "vector-only"]
        if self.use_rerank:
            parts.append("rerank")
        return " + ".join(parts)


FULL = RetrievalConfig()
NO_RERANK = RetrievalConfig(use_rerank=False)
VECTOR_ONLY = RetrievalConfig(use_hybrid=False, use_rerank=False)
NO_CONTEXT = RetrievalConfig(use_context=False)
PLAIN_VECTOR_ONLY = RetrievalConfig(use_context=False, use_hybrid=False, use_rerank=False)  # naive-RAG baseline


@lru_cache(maxsize=1)
def load_chunks() -> tuple[list[dict], dict[str, dict]]:
    documents = load_policy_documents()
    chunks = attach_contexts(chunk_all(), documents)
    return chunks, {c["chunk_id"]: c for c in chunks}


def chunk_lookup() -> dict[str, dict]:
    return load_chunks()[1]


@lru_cache(maxsize=2)
def _index(use_context: bool) -> HybridIndex:
    chunks, _ = load_chunks()
    return HybridIndex(chunks, "contextualized_text" if use_context else "text")


class Retriever:
    def __init__(self, cfg: RetrievalConfig = FULL):
        self.cfg = cfg
        self.index = _index(cfg.use_context)
        self.text_field = "contextualized_text" if cfg.use_context else "text"

    def ranked_ids(self, query: str) -> list[str]:
        """Up to k chunk ids, best first, after every enabled stage."""
        if self.cfg.use_hybrid:
            candidates = self.index.hybrid_search(query, self.cfg.k)
        else:
            candidates = self.index.vector_search(query, self.cfg.k)
        if self.cfg.use_rerank:
            candidates = rerank(query, candidates, chunk_lookup(), top_n=None, text_field=self.text_field)
        return candidates

    def search(self, query: str) -> list[dict]:
        """The top_n chunks handed to the LLM."""
        lookup = chunk_lookup()
        return [lookup[cid] for cid in self.ranked_ids(query)[: self.cfg.top_n]]


@lru_cache(maxsize=8)
def get_retriever(cfg: RetrievalConfig = FULL) -> Retriever:
    return Retriever(cfg)
