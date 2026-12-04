"""Part 6.2: standard information-retrieval metrics, plus a retrieval-only evaluator.

retrieved: ranked chunk ids, best first. relevant: the hand-labelled relevant_policy_chunks.
"""
from __future__ import annotations

import math


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Of the top k retrieved, what fraction is relevant? |top_k ∩ R| / k"""
    top_k = retrieved[:k]
    return sum(1 for c in top_k if c in relevant) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Of all relevant chunks, what fraction is in the top k? |top_k ∩ R| / |R|"""
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    return sum(1 for c in top_k if c in relevant) / len(relevant)


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant hit (0 if there is none)."""
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """DCG@k / ideal DCG@k with binary relevance. Rewards relevant chunks ranked higher."""
    dcg = sum(1 / math.log2(i + 1) for i, c in enumerate(retrieved[:k], start=1) if c in relevant)
    ideal_dcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def score_ranking(retrieved: list[str], relevant: set[str], k: int = 3) -> dict[str, float]:
    return {
        f"precision@{k}": precision_at_k(retrieved, relevant, k),
        f"recall@{k}": recall_at_k(retrieved, relevant, k),
        "mrr": mrr(retrieved, relevant),
        f"ndcg@{k}": ndcg_at_k(retrieved, relevant, k),
    }


def evaluate_retrieval(tasks: list[dict], retriever, k: int = 3) -> dict:
    """Run the retriever on every task's policy_query and average the metrics.

    No LLM is involved, so this costs no API calls and can run for every retrieval ablation.
    Tasks without labelled chunks (e.g. "unknown booking id") are skipped.
    """
    per_task = []
    for task in tasks:
        relevant = set(task.get("relevant_policy_chunks") or [])
        if not relevant or not task.get("policy_query"):
            continue
        ranked = retriever.ranked_ids(task["policy_query"])
        per_task.append({"id": task["id"], "retrieved": ranked[:k], **score_ranking(ranked, relevant, k)})
    keys = [f"precision@{k}", f"recall@{k}", "mrr", f"ndcg@{k}"]
    avg = {key: (sum(t[key] for t in per_task) / len(per_task) if per_task else 0.0) for key in keys}
    return {"n": len(per_task), "avg": avg, "per_task": per_task}
