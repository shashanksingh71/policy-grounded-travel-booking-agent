"""RRF and IR metrics on small cases computed by hand. No models, no API."""
import math

import pytest

from eval.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from retrieval.hybrid_search import reciprocal_rank_fusion, tokenize


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]])
    assert fused[0] == "b"  # ranks 2 and 1 beat ranks 1 and 3
    assert set(fused) == {"a", "b", "c"}


def test_rrf_includes_items_from_either_list():
    assert set(reciprocal_rank_fusion([["a"], ["z"]])) == {"a", "z"}


def test_tokenize_drops_punctuation():
    assert tokenize("Refund, 50%!") == ["refund", "50"]


def test_precision_recall():
    retrieved, relevant = ["a", "x", "b"], {"a", "b", "c"}
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, set(), 3) == 0.0


def test_mrr():
    assert mrr(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert mrr(["x"], {"a"}) == 0.0


def test_ndcg():
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 3) == pytest.approx(1.0)
    # one relevant item, found at rank 2: (1/log2(3)) / (1/log2(2))
    assert ndcg_at_k(["x", "a"], {"a"}, 3) == pytest.approx(1 / math.log2(3))
