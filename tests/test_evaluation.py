"""Ranking metric behavior."""

from __future__ import annotations

import pytest

from gnn_cross_sell import evaluate_recommender, ndcg_at_k, recall_at_k
from gnn_cross_sell.evaluation import mrr


def test_recall_and_ndcg_top1() -> None:
    assert recall_at_k([3, 1, 2], ground_truth=3, k=1) == 1.0
    assert recall_at_k([3, 1, 2], ground_truth=1, k=1) == 0.0
    assert ndcg_at_k([3, 1, 2], ground_truth=3, k=3) == 1.0


def test_ndcg_rank_penalty() -> None:
    top_hit = ndcg_at_k([5, 0, 0], 5, k=3)
    second_hit = ndcg_at_k([0, 5, 0], 5, k=3)
    third_hit = ndcg_at_k([0, 0, 5], 5, k=3)
    assert top_hit > second_hit > third_hit > 0.0


def test_mrr_basic() -> None:
    assert mrr([1, 2, 3], 1) == 1.0
    assert mrr([2, 1, 3], 1) == 0.5
    assert mrr([2, 3, 4], 1) == 0.0


def test_evaluate_aggregates_across_pairs() -> None:
    # Each pair's target equals the first element of its context; a
    # recommender that returns ``[context[0]]`` will be perfect.
    pairs = [([20, 10], 20), ([30, 40], 30), ([2, 1], 2)]

    class _Perfect:
        def recommend(self, context, k, exclude=None):
            del exclude
            return [int(context[0])] + list(range(k))

    result = evaluate_recommender(_Perfect(), pairs, k=5, exclude_context=False)
    assert result.recall == pytest.approx(1.0)
    assert result.n_samples == 3

    class _AlwaysEmpty:
        def recommend(self, context, k, exclude=None):
            del context, k, exclude
            return []

    zero = evaluate_recommender(_AlwaysEmpty(), pairs, k=5)
    assert zero.recall == 0.0
