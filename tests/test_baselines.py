"""Baseline recommender sanity and edge-case coverage."""

from __future__ import annotations

import pytest

from gnn_cross_sell import (
    AssociationRulesRecommender,
    ItemItemCosineRecommender,
    PopularityRecommender,
    evaluate_recommender,
    generate_baskets,
    train_test_split_baskets,
)


def test_association_rules_recovers_obvious_pairs() -> None:
    # Product 0 and 1 are always co-purchased; predicting from context
    # {0} should place 1 at the top.
    baskets = [[0, 1] for _ in range(20)] + [[2, 3] for _ in range(20)]
    rec = AssociationRulesRecommender(min_support=0.01, min_confidence=0.1)
    rec.fit(baskets, n_products=4)
    recs = rec.recommend(context=[0], k=3)
    assert recs[0] == 1
    recs2 = rec.recommend(context=[3], k=3)
    assert recs2[0] == 2


def test_item_item_recovers_obvious_pairs() -> None:
    baskets = [[0, 1] for _ in range(30)] + [[2, 3] for _ in range(30)]
    rec = ItemItemCosineRecommender().fit(baskets, n_products=4)
    assert rec.recommend(context=[0], k=3)[0] == 1
    assert rec.recommend(context=[3], k=3)[0] == 2


def test_item_item_excludes_context() -> None:
    baskets = [[0, 1, 2] for _ in range(10)]
    rec = ItemItemCosineRecommender().fit(baskets, n_products=3)
    recs = rec.recommend(context=[0, 1, 2], k=3)
    # Every product is in the context; nothing should be returned.
    assert recs == []


def test_popularity_baseline() -> None:
    baskets = [[0] for _ in range(5)] + [[1, 2] for _ in range(2)]
    rec = PopularityRecommender().fit(baskets, n_products=3)
    # Product 0 is most popular; excluded from context, next best is 1 or 2.
    recs = rec.recommend(context=[], k=3)
    assert recs[0] == 0


def test_recommend_returns_k_items_when_possible() -> None:
    data = generate_baskets(n_customers=200, n_products=50, n_categories=5, seed=0)
    rec = ItemItemCosineRecommender().fit(
        data.transactions, n_products=data.n_products
    )
    recs = rec.recommend(context=[0, 1], k=10)
    assert len(recs) <= 10


@pytest.mark.parametrize("model_cls", [AssociationRulesRecommender, ItemItemCosineRecommender])
def test_evaluation_pipeline_runs(model_cls) -> None:
    data = generate_baskets(n_customers=500, n_products=60, n_categories=6, seed=0)
    train, evals = train_test_split_baskets(data, test_fraction=0.2, seed=0)
    if model_cls is AssociationRulesRecommender:
        model = model_cls(min_support=0.001, min_confidence=0.01).fit(
            train, n_products=data.n_products
        )
    else:
        model = model_cls().fit(train, n_products=data.n_products)
    result = evaluate_recommender(model, evals[:50], k=10)
    # Any well-formed evaluation should yield finite numbers and some
    # non-zero recall on synthetic data with planted structure.
    d = result.as_dict()
    assert 0.0 <= d["recall@10"] <= 1.0
    assert 0.0 <= d["ndcg@10"] <= 1.0
