"""GraphSAGE training and inference behavior.

All tests in this file are skipped on torch-free installs so the test
suite stays green without the optional dependency.
"""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cross_sell import (
    GraphSAGE,
    LightGCN,
    LightGCNConfig,
    SAGETrainingConfig,
    build_copurchase_graph,
    evaluate_recommender,
    generate_baskets,
    train_test_split_baskets,
)

torch = pytest.importorskip("torch")


def _small_dataset():
    data = generate_baskets(
        n_customers=800,
        n_products=120,
        n_categories=8,
        communities_per_category=2,
        community_purity=0.85,
        bridge_rate=0.10,
        seed=0,
    )
    train, evals = train_test_split_baskets(data, test_fraction=0.2, seed=0)
    cog = build_copurchase_graph(train, n_products=data.n_products, min_support=2)
    return data, train, evals, cog


def test_graphsage_converges_and_ranks_above_random() -> None:
    data, _train, evals, cog = _small_dataset()
    model = GraphSAGE(in_dim=32, hidden_dims=(32, 16), seed=0).fit(
        cog.adjacency,
        config=SAGETrainingConfig(
            epochs=12, batch_size=256, lr=1e-2, neighbor_samples=(10, 6), n_negatives=4
        ),
    )
    # Training loss should strictly decrease from the first epoch to the
    # last (at least on this tiny tuned case).
    history = getattr(model, "_history", [])
    assert len(history) >= 5
    assert history[-1] < history[0] - 1e-3

    emb = model.embeddings()
    assert emb.shape[0] == data.n_products
    assert np.isfinite(emb).all()

    sample = evals[: min(100, len(evals))]
    result = evaluate_recommender(model, sample, k=10)
    # The random baseline would have recall@10 of ~10/n_products = ~0.08.
    # We expect to beat that comfortably on planted-community data.
    assert result.recall > 0.12


def test_graphsage_accepts_external_features() -> None:
    _, _train, _evals, cog = _small_dataset()
    feats = np.random.default_rng(0).normal(
        0.0, 0.1, size=(cog.n_products, 16)
    ).astype(np.float32)
    model = GraphSAGE(in_dim=16, hidden_dims=(16, 16), seed=0).fit(
        cog.adjacency,
        feature_matrix=feats,
        config=SAGETrainingConfig(
            epochs=3, batch_size=256, lr=1e-2, neighbor_samples=(8, 4), n_negatives=2
        ),
    )
    emb = model.embeddings()
    assert emb.shape == (cog.n_products, 16)


@pytest.mark.parametrize("aggregator", ["mean", "max"])
def test_graphsage_aggregators(aggregator: str) -> None:
    _, _train, _evals, cog = _small_dataset()
    model = GraphSAGE(
        in_dim=16, hidden_dims=(16, 16), aggregator=aggregator, seed=0
    ).fit(
        cog.adjacency,
        config=SAGETrainingConfig(
            epochs=2, batch_size=128, lr=1e-2, neighbor_samples=(6, 4), n_negatives=2
        ),
    )
    recs = model.recommend(context=[0, 1, 2], k=5)
    assert len(recs) <= 5
    assert all(isinstance(i, int) for i in recs)


def test_lightgcn_produces_valid_recommendations() -> None:
    _, _train, evals, cog = _small_dataset()
    model = LightGCN(embedding_dim=32, n_layers=2, seed=0).fit(
        cog.adjacency,
        config=LightGCNConfig(epochs=10, batch_size=256, lr=5e-3, n_negatives=2),
    )
    emb = model.embeddings()
    assert emb.shape[0] == cog.n_products
    assert np.isfinite(emb).all()
    recs = model.recommend(context=[0, 1, 2], k=5)
    assert len(recs) == 5
    # Evaluate on a handful of held-out pairs.
    result = evaluate_recommender(model, evals[:50], k=10)
    assert 0.0 <= result.recall <= 1.0
