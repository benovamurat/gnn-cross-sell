"""
Side-by-side comparison of the three cross-sell families covered by
this library: association rules, item-item cosine similarity, and
graph neural networks (GraphSAGE + LightGCN).

The script runs at three different catalog sizes so you can see how
the methods behave as the graph grows. Graph methods get relatively
stronger as the catalog grows, which is the article's central claim
about when the computational overhead is worth it.

Run with::

    python examples/compare_methods.py
"""

from __future__ import annotations

import time
from typing import List, Tuple

from gnn_cross_sell import (
    AssociationRulesRecommender,
    GraphSAGE,
    ItemItemCosineRecommender,
    LightGCN,
    LightGCNConfig,
    SAGETrainingConfig,
    build_copurchase_graph,
    evaluate_recommender,
    generate_baskets,
    train_test_split_baskets,
)


SIZES: List[Tuple[str, dict]] = [
    ("small", dict(n_customers=1500, n_products=200, n_categories=10)),
    ("medium", dict(n_customers=3000, n_products=400, n_categories=16)),
    ("large", dict(n_customers=5000, n_products=600, n_categories=20)),
]


def run_one(label: str, params: dict) -> None:
    print(f"\n=== {label.upper()}: {params} ===")
    data = generate_baskets(
        seed=7,
        communities_per_category=2,
        community_purity=0.85,
        bridge_rate=0.10,
        **params,
    )
    train, evals = train_test_split_baskets(data, test_fraction=0.15, seed=0)
    cog = build_copurchase_graph(train, n_products=data.n_products, min_support=2)
    print(
        f"baskets={len(data.transactions):,}  "
        f"edges={cog.graph.number_of_edges():,}  "
        f"eval pairs={len(evals):,}"
    )

    models = [
        ("AssocRules", AssociationRulesRecommender(min_support=0.0005, min_confidence=0.02)),
        ("ItemItem", ItemItemCosineRecommender()),
    ]

    baseline_fits: List[Tuple[str, object, float]] = []
    for name, m in models:
        t0 = time.time()
        m.fit(train, n_products=data.n_products)
        baseline_fits.append((name, m, time.time() - t0))

    t0 = time.time()
    sage = GraphSAGE(in_dim=64, hidden_dims=(64, 32), seed=0).fit(
        cog.adjacency,
        config=SAGETrainingConfig(
            epochs=15, batch_size=512, lr=1e-2, neighbor_samples=(15, 8), n_negatives=4
        ),
    )
    sage_time = time.time() - t0

    t0 = time.time()
    lgc = LightGCN(embedding_dim=64, n_layers=3, seed=0).fit(
        cog.adjacency,
        config=LightGCNConfig(epochs=40, batch_size=1024, lr=5e-3, n_negatives=3),
    )
    lgc_time = time.time() - t0

    rows = list(baseline_fits) + [("GraphSAGE", sage, sage_time), ("LightGCN", lgc, lgc_time)]

    sample = evals[: min(len(evals), 400)]
    print(f"{'model':<14} {'recall@10':>10} {'ndcg@10':>10} {'mrr':>8} {'fit_s':>10}")
    for name, m, t in rows:
        r = evaluate_recommender(m, sample, k=10).as_dict()
        print(
            f"{name:<14} "
            f"{r['recall@10']:>10.3f} "
            f"{r['ndcg@10']:>10.3f} "
            f"{r['mrr']:>8.3f} "
            f"{t:>10.2f}"
        )


def main() -> None:
    for label, params in SIZES:
        run_one(label, params)


if __name__ == "__main__":
    main()
