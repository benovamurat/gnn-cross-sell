"""
Quickstart: build a co-purchase graph from synthetic baskets, train a
GraphSAGE model on it, and score it against the classical baselines.

Run from the repo root with::

    python examples/quickstart.py

The run is deliberately small so it finishes in well under a minute on
a laptop CPU. Scale up ``n_customers``, ``n_products``, and the
training config to see how the numbers move.
"""

from __future__ import annotations

import time

from gnn_cross_sell import (
    AssociationRulesRecommender,
    GraphSAGE,
    ItemItemCosineRecommender,
    LightGCN,
    LightGCNConfig,
    PopularityRecommender,
    SAGETrainingConfig,
    build_copurchase_graph,
    evaluate_recommender,
    filter_transitive_pairs,
    generate_baskets,
    train_test_split_baskets,
)


def main() -> None:
    print("Generating synthetic transactions ...")
    data = generate_baskets(
        n_customers=3000,
        n_products=400,
        n_categories=16,
        communities_per_category=2,
        community_purity=0.85,
        bridge_rate=0.10,
        seed=13,
    )
    print(
        f"  baskets={len(data.transactions):,}  "
        f"products={data.n_products}  "
        f"communities={data.n_communities}"
    )

    train, evals = train_test_split_baskets(data, test_fraction=0.15, seed=0)
    print(f"  train baskets={len(train):,}  held-out pairs={len(evals):,}")

    print("\nBuilding co-purchase graph ...")
    cog = build_copurchase_graph(train, n_products=data.n_products, min_support=2)
    print(
        f"  nodes={cog.graph.number_of_nodes()}  "
        f"edges={cog.graph.number_of_edges()}  "
        f"density={cog.graph.number_of_edges() / max(cog.n_products * (cog.n_products - 1) / 2, 1):.4f}"
    )

    k = 10
    print(f"\nTraining and scoring (recall@{k}):\n")

    pop = PopularityRecommender().fit(train, n_products=data.n_products)
    ar = AssociationRulesRecommender(min_support=0.0005, min_confidence=0.02).fit(
        train, n_products=data.n_products
    )
    ii = ItemItemCosineRecommender().fit(train, n_products=data.n_products)

    t0 = time.time()
    sage = GraphSAGE(in_dim=64, hidden_dims=(64, 32), seed=0).fit(
        cog.adjacency,
        config=SAGETrainingConfig(
            epochs=15,
            batch_size=512,
            lr=1e-2,
            neighbor_samples=(15, 8),
            n_negatives=4,
        ),
    )
    sage_time = time.time() - t0

    t0 = time.time()
    lgc = LightGCN(embedding_dim=64, n_layers=3, seed=0).fit(
        cog.adjacency,
        config=LightGCNConfig(
            epochs=40, batch_size=1024, lr=5e-3, n_negatives=3
        ),
    )
    lgc_time = time.time() - t0

    recommenders = [
        ("Popularity", pop, 0.0),
        ("Association Rules", ar, 0.0),
        ("Item-Item Cosine", ii, 0.0),
        ("LightGCN", lgc, lgc_time),
        ("GraphSAGE", sage, sage_time),
    ]

    sample = evals[: min(len(evals), 400)]
    print(f"{'Recommender':<22} {'recall@10':>10} {'ndcg@10':>10} {'mrr':>8} {'train_s':>10}")
    print("-" * 65)
    for name, recc, fit_time in recommenders:
        r = evaluate_recommender(recc, sample, k=k).as_dict()
        print(
            f"{name:<22} "
            f"{r['recall@10']:>10.3f} "
            f"{r['ndcg@10']:>10.3f} "
            f"{r['mrr']:>8.3f} "
            f"{fit_time:>10.2f}"
        )

    transitive = filter_transitive_pairs(evals, train)
    if transitive:
        print(
            f"\nTransitive-only evaluation "
            f"({len(transitive)} pairs where context and target never co-purchased in training):\n"
        )
        print(f"{'Recommender':<22} {'recall@20':>10} {'ndcg@20':>10} {'mrr':>8}")
        print("-" * 55)
        for name, recc, _ in recommenders:
            r = evaluate_recommender(
                recc, transitive[: min(len(transitive), 200)], k=20
            ).as_dict()
            print(
                f"{name:<22} "
                f"{r['recall@20']:>10.3f} "
                f"{r['ndcg@20']:>10.3f} "
                f"{r['mrr']:>8.3f}"
            )


if __name__ == "__main__":
    main()
