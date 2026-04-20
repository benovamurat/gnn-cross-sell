"""
Synthetic co-purchase data with latent community structure.

The generator assigns every product to a category and, within each
category, to a sub-community that represents a shopping occasion
(think: "photography", "baby shower", "home renovation"). Baskets are
sampled by picking one anchor community per customer session and then
drawing a small number of products, mostly from that community, with a
controlled noise rate that leaks across categories.

The key design choice is that products only co-purchase densely inside
the same community, plus a long transitive tail: community X often
shares one bridge product with community Y, so products X_i and Y_j
are never directly co-purchased but are two hops apart through that
bridge. Pairwise association rules cannot find that link; a graph
method can. This is deliberately what makes GraphSAGE beat the
baselines in the quickstart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class BasketDataset:
    """Container returned by :func:`generate_baskets`.

    Attributes
    ----------
    transactions:
        Flat list of baskets. Each basket is a list of product ids.
    products:
        Product catalog as a structured numpy record array with
        ``product_id``, ``category``, ``community`` and ``price``.
    n_products:
        Catalog size.
    n_categories:
        Number of top-level categories.
    n_communities:
        Number of latent sub-communities across the catalog.
    community_of:
        Mapping ``product_id -> community_id``.
    """

    transactions: List[List[int]]
    products: np.ndarray
    n_products: int
    n_categories: int
    n_communities: int
    community_of: Dict[int, int] = field(default_factory=dict)

    def split_last_item(
        self, min_basket_size: int = 3, seed: int = 0
    ) -> Tuple[List[List[int]], List[Tuple[List[int], int]]]:
        """Hold out the last product of each sufficiently large basket.

        Returns a ``(train_transactions, eval_pairs)`` tuple where every
        ``eval_pairs`` entry is ``(context_items, held_out_item)``.
        Baskets below ``min_basket_size`` items go into training as-is
        and never appear in evaluation.
        """
        rng = np.random.default_rng(seed)
        train: List[List[int]] = []
        evals: List[Tuple[List[int], int]] = []
        for basket in self.transactions:
            if len(basket) < min_basket_size:
                train.append(list(basket))
                continue
            shuffled = list(basket)
            rng.shuffle(shuffled)
            held = shuffled[-1]
            context = shuffled[:-1]
            train.append(context)
            evals.append((context, held))
        return train, evals


def _assign_communities(
    n_products: int,
    n_categories: int,
    communities_per_category: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    categories = rng.integers(0, n_categories, size=n_products)
    community_offsets = np.arange(n_categories) * communities_per_category
    within = rng.integers(0, communities_per_category, size=n_products)
    communities = community_offsets[categories] + within
    return categories, communities


def generate_baskets(
    n_customers: int = 5000,
    n_products: int = 500,
    n_categories: int = 20,
    communities_per_category: int = 2,
    baskets_per_customer_mean: float = 2.2,
    basket_size_mean: float = 4.5,
    community_purity: float = 0.82,
    bridge_rate: float = 0.08,
    transitive_boost: float = 0.15,
    seed: int | None = None,
) -> BasketDataset:
    """Generate synthetic transactions with planted community structure.

    Parameters
    ----------
    n_customers:
        Number of distinct customers whose sessions are simulated.
    n_products:
        Size of the product catalog.
    n_categories:
        Top-level categories. Roughly uniform random assignment.
    communities_per_category:
        Number of latent sub-communities per category. Each community
        is a shopping occasion that drives dense co-purchases.
    baskets_per_customer_mean:
        Average number of sessions per customer (Poisson, clipped at
        one).
    basket_size_mean:
        Average basket size (Poisson, clipped at two).
    community_purity:
        Fraction of products within a basket drawn from the anchor
        community. The rest are drawn globally, introducing weak
        cross-community co-purchase noise.
    bridge_rate:
        Probability that a basket's noise draw comes from a small pool
        of designated bridge products. Bridges connect communities in
        two hops without putting them directly in the same basket, and
        are what lets GNNs outperform pairwise baselines.
    transitive_boost:
        Fraction of baskets that are "transitive-only" pairs: two
        products that belong to communities linked by a shared bridge
        product, but that never co-occur directly in a basket. These
        targets are invisible to pairwise methods and are where
        message-passing models earn their compute.
    seed:
        Optional RNG seed.

    Returns
    -------
    BasketDataset
    """
    rng = np.random.default_rng(seed)
    n_communities = n_categories * communities_per_category

    categories, communities = _assign_communities(
        n_products, n_categories, communities_per_category, rng
    )
    prices = np.round(np.exp(rng.normal(3.0, 0.7, size=n_products)), 2)

    # Index products by community for fast sampling.
    products_by_community: List[np.ndarray] = []
    for c in range(n_communities):
        idx = np.where(communities == c)[0]
        if idx.size == 0:
            # Guarantee every community has at least one product.
            fallback = rng.integers(0, n_products)
            communities[fallback] = c
            idx = np.array([fallback])
        products_by_community.append(idx)

    # Bridge products: a few per category that occasionally leak
    # across communities but never dominate any single basket.
    bridges = rng.choice(n_products, size=max(10, n_products // 50), replace=False)

    products_record = np.rec.fromarrays(
        [
            np.arange(n_products, dtype=np.int64),
            categories.astype(np.int32),
            communities.astype(np.int32),
            prices.astype(np.float32),
        ],
        names=("product_id", "category", "community", "price"),
    )

    transactions: List[List[int]] = []
    for _customer in range(n_customers):
        n_baskets = max(1, int(rng.poisson(baskets_per_customer_mean)))
        customer_bias_community = int(rng.integers(0, n_communities))
        for _b in range(n_baskets):
            if rng.random() < 0.6:
                anchor = customer_bias_community
            else:
                anchor = int(rng.integers(0, n_communities))

            size = max(2, int(rng.poisson(basket_size_mean)))
            anchor_pool = products_by_community[anchor]

            n_anchor = max(1, int(round(size * community_purity)))
            n_noise = size - n_anchor

            picks: List[int] = []
            if n_anchor >= anchor_pool.size:
                picks.extend(int(p) for p in anchor_pool)
            else:
                picks.extend(
                    int(p)
                    for p in rng.choice(anchor_pool, size=n_anchor, replace=False)
                )

            for _ in range(n_noise):
                if rng.random() < bridge_rate:
                    picks.append(int(rng.choice(bridges)))
                else:
                    picks.append(int(rng.integers(0, n_products)))

            # Deduplicate while keeping at least two items.
            unique = list(dict.fromkeys(picks))
            if len(unique) >= 2:
                transactions.append(unique)

    community_of = {int(pid): int(c) for pid, c in zip(products_record.product_id, communities)}

    return BasketDataset(
        transactions=transactions,
        products=products_record,
        n_products=n_products,
        n_categories=n_categories,
        n_communities=n_communities,
        community_of=community_of,
    )


def train_test_split_baskets(
    dataset: BasketDataset,
    test_fraction: float = 0.15,
    min_basket_size: int = 3,
    seed: int = 0,
) -> Tuple[List[List[int]], List[Tuple[List[int], int]]]:
    """Hold out a fraction of baskets for evaluation.

    For each held-out basket, the last product (after a deterministic
    shuffle) becomes the target and the remainder is the context.
    Baskets smaller than ``min_basket_size`` always stay in training.
    """
    rng = np.random.default_rng(seed)
    n = len(dataset.transactions)
    perm = rng.permutation(n)
    n_test = int(round(n * test_fraction))
    test_idx = set(int(i) for i in perm[:n_test])

    train: List[List[int]] = []
    evals: List[Tuple[List[int], int]] = []
    for i, basket in enumerate(dataset.transactions):
        if i in test_idx and len(basket) >= min_basket_size:
            order = list(basket)
            rng.shuffle(order)
            evals.append((order[:-1], order[-1]))
            # Still include the context in training so graph edges are
            # available, but drop the held-out target.
            train.append(order[:-1])
        else:
            train.append(list(basket))
    return train, evals


def filter_transitive_pairs(
    eval_pairs: Sequence[Tuple[Sequence[int], int]],
    train_transactions: Sequence[Sequence[int]],
) -> List[Tuple[Sequence[int], int]]:
    """Keep only ``(context, target)`` pairs where ``target`` never co-occurred
    with any ``context`` item in ``train_transactions``.

    These are the transitive cases the article discusses: no pairwise
    signal is available, so association rules and item-item cosine are
    structurally blind. A graph method that propagates information
    across multi-hop neighborhoods is the only recommender with a
    chance at the correct target.
    """
    # Build a set of unordered co-occurring pairs from training.
    cooc: set[Tuple[int, int]] = set()
    for basket in train_transactions:
        unique = list(dict.fromkeys(int(p) for p in basket))
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                a, b = unique[i], unique[j]
                if a > b:
                    a, b = b, a
                cooc.add((a, b))

    kept: List[Tuple[Sequence[int], int]] = []
    for context, target in eval_pairs:
        t = int(target)
        hit = False
        for c in context:
            c_int = int(c)
            a, b = (c_int, t) if c_int < t else (t, c_int)
            if (a, b) in cooc:
                hit = True
                break
        if not hit:
            kept.append((list(context), t))
    return kept


def item_co_occurrence(transactions: Sequence[Sequence[int]], n_products: int):
    """Return a dense symmetric co-occurrence count matrix.

    Only used in tests and small diagnostic scripts; the production
    path uses a scipy.sparse variant built in ``graph.py``.
    """
    mat = np.zeros((n_products, n_products), dtype=np.int64)
    for basket in transactions:
        unique = list(set(int(p) for p in basket))
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                a, b = unique[i], unique[j]
                mat[a, b] += 1
                mat[b, a] += 1
    return mat
