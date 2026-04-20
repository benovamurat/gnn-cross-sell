"""Graph construction invariants.

These tests pin down the contract the rest of the library depends on:
symmetry, correct edge counts, row-stochastic normalization, and
support filtering behavior. They run on tiny hand-written baskets so
the expected values are easy to verify by hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cross_sell import build_copurchase_graph, generate_baskets
from gnn_cross_sell.graph import symmetric_normalize


def test_small_hand_crafted_counts() -> None:
    # Three baskets: (0,1,2) appears once, (1,2) appears twice.
    # With min_support=1 we get edges {0-1, 0-2, 1-2}.
    # Edge 1-2 has weight 3 (once inside the triple + twice alone).
    baskets = [[0, 1, 2], [1, 2], [1, 2]]
    cog = build_copurchase_graph(baskets, n_products=3, min_support=1)
    assert cog.graph.number_of_edges() == 3
    assert cog.graph[1][2]["weight"] == 3.0
    assert cog.graph[0][1]["weight"] == 1.0
    assert cog.graph[0][2]["weight"] == 1.0


def test_min_support_filters_edges() -> None:
    baskets = [[0, 1], [0, 1], [2, 3], [4, 5]]
    cog_all = build_copurchase_graph(baskets, n_products=6, min_support=1)
    assert cog_all.graph.number_of_edges() == 3
    cog_filt = build_copurchase_graph(baskets, n_products=6, min_support=2)
    # Only the (0, 1) edge survives after requiring support>=2.
    assert cog_filt.graph.number_of_edges() == 1
    assert cog_filt.graph[0][1]["weight"] == 2.0


def test_adjacency_is_symmetric() -> None:
    baskets = [[0, 1, 2], [1, 2, 3], [0, 3]]
    cog = build_copurchase_graph(baskets, n_products=4, min_support=1)
    dense = cog.adjacency.toarray()
    assert np.allclose(dense, dense.T)
    # No self-loops.
    assert np.all(np.diag(dense) == 0.0)


def test_row_normalization_is_stochastic() -> None:
    baskets = [[0, 1, 2], [1, 2, 3], [0, 3]]
    cog = build_copurchase_graph(baskets, n_products=4, min_support=1)
    rows = np.asarray(cog.row_normalized.sum(axis=1)).ravel()
    for r in rows:
        # Either zero (isolated node) or sums to 1.
        assert abs(r) < 1e-6 or abs(r - 1.0) < 1e-6


def test_synthetic_graph_sanity() -> None:
    data = generate_baskets(
        n_customers=400,
        n_products=80,
        n_categories=8,
        seed=0,
    )
    cog = build_copurchase_graph(
        data.transactions, n_products=data.n_products, min_support=2
    )
    # Tiny catalogs are dense once community structure kicks in; the
    # assertion just confirms the graph is non-trivial without being
    # the complete graph.
    density = cog.graph.number_of_edges() / max(
        data.n_products * (data.n_products - 1) / 2, 1
    )
    assert 0.005 < density < 0.5


def test_symmetric_normalize_diagonal_non_negative() -> None:
    baskets = [[0, 1, 2], [1, 2, 3], [0, 3]]
    cog = build_copurchase_graph(baskets, n_products=4, min_support=1)
    norm = symmetric_normalize(cog.adjacency).toarray()
    # Symmetric normalization includes self-loops so the diagonal is
    # strictly positive for every node with any neighbor.
    assert np.all(np.diag(norm) > 0.0)
    assert np.allclose(norm, norm.T, atol=1e-6)


@pytest.mark.parametrize("scheme", ["count", "jaccard", "pmi"])
def test_weight_schemes_preserve_sparsity(scheme: str) -> None:
    baskets = [[0, 1, 2], [1, 2], [2, 3], [0, 3, 1]]
    cog = build_copurchase_graph(
        baskets, n_products=4, min_support=1, weight_scheme=scheme
    )
    # Row-normalized adjacency should contain no negative values.
    assert (cog.row_normalized.data >= 0).all()
