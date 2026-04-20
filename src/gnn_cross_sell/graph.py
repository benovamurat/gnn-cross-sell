"""
Build the product co-purchase graph from raw basket transactions.

Two views are produced from the same pass over the data:

- A :class:`networkx.Graph` with edge weights equal to co-purchase
  counts, plus node attributes ``degree`` and ``strength`` (weighted
  degree). Useful for diagnostics, community detection, visualization.
- A :class:`scipy.sparse.csr_matrix` row-normalized adjacency that is
  the operational input to the GNN layers. Row-normalization is a
  symmetric choice that avoids popularity bias: a hub product does not
  pour more mass into its neighbors than a low-degree product does.

The minimum support filter (``min_support``) drops edges observed in
fewer than that many baskets. The default of 2 removes accidental
co-occurrence between otherwise unrelated products.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy import sparse


@dataclass
class CoPurchaseGraph:
    """Bundle of graph representations emitted by :func:`build_copurchase_graph`.

    Attributes
    ----------
    graph:
        NetworkX graph with co-purchase edges and weighted degrees.
    adjacency:
        Sparse unweighted adjacency (CSR) over all catalog products.
        Non-zero entries indicate an edge passing the ``min_support``
        threshold.
    weights:
        Sparse weighted adjacency (CSR) with co-purchase counts.
    row_normalized:
        Row-stochastic adjacency (CSR). Used as the propagation
        operator in LightGCN and the mean-aggregation GraphSAGE layer.
    n_products:
        Catalog size.
    edge_list:
        Non-zero upper triangular entries as ``(i, j, weight)`` tuples.
    """

    graph: nx.Graph
    adjacency: sparse.csr_matrix
    weights: sparse.csr_matrix
    row_normalized: sparse.csr_matrix
    n_products: int
    edge_list: List[Tuple[int, int, int]]


def build_copurchase_graph(
    transactions: Sequence[Sequence[int]],
    n_products: int | None = None,
    min_support: int = 2,
    weight_scheme: str = "count",
) -> CoPurchaseGraph:
    """Construct the product co-purchase graph from basket transactions.

    Parameters
    ----------
    transactions:
        Iterable of baskets. Each basket is an iterable of product ids
        (integers). Duplicates inside a basket are ignored.
    n_products:
        Optional explicit catalog size. If omitted, it is inferred as
        ``max(observed_id) + 1``, which means catalog-wide isolated
        products will not appear as nodes unless they show up in at
        least one basket.
    min_support:
        Minimum number of baskets an edge must appear in. Default 2
        drops noisy single-observation co-occurrences.
    weight_scheme:
        One of ``"count"`` (raw co-purchase count), ``"jaccard"``
        (|A cap B| / |A cup B| using single-product basket counts),
        or ``"pmi"`` (positive pointwise mutual information). The
        graph stores raw counts on ``weights`` regardless; this flag
        controls what the row-normalization operates on.
    """
    if weight_scheme not in {"count", "jaccard", "pmi"}:
        raise ValueError(f"unknown weight_scheme: {weight_scheme}")

    transactions = [list(dict.fromkeys(int(p) for p in b)) for b in transactions]

    observed_max = -1
    item_counts: dict[int, int] = {}
    total_baskets = 0
    for basket in transactions:
        if len(basket) < 2:
            continue
        total_baskets += 1
        for p in basket:
            if p > observed_max:
                observed_max = p
            item_counts[p] = item_counts.get(p, 0) + 1

    if n_products is None:
        n_products = observed_max + 1
    if n_products <= 0:
        raise ValueError("n_products must be positive")

    # Pairwise count accumulator using a Python dict keyed by (i, j)
    # with i < j. For 500-sku / ~10k-basket scale this is faster than
    # materializing the dense outer product and far lighter in memory.
    pair_counts: dict[Tuple[int, int], int] = {}
    for basket in transactions:
        if len(basket) < 2:
            continue
        basket_sorted = sorted(int(p) for p in basket if 0 <= int(p) < n_products)
        m = len(basket_sorted)
        for i in range(m):
            a = basket_sorted[i]
            for j in range(i + 1, m):
                b = basket_sorted[j]
                key = (a, b)
                pair_counts[key] = pair_counts.get(key, 0) + 1

    # Drop edges below support threshold.
    edges: List[Tuple[int, int, int]] = [
        (i, j, c) for (i, j), c in pair_counts.items() if c >= min_support
    ]

    # Build sparse weighted adjacency (symmetric).
    if edges:
        rows = np.fromiter((e[0] for e in edges), dtype=np.int64, count=len(edges))
        cols = np.fromiter((e[1] for e in edges), dtype=np.int64, count=len(edges))
        counts = np.fromiter((e[2] for e in edges), dtype=np.float32, count=len(edges))
    else:
        rows = np.zeros(0, dtype=np.int64)
        cols = np.zeros(0, dtype=np.int64)
        counts = np.zeros(0, dtype=np.float32)

    sym_rows = np.concatenate([rows, cols])
    sym_cols = np.concatenate([cols, rows])
    sym_vals = np.concatenate([counts, counts])

    weights = sparse.csr_matrix(
        (sym_vals, (sym_rows, sym_cols)), shape=(n_products, n_products)
    )
    adjacency = weights.copy()
    adjacency.data = np.ones_like(adjacency.data, dtype=np.float32)

    # Compute the weights that feed into normalization.
    if weight_scheme == "count":
        weighted = weights
    elif weight_scheme == "jaccard":
        weighted = _jaccard_weights(weights, item_counts, n_products)
    else:
        weighted = _pmi_weights(weights, item_counts, total_baskets, n_products)

    # Row-normalize. Empty rows stay at zero (float-safe).
    row_sums = np.asarray(weighted.sum(axis=1)).ravel()
    inv = np.zeros_like(row_sums, dtype=np.float32)
    mask = row_sums > 0
    inv[mask] = 1.0 / row_sums[mask]
    d_inv = sparse.diags(inv)
    row_normalized = (d_inv @ weighted).tocsr()

    g = nx.Graph()
    g.add_nodes_from(range(n_products))
    for a, b, c in edges:
        g.add_edge(int(a), int(b), weight=float(c))
    # Attach weighted degree for convenience.
    for node, strength in g.degree(weight="weight"):
        g.nodes[node]["strength"] = float(strength)

    return CoPurchaseGraph(
        graph=g,
        adjacency=adjacency,
        weights=weights,
        row_normalized=row_normalized,
        n_products=n_products,
        edge_list=edges,
    )


def _jaccard_weights(
    weights: sparse.csr_matrix,
    item_counts: dict[int, int],
    n_products: int,
) -> sparse.csr_matrix:
    counts = np.zeros(n_products, dtype=np.float32)
    for p, c in item_counts.items():
        if 0 <= p < n_products:
            counts[p] = float(c)
    coo = weights.tocoo()
    jac = np.zeros_like(coo.data, dtype=np.float32)
    for k in range(coo.data.shape[0]):
        i, j, inter = int(coo.row[k]), int(coo.col[k]), float(coo.data[k])
        union = counts[i] + counts[j] - inter
        jac[k] = inter / union if union > 0 else 0.0
    return sparse.csr_matrix((jac, (coo.row, coo.col)), shape=weights.shape)


def _pmi_weights(
    weights: sparse.csr_matrix,
    item_counts: dict[int, int],
    total_baskets: int,
    n_products: int,
) -> sparse.csr_matrix:
    if total_baskets <= 0:
        return weights.copy()
    counts = np.zeros(n_products, dtype=np.float32)
    for p, c in item_counts.items():
        if 0 <= p < n_products:
            counts[p] = float(c)
    coo = weights.tocoo()
    pmi = np.zeros_like(coo.data, dtype=np.float32)
    for k in range(coo.data.shape[0]):
        i, j, inter = int(coo.row[k]), int(coo.col[k]), float(coo.data[k])
        if counts[i] <= 0 or counts[j] <= 0 or inter <= 0:
            continue
        p_ij = inter / total_baskets
        p_i = counts[i] / total_baskets
        p_j = counts[j] / total_baskets
        val = np.log(p_ij / (p_i * p_j))
        pmi[k] = max(0.0, float(val))
    return sparse.csr_matrix((pmi, (coo.row, coo.col)), shape=weights.shape)


def symmetric_normalize(adjacency: sparse.csr_matrix) -> sparse.csr_matrix:
    """Return ``D^{-1/2} (A + I) D^{-1/2}`` for LightGCN-style propagation."""
    n = adjacency.shape[0]
    a_hat = adjacency + sparse.eye(n, dtype=np.float32, format="csr")
    deg = np.asarray(a_hat.sum(axis=1)).ravel()
    with np.errstate(divide="ignore"):
        inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
    d = sparse.diags(inv_sqrt)
    return (d @ a_hat @ d).tocsr()


def sample_neighbors(
    adjacency: sparse.csr_matrix,
    nodes: Iterable[int],
    sample_size: int,
    rng: np.random.Generator,
) -> List[List[int]]:
    """Uniformly sample up to ``sample_size`` neighbors per node.

    Nodes without any neighbors return an empty list. Nodes with fewer
    neighbors than ``sample_size`` are oversampled with replacement so
    the downstream batch tensor has a fixed shape.
    """
    indptr = adjacency.indptr
    indices = adjacency.indices
    out: List[List[int]] = []
    for v in nodes:
        start, end = indptr[v], indptr[v + 1]
        neigh = indices[start:end]
        if neigh.size == 0:
            out.append([])
        elif neigh.size >= sample_size:
            picks = rng.choice(neigh, size=sample_size, replace=False)
            out.append([int(x) for x in picks])
        else:
            picks = rng.choice(neigh, size=sample_size, replace=True)
            out.append([int(x) for x in picks])
    return out
