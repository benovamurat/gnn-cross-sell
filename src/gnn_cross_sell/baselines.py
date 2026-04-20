"""
Classical cross-sell baselines the GNN is measured against.

Two methods are implemented here:

- :class:`AssociationRulesRecommender` is a compact Apriori / FP-growth
  hybrid that scores candidate items by ``confidence`` from every item
  in the query context. It is intentionally written to be legible
  rather than maximally fast; for realistic catalogs this is a good
  baseline and scales to hundreds of thousands of products with
  reasonable support/confidence thresholds.
- :class:`ItemItemCosineRecommender` builds item-item similarities from
  a sparse user-item matrix (or, as used here, the basket incidence
  matrix), normalizes by row norm, and returns the top candidates by
  cosine similarity.

Both share the :meth:`recommend` signature used by the GNNs so that
they drop into the same evaluation harness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import sparse


@dataclass
class _Rule:
    antecedent: int
    consequent: int
    support: float
    confidence: float
    lift: float


class AssociationRulesRecommender:
    """Pairwise association rules over 1-to-1 antecedents.

    Limiting antecedents to single items is the simplification that
    separates this from a full multi-item Apriori. In practice this is
    where the majority of cross-sell surfaces in production live, and
    it keeps the training cost tractable. The pairwise nature of this
    baseline is also the structural weakness the blog post describes:
    transitive A-B-C cross-sell is invisible here.
    """

    def __init__(
        self,
        min_support: float = 0.001,
        min_confidence: float = 0.05,
        score: str = "confidence",
    ) -> None:
        if score not in {"confidence", "lift"}:
            raise ValueError(f"unknown score: {score}")
        self.min_support = float(min_support)
        self.min_confidence = float(min_confidence)
        self.score = score
        self._rules: Dict[int, List[_Rule]] = {}
        self._item_support: Dict[int, float] = {}
        self.n_products: int = 0
        self.n_baskets: int = 0

    def fit(self, transactions: Sequence[Sequence[int]], n_products: int | None = None):
        if n_products is None:
            n_products = 0
            for basket in transactions:
                for p in basket:
                    if int(p) + 1 > n_products:
                        n_products = int(p) + 1
        self.n_products = int(n_products)

        item_count: Dict[int, int] = {}
        pair_count: Dict[Tuple[int, int], int] = {}
        n_baskets = 0
        for basket in transactions:
            unique = list(dict.fromkeys(int(p) for p in basket))
            if len(unique) < 2:
                continue
            n_baskets += 1
            for p in unique:
                item_count[p] = item_count.get(p, 0) + 1
            unique.sort()
            for i in range(len(unique)):
                for j in range(i + 1, len(unique)):
                    a, b = unique[i], unique[j]
                    key = (a, b)
                    pair_count[key] = pair_count.get(key, 0) + 1

        self.n_baskets = max(1, n_baskets)
        self._item_support = {p: c / self.n_baskets for p, c in item_count.items()}

        rules: Dict[int, List[_Rule]] = {}
        for (a, b), c in pair_count.items():
            support = c / self.n_baskets
            if support < self.min_support:
                continue
            sup_a = self._item_support.get(a, 0.0)
            sup_b = self._item_support.get(b, 0.0)
            if sup_a <= 0 or sup_b <= 0:
                continue
            conf_ab = support / sup_a
            conf_ba = support / sup_b
            lift = support / (sup_a * sup_b) if sup_a * sup_b > 0 else 0.0
            if conf_ab >= self.min_confidence:
                rules.setdefault(a, []).append(
                    _Rule(a, b, support, conf_ab, lift)
                )
            if conf_ba >= self.min_confidence:
                rules.setdefault(b, []).append(
                    _Rule(b, a, support, conf_ba, lift)
                )
        # Sort each antecedent's consequents by the active score for
        # fast top-k scans at inference.
        score_key = (lambda r: r.confidence) if self.score == "confidence" else (lambda r: r.lift)
        for ant, rule_list in rules.items():
            rule_list.sort(key=score_key, reverse=True)
        self._rules = rules
        return self

    def recommend(
        self,
        context: Sequence[int],
        k: int = 10,
        exclude: Iterable[int] | None = None,
    ) -> List[int]:
        if self.n_products == 0:
            return []
        excl: set[int] = set(int(x) for x in context)
        if exclude is not None:
            excl.update(int(x) for x in exclude)

        scores: Dict[int, float] = {}
        for a in context:
            a = int(a)
            rules = self._rules.get(a)
            if not rules:
                continue
            for r in rules:
                if r.consequent in excl:
                    continue
                val = r.confidence if self.score == "confidence" else r.lift
                prior = scores.get(r.consequent, 0.0)
                # Aggregate by max across antecedents -- summation
                # would favour items co-occurring with many context
                # members regardless of individual rule strength.
                if val > prior:
                    scores[r.consequent] = val
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [int(item) for item, _ in ranked[:k]]


class ItemItemCosineRecommender:
    """Item-item cosine similarity on the basket incidence matrix.

    The incidence matrix ``M`` is ``n_baskets x n_products`` with 1 in
    cell ``(b, p)`` whenever product ``p`` appears in basket ``b``.
    Item similarity is ``cos(M[:, i], M[:, j])`` computed from
    ``M.T @ M`` normalized by the L2 norm of each column. This is the
    standard Linden/Smith/York recipe and, empirically, the hardest
    baseline to beat on dense categories.
    """

    def __init__(self, shrinkage: float = 1.0) -> None:
        self.shrinkage = float(shrinkage)
        self._similarity: sparse.csr_matrix | None = None
        self.n_products: int = 0

    def fit(self, transactions: Sequence[Sequence[int]], n_products: int | None = None):
        if n_products is None:
            n_products = 0
            for basket in transactions:
                for p in basket:
                    if int(p) + 1 > n_products:
                        n_products = int(p) + 1
        self.n_products = int(n_products)

        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []
        for b_idx, basket in enumerate(transactions):
            for p in set(int(x) for x in basket):
                if 0 <= p < self.n_products:
                    rows.append(b_idx)
                    cols.append(p)
                    vals.append(1.0)
        if not rows:
            self._similarity = sparse.csr_matrix((self.n_products, self.n_products), dtype=np.float32)
            return self

        n_baskets = max(rows) + 1 if rows else 0
        m = sparse.csr_matrix(
            (vals, (rows, cols)),
            shape=(n_baskets, self.n_products),
            dtype=np.float32,
        )

        co = (m.T @ m).tocsr()  # n_products x n_products, counts
        # Diagonal holds item frequency. Zero it out so items do not
        # recommend themselves.
        diag = np.asarray(co.diagonal()).ravel().astype(np.float32)
        co.setdiag(0)
        co.eliminate_zeros()

        # Normalize by sqrt(n_i * n_j) with optional shrinkage to
        # penalize pairs that share few baskets.
        coo = co.tocoo()
        denom = np.sqrt(np.maximum(diag[coo.row], 1e-8) * np.maximum(diag[coo.col], 1e-8))
        shrink = coo.data / (coo.data + self.shrinkage)
        sim = (coo.data / denom) * shrink
        self._similarity = sparse.csr_matrix(
            (sim.astype(np.float32), (coo.row, coo.col)),
            shape=co.shape,
        )
        return self

    def recommend(
        self,
        context: Sequence[int],
        k: int = 10,
        exclude: Iterable[int] | None = None,
    ) -> List[int]:
        if self._similarity is None or self.n_products == 0:
            return []
        excl: set[int] = set(int(x) for x in context)
        if exclude is not None:
            excl.update(int(x) for x in exclude)

        ctx = np.array([int(p) for p in context if 0 <= int(p) < self.n_products], dtype=np.int64)
        if ctx.size == 0:
            return []
        # Sum similarity rows from the context items; max-pool by row
        # would collapse signal from multiple weakly-related context
        # members.
        scores = np.asarray(self._similarity[ctx].sum(axis=0)).ravel()
        for p in excl:
            if 0 <= int(p) < scores.size:
                scores[int(p)] = -np.inf
        if not np.isfinite(scores).any():
            return []
        # argpartition for speed on large catalogs; then sort the slice.
        top = np.argpartition(-scores, min(k, scores.size - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [int(x) for x in top if np.isfinite(scores[int(x)])]


class PopularityRecommender:
    """Trivial frequency baseline used as a sanity floor."""

    def __init__(self) -> None:
        self._order: np.ndarray | None = None
        self.n_products: int = 0

    def fit(self, transactions: Sequence[Sequence[int]], n_products: int | None = None):
        counts: Dict[int, int] = {}
        if n_products is None:
            n_products = 0
        for basket in transactions:
            for p in basket:
                p = int(p)
                if p + 1 > n_products:
                    n_products = p + 1
                counts[p] = counts.get(p, 0) + 1
        self.n_products = int(n_products)
        if self.n_products == 0:
            self._order = np.zeros(0, dtype=np.int64)
            return self
        popularity = np.zeros(self.n_products, dtype=np.int64)
        for p, c in counts.items():
            if 0 <= p < self.n_products:
                popularity[p] = c
        self._order = np.argsort(-popularity)
        return self

    def recommend(
        self,
        context: Sequence[int],
        k: int = 10,
        exclude: Iterable[int] | None = None,
    ) -> List[int]:
        if self._order is None:
            return []
        excl: set[int] = set(int(x) for x in context)
        if exclude is not None:
            excl.update(int(x) for x in exclude)
        out: List[int] = []
        for p in self._order:
            p = int(p)
            if p in excl:
                continue
            out.append(p)
            if len(out) >= k:
                break
        return out
