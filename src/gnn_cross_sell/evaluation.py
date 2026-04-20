"""
Ranking metrics for next-product prediction on held-out baskets.

Every recommender in this package returns an ordered list of product
ids. The evaluation harness holds out one product per basket, passes
the remaining context to the recommender, and then checks whether the
held-out product appears in the top-k ranking. Recall@k and NDCG@k
are averaged across all evaluation baskets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Protocol, Sequence, Tuple

import numpy as np


class _Recommender(Protocol):
    def recommend(
        self,
        context: Sequence[int],
        k: int = 10,
        exclude: Iterable[int] | None = None,
    ) -> List[int]:
        ...


def recall_at_k(predicted: Sequence[int], ground_truth: int, k: int) -> float:
    """Binary recall for a single held-out item: 1 if the item is in the
    top-k of ``predicted``, otherwise 0."""
    if k <= 0:
        return 0.0
    top = list(predicted)[:k]
    return 1.0 if int(ground_truth) in (int(x) for x in top) else 0.0


def ndcg_at_k(predicted: Sequence[int], ground_truth: int, k: int) -> float:
    """NDCG@k for a single relevant item. Since only one item is
    relevant, the numerator simplifies to ``1 / log2(rank + 1)``."""
    if k <= 0:
        return 0.0
    top = list(predicted)[:k]
    gt = int(ground_truth)
    for idx, item in enumerate(top):
        if int(item) == gt:
            return 1.0 / np.log2(idx + 2)
    return 0.0


def mrr(predicted: Sequence[int], ground_truth: int) -> float:
    """Reciprocal rank of the first hit; 0 if not found."""
    for idx, item in enumerate(predicted):
        if int(item) == int(ground_truth):
            return 1.0 / (idx + 1)
    return 0.0


def hit_rate(predicted: Sequence[int], ground_truth: int, k: int) -> float:
    """Alias of :func:`recall_at_k` kept for readability in reports."""
    return recall_at_k(predicted, ground_truth, k)


@dataclass
class EvaluationResult:
    recall: float
    ndcg: float
    mrr: float
    n_samples: int
    k: int

    def as_dict(self) -> Dict[str, float]:
        return {
            f"recall@{self.k}": self.recall,
            f"ndcg@{self.k}": self.ndcg,
            "mrr": self.mrr,
            "n_samples": self.n_samples,
        }


def evaluate_recommender(
    recommender: _Recommender,
    eval_pairs: Sequence[Tuple[Sequence[int], int]],
    k: int = 10,
    exclude_context: bool = True,
) -> EvaluationResult:
    """Score a recommender on a collection of held-out ``(context, target)`` pairs.

    Parameters
    ----------
    recommender:
        Any object exposing ``recommend(context, k, exclude)``.
    eval_pairs:
        Held-out tuples of ``(context_items, target_item)``.
    k:
        Cut-off for recall and NDCG. MRR is computed across the full
        returned ranking.
    exclude_context:
        Whether to forbid the recommender from returning items that
        already appear in ``context``. This is the standard next-item
        recommendation setting; turning it off measures something
        closer to "recall the full basket".
    """
    if k <= 0:
        raise ValueError("k must be positive")
    recalls: List[float] = []
    ndcgs: List[float] = []
    rrs: List[float] = []
    # Ask for 2k items so that MRR has enough runway past the k cut-off.
    for context, target in eval_pairs:
        excl = context if exclude_context else []
        predicted = recommender.recommend(list(context), k=max(2 * k, k), exclude=excl)
        recalls.append(recall_at_k(predicted, target, k))
        ndcgs.append(ndcg_at_k(predicted, target, k))
        rrs.append(mrr(predicted, target))
    n = len(eval_pairs)
    if n == 0:
        return EvaluationResult(0.0, 0.0, 0.0, 0, k)
    return EvaluationResult(
        recall=float(np.mean(recalls)),
        ndcg=float(np.mean(ndcgs)),
        mrr=float(np.mean(rrs)),
        n_samples=int(n),
        k=k,
    )
