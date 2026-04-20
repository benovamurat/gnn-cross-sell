"""
gnn_cross_sell
==============

Graph neural networks on a product co-purchase graph, with classical
association-rule and item-item baselines for comparison.

Public surface
--------------
- :func:`generate_baskets`        : synthetic transactions with planted community structure.
- :func:`build_copurchase_graph`  : co-purchase graph (NetworkX + sparse adjacency).
- :class:`AssociationRulesRecommender`, :class:`ItemItemCosineRecommender`: baselines.
- :class:`GraphSAGE`              : from-scratch mini-batch GraphSAGE (optional torch).
- :class:`LightGCN`               : lightweight graph convolution (optional torch).
- :func:`recall_at_k`, :func:`ndcg_at_k`, :func:`mrr`, :func:`evaluate_recommender`: metrics.
"""

from .data import (
    BasketDataset,
    generate_baskets,
    train_test_split_baskets,
    item_co_occurrence,
    filter_transitive_pairs,
)
from .graph import (
    CoPurchaseGraph,
    build_copurchase_graph,
    symmetric_normalize,
    sample_neighbors,
)
from .baselines import (
    AssociationRulesRecommender,
    ItemItemCosineRecommender,
    PopularityRecommender,
)
from .evaluation import (
    recall_at_k,
    ndcg_at_k,
    mrr,
    hit_rate,
    evaluate_recommender,
    EvaluationResult,
)

try:  # pragma: no cover - torch is optional
    from .graphsage import GraphSAGE, SAGETrainingConfig
except Exception:  # noqa: BLE001
    GraphSAGE = None  # type: ignore[assignment]
    SAGETrainingConfig = None  # type: ignore[assignment]

try:  # pragma: no cover - torch is optional
    from .lightgcn import LightGCN, LightGCNConfig
except Exception:  # noqa: BLE001
    LightGCN = None  # type: ignore[assignment]
    LightGCNConfig = None  # type: ignore[assignment]

__all__ = [
    "BasketDataset",
    "generate_baskets",
    "train_test_split_baskets",
    "item_co_occurrence",
    "filter_transitive_pairs",
    "CoPurchaseGraph",
    "build_copurchase_graph",
    "symmetric_normalize",
    "sample_neighbors",
    "AssociationRulesRecommender",
    "ItemItemCosineRecommender",
    "PopularityRecommender",
    "GraphSAGE",
    "SAGETrainingConfig",
    "LightGCN",
    "LightGCNConfig",
    "recall_at_k",
    "ndcg_at_k",
    "mrr",
    "hit_rate",
    "evaluate_recommender",
    "EvaluationResult",
]

__version__ = "0.1.0"
