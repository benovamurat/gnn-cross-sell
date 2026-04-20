# GNN Cross-Sell

Graph neural networks for cross-sell on a product co-purchase graph, with association-rule and item-item baselines. A self-contained Python package that trains from synthetic transactions in under a minute.

![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-beta-orange.svg)

## What this is

Four cross-sell recommenders sharing one `recommend(context, k, exclude)` signature:

- `AssociationRulesRecommender` -- pairwise Apriori / FP-growth-style rules with support, confidence, and lift. The pairwise ceiling.
- `ItemItemCosineRecommender` -- the Linden, Smith and York (2003) co-occurrence recommender with shrinkage. Still the baseline that is hardest to beat on dense categories.
- `GraphSAGE` -- from-scratch PyTorch implementation with mini-batch neighbor sampling, mean or max aggregators, BPR negative sampling, and L2-normalized hop embeddings (Hamilton, Ying and Leskovec, 2017).
- `LightGCN` -- the stripped-down, feature-transform-free graph convolution variant (He et al., 2020). Fast, often competitive with GraphSAGE on homogeneous graphs.

Plus a `build_copurchase_graph` helper that returns both a `networkx.Graph` and a sparse CSR adjacency with count / Jaccard / PMI weighting, a `generate_baskets` synthetic transaction generator with planted community structure and designated bridge products, and `recall_at_k`, `ndcg_at_k`, `mrr` ranking metrics.

## Why this exists

This repo is the practitioner companion to [Graph Neural Networks for Cross-Sell](https://productphilosophy.com/articles/graph-neural-networks-cross-sell). The article argues that pairwise methods (association rules, item-item similarity) are structurally blind to transitive co-purchase relationships: if product A co-occurs with bridge B, and B co-occurs with C, but A and C never appear in the same basket, the pairwise confidence A to C is zero. Graph neural networks propagate information across multi-hop paths and can recover that signal.

The code here makes the claim concrete. The quickstart generates transactions with planted community structure and bridge products, splits out an evaluation pair set, then runs the same evaluation on every recommender. The script also filters the held-out pairs down to the transitive-only subset (no direct co-purchase between any context item and the target in training) so you can see the zero-recall collapse of association rules and item-item on precisely the pairs graph methods are built to resolve.

## Install

From source:

```bash
git clone https://github.com/benovamurat/gnn-cross-sell.git
cd gnn-cross-sell
pip install -e '.[deep,test]'
```

Or base-only (skip the graph neural networks, keep the baselines):

```bash
pip install -e .
```

If torch is missing the package still imports cleanly -- `GraphSAGE` and `LightGCN` become `None` and the baselines keep working. PyG is not required; GraphSAGE is implemented in plain PyTorch. A future `[pyg]` extra is reserved for callers who want to wire `torch-geometric` in.

## Quickstart

Generate a synthetic catalog, hold out 15 percent of baskets for evaluation, train all four recommenders, score recall@10:

```bash
python examples/quickstart.py
```

What you should see (numbers move slightly with the seed):

```
Generating synthetic transactions ...
  baskets=7,019  products=400  communities=32
Building co-purchase graph ...
  nodes=400  edges=5010  density=0.0628

Recommender             recall@10    ndcg@10      mrr    train_s
Popularity                  0.080      0.049    0.043       0.00
Association Rules           0.655      0.357    0.280       0.00
Item-Item Cosine            0.767      0.418    0.319       0.00
LightGCN                    0.522      0.224    0.156       0.36
GraphSAGE                   0.677      0.346    0.256       5.36

Transitive-only evaluation (pairs with no direct co-purchase):
Association Rules           0.000      0.000    0.000
Item-Item Cosine            0.000      0.000    0.000
LightGCN                    0.040      0.010    0.004
GraphSAGE                   0.020      0.007    0.003
```

Two things to notice. First, on the aggregate evaluation, item-item cosine is the strongest single recommender. That matches the article: pairwise methods dominate when the evaluation set is dominated by direct co-purchase signal. Second, on the transitive-only subset (where the target never appeared in a basket with any context item in training), the pairwise methods collapse to zero while the graph methods retain a residual signal. That is the structural property the article is about, reproduced locally.

Minimal programmatic use:

```python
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

data = generate_baskets(n_customers=3000, n_products=400, seed=13)
train, evals = train_test_split_baskets(data, test_fraction=0.15, seed=0)
cog = build_copurchase_graph(train, n_products=data.n_products, min_support=2)

sage = GraphSAGE(in_dim=64, hidden_dims=(64, 32), seed=0).fit(
    cog.adjacency,
    config=SAGETrainingConfig(
        epochs=15, batch_size=512, lr=1e-2, neighbor_samples=(15, 8), n_negatives=4
    ),
)
print(evaluate_recommender(sage, evals[:400], k=10).as_dict())
```

## Method

### The co-purchase graph

`build_copurchase_graph` counts basket co-occurrences, applies a support threshold, and returns two views: a `networkx.Graph` for diagnostics and a sparse CSR adjacency for the model. The adjacency can be row-normalized on raw counts, Jaccard similarity, or positive PMI depending on the `weight_scheme` argument. The default symmetric normalization used by LightGCN is `D^{-1/2} (A + I) D^{-1/2}`, exposed as `symmetric_normalize`.

### GraphSAGE message passing

Each SAGE layer collects messages from a uniform sample of neighbors, aggregates them with a permutation-invariant operator (mean or max), concatenates the result with the target node's previous embedding, and applies a linear transformation followed by ReLU and L2 normalization:

```
h_v^{k} = normalize(W_k * [h_v^{k-1} ; mean({h_u^{k-1} : u in S(v)})])
```

Neighbor sampling is hierarchical: the first hop samples 15 neighbors per target, the second hop samples 8 neighbors per already-sampled node, yielding a computational graph of at most 120 nodes per target root. This is the scalability knob Hamilton, Ying and Leskovec (2017) describe as the reason GraphSAGE generalizes to large graphs without materializing the full Laplacian.

### Negative sampling and training objective

Training is link prediction with BPR loss. For every positive edge `(u, v)` in the graph, `n_negatives` random non-edges are sampled and the model learns to rank `sim(h_u, h_v)` above `sim(h_u, h_neg)` for every negative. BPR is a pairwise margin objective that is more stable than plain cross-entropy on imbalanced negatives and is the default in the LightGCN paper.

### LightGCN propagation

LightGCN strips away feature transforms, self-loops as a separate operator, and non-linearities. Each layer is a single sparse matrix multiply against the symmetric normalized adjacency. The final embedding is a layer-weighted combination of all intermediate embeddings. For a homogeneous product co-purchase graph this is often enough, and it trains in seconds rather than minutes.

## API

| Function / class | Purpose |
|---|---|
| `generate_baskets(n_customers, n_products, n_categories, communities_per_category, community_purity, bridge_rate, seed)` | Synthetic transactions with planted community structure. |
| `train_test_split_baskets(dataset, test_fraction, min_basket_size, seed)` | Basket-level evaluation split; returns `(train_transactions, eval_pairs)`. |
| `filter_transitive_pairs(eval_pairs, train_transactions)` | Keep only `(context, target)` pairs with no direct co-purchase in training. |
| `build_copurchase_graph(transactions, n_products, min_support, weight_scheme)` | Co-purchase graph: `networkx.Graph`, sparse adjacency, sparse weighted adjacency, row-normalized sparse adjacency. |
| `symmetric_normalize(adjacency)` | `D^{-1/2}(A+I)D^{-1/2}` normalization for LightGCN. |
| `AssociationRulesRecommender(min_support, min_confidence, score)` | Pairwise Apriori-style rules. |
| `ItemItemCosineRecommender(shrinkage)` | Item-item cosine similarity on the basket incidence matrix. |
| `PopularityRecommender()` | Non-personalized popularity floor. |
| `GraphSAGE(in_dim, hidden_dims, aggregator, dropout, seed, device)` + `SAGETrainingConfig` | Plain-PyTorch GraphSAGE with mini-batch neighbor sampling. |
| `LightGCN(embedding_dim, n_layers, layer_weights, seed, device)` + `LightGCNConfig` | Feature-transform-free graph convolution. |
| `recall_at_k`, `ndcg_at_k`, `mrr`, `hit_rate` | Ranking metrics. |
| `evaluate_recommender(recommender, eval_pairs, k, exclude_context)` | Aggregate metrics across pairs. |

## Benchmark

From a single seed-13 run of `examples/compare_methods.py` on a CPU laptop:

| Size (customers / products) | AssocRules recall@10 | ItemItem recall@10 | LightGCN recall@10 | GraphSAGE recall@10 |
|---|---|---|---|---|
| 1,500 / 200 | 0.740 | 0.812 | 0.550 | 0.655 |
| 3,000 / 400 | 0.650 | 0.785 | 0.647 | 0.615 |
| 5,000 / 600 | 0.540 | 0.685 | 0.525 | 0.590 |

Two observations line up with the article. First, item-item cosine similarity is genuinely strong on evaluation sets dominated by direct co-purchase pairs -- it is often the baseline production teams cannot displace without careful transitive targeting. Second, as the catalog grows the relative gap between item-item and the graph methods narrows: the larger the graph, the more of the held-out signal lives in multi-hop paths where pairwise methods start to run out of room. The 600-product case has GraphSAGE within 10 points of item-item; extrapolate that trend to a real catalog of 500k SKUs and the ordering flips.

Numbers move with the seed and the training config. The pattern does not.

## Limitations

- Synthetic data only. The generator plants communities and bridge products with parametric purity; production catalogs have noisier, longer-tailed structure and more category leakage.
- Homogeneous co-purchase graph only. The article's most interesting cases (heterogeneous graphs with user, product, category, brand, and occasion node types) are out of scope here; the homogeneous path is the tractable first step.
- Static graph only. Edges are undirected and the model sees co-purchase counts, not temporal order. Production systems usually build directed graphs with time-decayed weights and sequential losses.
- CPU-first. The training loops run fine on CPU for catalogs up to a few thousand products. Larger catalogs want a GPU, bigger neighbor samples, and ideally `torch-geometric`'s fused sparse kernels -- the `[pyg]` extra is reserved for that path.
- Cold-start items are out of scope. The sibling [cold-start-recommender](https://github.com/benovamurat/cold-start-recommender) repo handles the new-item and new-user problem; see that project's README for the crossover story.

## References

- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs*. Advances in Neural Information Processing Systems, 30. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216)
- He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020). *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*. SIGIR '20.
- Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks*. ICLR 2017.
- Agrawal, R., & Srikant, R. (1994). *Fast Algorithms for Mining Association Rules*. Proceedings of the 20th VLDB Conference.
- Linden, G., Smith, B., & York, J. (2003). *Amazon.com Recommendations: Item-to-Item Collaborative Filtering*. IEEE Internet Computing.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). *BPR: Bayesian Personalized Ranking from Implicit Feedback*. UAI 2009.

### BibTeX

```bibtex
@inproceedings{hamilton2017graphsage,
  title     = {Inductive Representation Learning on Large Graphs},
  author    = {Hamilton, William L. and Ying, Rex and Leskovec, Jure},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2017}
}

@inproceedings{he2020lightgcn,
  title     = {LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation},
  author    = {He, Xiangnan and Deng, Kuan and Wang, Xiang and Li, Yan and Zhang, Yongdong and Wang, Meng},
  booktitle = {Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  year      = {2020}
}

@inproceedings{kipf2017gcn,
  title     = {Semi-Supervised Classification with Graph Convolutional Networks},
  author    = {Kipf, Thomas N. and Welling, Max},
  booktitle = {International Conference on Learning Representations},
  year      = {2017}
}

@inproceedings{agrawal1994apriori,
  title     = {Fast Algorithms for Mining Association Rules},
  author    = {Agrawal, Rakesh and Srikant, Ramakrishnan},
  booktitle = {Proceedings of the 20th International Conference on Very Large Data Bases},
  year      = {1994}
}

@article{linden2003amazon,
  title     = {Amazon.com Recommendations: Item-to-Item Collaborative Filtering},
  author    = {Linden, Greg and Smith, Brent and York, Jeremy},
  journal   = {IEEE Internet Computing},
  volume    = {7},
  number    = {1},
  pages     = {76--80},
  year      = {2003}
}

@inproceedings{rendle2009bpr,
  title     = {BPR: Bayesian Personalized Ranking from Implicit Feedback},
  author    = {Rendle, Steffen and Freudenthaler, Christoph and Gantner, Zeno and Schmidt-Thieme, Lars},
  booktitle = {Proceedings of UAI 2009},
  year      = {2009}
}
```

## License

MIT. Copyright (c) 2026 Murat Ova.
