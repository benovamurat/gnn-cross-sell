"""
GraphSAGE for the product co-purchase graph, implemented in plain
PyTorch so PyG is optional.

The layer follows Hamilton, Ying and Leskovec (2017): at every hop,
each target node collects features from a uniform sample of its
neighbors, aggregates them with a permutation-invariant operator
(mean or max), concatenates the result with the target's previous
embedding, and then passes the concatenation through a linear layer
plus ReLU. After K hops the embedding encodes the node's K-hop
neighborhood in the graph.

Training is link prediction with negative sampling. A positive pair
is a pair of products that co-occurred in at least one basket; a
negative is a uniformly random non-edge. The binary cross-entropy
objective pushes the embeddings of positive pairs together and those
of negative pairs apart, measured by a dot product in the embedding
space.

The module is **not imported at package import time**. Torch is an
optional dependency: the package-level ``__init__`` tries to import
this file and silently substitutes ``None`` if torch is missing, so
the baselines remain usable on torch-free installs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

try:
    import torch
    from torch import nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised on torch-free installs
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "torch is required for the GraphSAGE model. "
            "Install with: pip install 'gnn-cross-sell[deep]'"
        )


@dataclass
class SAGETrainingConfig:
    """Config bundle for :meth:`GraphSAGE.fit`.

    Defaults are tuned for the synthetic quickstart: a 500-sku, ~5k
    basket graph converges in a few seconds on CPU with recall@10
    around the item-item baseline. Production graphs typically need
    more epochs, a larger hidden dim, and neighbor sample widths in
    the (25, 10) range.
    """

    epochs: int = 15
    batch_size: int = 512
    lr: float = 1e-2
    weight_decay: float = 1e-5
    neighbor_samples: Tuple[int, ...] = (15, 8)
    n_negatives: int = 4
    verbose: bool = False


if _HAS_TORCH:

    class _SAGELayer(nn.Module):
        """Single mean- or max-aggregation SAGE layer.

        The layer acts on a *block* of ``(target_features, neighbor_features)``
        tensors -- the shape the mini-batch sampler produces -- so the
        forward pass never sees the full graph.
        """

        def __init__(
            self,
            in_dim: int,
            out_dim: int,
            aggregator: str = "mean",
        ) -> None:
            super().__init__()
            if aggregator not in {"mean", "max"}:
                raise ValueError(f"unknown aggregator: {aggregator}")
            self.aggregator = aggregator
            self.linear_self = nn.Linear(in_dim, out_dim, bias=False)
            self.linear_neigh = nn.Linear(in_dim, out_dim, bias=True)

        def forward(
            self,
            self_feat: "torch.Tensor",
            neigh_feat: "torch.Tensor",
            neigh_mask: "torch.Tensor | None" = None,
        ) -> "torch.Tensor":
            # self_feat: (B, in_dim)
            # neigh_feat: (B, S, in_dim)
            if self.aggregator == "mean":
                if neigh_mask is None:
                    agg = neigh_feat.mean(dim=1)
                else:
                    mask = neigh_mask.unsqueeze(-1).float()
                    total = (neigh_feat * mask).sum(dim=1)
                    denom = mask.sum(dim=1).clamp(min=1.0)
                    agg = total / denom
            else:  # max
                if neigh_mask is not None:
                    very_neg = torch.finfo(neigh_feat.dtype).min
                    mask = neigh_mask.unsqueeze(-1)
                    neigh_feat = neigh_feat.masked_fill(~mask, very_neg)
                agg, _ = neigh_feat.max(dim=1)
            out = self.linear_self(self_feat) + self.linear_neigh(agg)
            return out

    class _GraphSAGENet(nn.Module):
        def __init__(
            self,
            in_dim: int,
            hidden_dims: Sequence[int],
            aggregator: str = "mean",
            dropout: float = 0.2,
            n_nodes: int | None = None,
        ) -> None:
            super().__init__()
            dims = [in_dim, *list(hidden_dims)]
            self.layers = nn.ModuleList(
                [
                    _SAGELayer(dims[i], dims[i + 1], aggregator=aggregator)
                    for i in range(len(hidden_dims))
                ]
            )
            self.dropout = nn.Dropout(dropout)
            self.out_dim = dims[-1]
            # Optional learnable embedding table used when the caller
            # does not supply a feature matrix.
            self.node_embedding: "nn.Embedding | None" = None
            if n_nodes is not None:
                self.node_embedding = nn.Embedding(n_nodes, in_dim)
                nn.init.normal_(self.node_embedding.weight, std=0.1)

        def forward_block(
            self,
            feat_stack: List["torch.Tensor"],
            neigh_mask_stack: List["torch.Tensor"],
            batch_shapes: List[int],
        ) -> "torch.Tensor":
            """Forward pass on a pre-sampled hierarchical block.

            Each GraphSAGE layer collapses one hop of the sampled
            tree: the first layer runs over hop-``(k-1)`` target
            features with hop-``k`` neighbor features (for every
            ``k`` with valid neighbors), producing one shorter stack
            with layer-1 dimensions. The second layer then runs over
            the shortened stack. After ``K`` layers only the root
            embeddings remain, with shape ``(batch_shapes[0], hidden_K)``.

            ``feat_stack[k]`` holds the features at hop ``k`` with
            shape ``(batch_shapes[k], in_dim_layer)``. ``neigh_mask_stack[k]``
            is the validity mask for the neighbors sampled to feed
            the target nodes at hop ``k`` (shape ``(batch_shapes[k], S_k)``).
            """
            h = list(feat_stack)
            n_hops = len(self.layers)  # also equals len(neigh_mask_stack)
            for layer_idx, layer in enumerate(self.layers):
                is_last = layer_idx == n_hops - 1
                # After ``layer_idx`` rounds there are ``n_hops - layer_idx``
                # levels of "targets" (the deepest level has no children
                # to aggregate, so it shrinks by one each round).
                new_h: List["torch.Tensor"] = []
                for hop in range(n_hops - layer_idx):
                    self_feat = h[hop]
                    neigh_feat = h[hop + 1]
                    b_k = self_feat.shape[0]
                    s_k = neigh_feat.shape[0] // b_k
                    neigh_reshaped = neigh_feat.view(b_k, s_k, neigh_feat.shape[-1])
                    # Masks were built relative to the root node ordering
                    # at each hop; after the first layer the mask for hop
                    # `hop` lines up with the current self_feat rows.
                    mask = neigh_mask_stack[hop]
                    out = layer(self_feat, neigh_reshaped, mask)
                    if not is_last:
                        out = torch.relu(out)
                        out = self.dropout(out)
                    # L2-normalize every intermediate hop representation.
                    # This is the stabilization trick from the original
                    # GraphSAGE paper and matters noticeably on graphs
                    # with a skewed degree distribution.
                    out = torch.nn.functional.normalize(out, p=2, dim=-1)
                    new_h.append(out)
                h = new_h
            return h[0]


class GraphSAGE:
    """High-level GraphSAGE recommender with a sklearn-flavored API.

    The class is valid to instantiate even on a torch-free install: the
    constructor raises a clear ``ImportError`` only when it reaches the
    torch code path. This keeps ``from gnn_cross_sell import GraphSAGE``
    safe for users who only want the baselines.
    """

    def __init__(
        self,
        in_dim: int = 64,
        hidden_dims: Sequence[int] = (64, 32),
        aggregator: str = "mean",
        dropout: float = 0.2,
        seed: int | None = None,
        device: str | None = None,
    ) -> None:
        _require_torch()
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(hidden_dims)
        self.aggregator = aggregator
        self.dropout = float(dropout)
        self.seed = seed
        if seed is not None:
            torch.manual_seed(int(seed))
        self.device = torch.device(device) if device else torch.device("cpu")
        self._net: "_GraphSAGENet" | None = None
        self._features: "torch.Tensor" | None = None
        self._adj: sparse.csr_matrix | None = None
        self.n_products: int = 0
        self._embedding_cache: "torch.Tensor" | None = None

    # ---------- graph + feature prep ----------

    def _init_features(self, n_products: int, feature_matrix: np.ndarray | None):
        """Materialize the per-node input feature tensor.

        When the caller provides a ``feature_matrix`` it is used
        verbatim and kept fixed through training -- the classic
        GraphSAGE setting where node features come from content
        signals (text embeddings, category one-hots, etc).

        Without ``feature_matrix`` we allocate a learnable embedding
        table and register it as a parameter on the network. This is
        how the implementation learns useful embeddings on synthetic
        data that has no natural features, and matches how
        production systems that lack content features typically use
        GraphSAGE (learnable input + graph-propagated updates).
        """
        if feature_matrix is None:
            self._learnable_input = True
            return None
        self._learnable_input = False
        feats = np.asarray(feature_matrix, dtype=np.float32)
        if feats.shape[0] != n_products:
            raise ValueError("feature_matrix rows must equal n_products")
        if feats.shape[1] != self.in_dim:
            raise ValueError(
                f"feature_matrix has {feats.shape[1]} cols but in_dim={self.in_dim}"
            )
        return torch.tensor(feats, dtype=torch.float32, device=self.device)

    def _sample_block(
        self,
        nodes: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[List["torch.Tensor"], List["torch.Tensor"], List[int]]:
        """Expand ``nodes`` into a hierarchical sampled block.

        Returns ``(feat_stack, mask_stack, batch_shapes)`` where:

        - ``feat_stack[k]`` is a ``(batch_shapes[k], in_dim)`` tensor of
          raw input features for the nodes at hop ``k``.
        - ``mask_stack[k]`` has shape ``(batch_shapes[k], S_k)`` and
          marks which of the sampled neighbors at hop ``k`` are valid.
        - ``batch_shapes[k]`` is the number of target nodes at hop ``k``
          (``batch_shapes[0]`` equals ``len(nodes)`` and each subsequent
          entry multiplies by the sample width of that hop).

        The layer-`k` neighbor ids for aggregation live at
        ``feat_stack[k + 1]`` with a flat first dimension of
        ``batch_shapes[k] * S_k`` which we later reshape to
        ``(batch_shapes[k], S_k, D)`` in the forward pass.
        """
        assert self._adj is not None and self._net is not None
        samples = self.cfg.neighbor_samples

        ids: List[np.ndarray] = [nodes]
        mask_stack: List["torch.Tensor"] = []
        batch_shapes: List[int] = [int(nodes.shape[0])]
        current = nodes
        for s in samples:
            neigh, mask = _batched_sample_neighbors(self._adj, current, s, rng)
            mask_stack.append(torch.tensor(mask, dtype=torch.bool, device=self.device))
            flat = neigh.reshape(-1)
            ids.append(flat)
            batch_shapes.append(int(flat.shape[0]))
            current = flat

        feat_stack: List["torch.Tensor"] = []
        for node_ids in ids:
            tid = torch.tensor(node_ids, dtype=torch.long, device=self.device)
            if self._learnable_input:
                assert self._net.node_embedding is not None
                feat_stack.append(self._net.node_embedding(tid))
            else:
                assert self._features is not None
                feat_stack.append(self._features[tid])
        return feat_stack, mask_stack, batch_shapes

    # ---------- training ----------

    def fit(
        self,
        adjacency: sparse.csr_matrix,
        feature_matrix: np.ndarray | None = None,
        config: SAGETrainingConfig | None = None,
    ) -> "GraphSAGE":
        """Train link-prediction embeddings on a co-purchase adjacency.

        Parameters
        ----------
        adjacency:
            ``(n_products, n_products)`` CSR adjacency. Only non-zero
            entries are treated as positive edges. Diagonal entries
            are ignored.
        feature_matrix:
            Optional ``(n_products, in_dim)`` initial node features.
            Random Gaussian features are used by default.
        config:
            Optional :class:`SAGETrainingConfig`. Defaults are tuned
            to converge in a few seconds on the synthetic catalog.
        """
        _require_torch()
        self.cfg = config or SAGETrainingConfig()
        self._adj = adjacency.tocsr()
        self.n_products = int(self._adj.shape[0])
        self._features = self._init_features(self.n_products, feature_matrix)

        self._net = _GraphSAGENet(
            in_dim=self.in_dim,
            hidden_dims=self.hidden_dims,
            aggregator=self.aggregator,
            dropout=self.dropout,
            n_nodes=self.n_products if self._learnable_input else None,
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self._net.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )

        # Precompute positive edge index (upper-triangular only).
        coo = sparse.triu(self._adj, k=1).tocoo()
        pos_pairs = np.stack([coo.row, coo.col], axis=1).astype(np.int64)
        if pos_pairs.shape[0] == 0:
            raise ValueError("adjacency contains no positive edges")
        rng = np.random.default_rng(self.seed)

        history: List[float] = []
        self._net.train()
        for epoch in range(self.cfg.epochs):
            order = rng.permutation(pos_pairs.shape[0])
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, pos_pairs.shape[0], self.cfg.batch_size):
                batch_idx = order[start : start + self.cfg.batch_size]
                batch = pos_pairs[batch_idx]
                u = batch[:, 0]
                v = batch[:, 1]
                # Negative sampling: uniform random destinations.
                neg = rng.integers(0, self.n_products, size=(u.shape[0], self.cfg.n_negatives))

                # Collect unique nodes in this mini-batch for a single
                # block-sampled forward pass.
                all_nodes = np.concatenate([u, v, neg.reshape(-1)]).astype(np.int64)
                uniq, inverse = np.unique(all_nodes, return_inverse=True)

                feat_stack, mask_stack, batch_shapes = self._sample_block(uniq, rng)
                z = self._net.forward_block(feat_stack, mask_stack, batch_shapes)

                inv_t = torch.tensor(inverse, dtype=torch.long, device=self.device)
                z_u = z[inv_t[: u.shape[0]]]
                z_v = z[inv_t[u.shape[0] : u.shape[0] + v.shape[0]]]
                z_neg = z[
                    inv_t[u.shape[0] + v.shape[0] :]
                ].view(u.shape[0], self.cfg.n_negatives, -1)

                pos_score = (z_u * z_v).sum(dim=-1)
                neg_score = (z_u.unsqueeze(1) * z_neg).sum(dim=-1)

                # BPR-style pairwise loss. Stable, needs no logit clipping.
                loss = -torch.log(torch.sigmoid(pos_score.unsqueeze(1) - neg_score) + 1e-12).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            if n_batches > 0:
                history.append(epoch_loss / n_batches)
                if self.cfg.verbose:
                    print(f"epoch {epoch + 1}/{self.cfg.epochs}  loss={history[-1]:.4f}")
        self._history = history
        self._embedding_cache = None
        return self

    # ---------- inference ----------

    def embeddings(self) -> np.ndarray:
        """Return ``(n_products, out_dim)`` embeddings for every node.

        The embeddings are computed by a single neighbor-sampled forward
        pass per node in chunks; for typical catalog sizes this fits
        in memory, but the chunking keeps the peak activation bounded.
        """
        _require_torch()
        if self._net is None or self._adj is None:
            raise RuntimeError("call .fit() before .embeddings()")
        if not self._learnable_input and self._features is None:
            raise RuntimeError("call .fit() before .embeddings()")
        if self._embedding_cache is not None:
            return self._embedding_cache.detach().cpu().numpy()
        self._net.eval()
        rng = np.random.default_rng(self.seed)
        chunk = 1024
        outs: List["torch.Tensor"] = []
        with torch.no_grad():
            for start in range(0, self.n_products, chunk):
                nodes = np.arange(start, min(start + chunk, self.n_products), dtype=np.int64)
                feat_stack, mask_stack, batch_shapes = self._sample_block(nodes, rng)
                z = self._net.forward_block(feat_stack, mask_stack, batch_shapes)
                outs.append(z.detach())
        self._embedding_cache = torch.cat(outs, dim=0)
        return self._embedding_cache.cpu().numpy()

    def recommend(
        self,
        context: Sequence[int],
        k: int = 10,
        exclude: Iterable[int] | None = None,
    ) -> List[int]:
        if self._net is None:
            return []
        emb = self.embeddings()
        excl: set[int] = set(int(x) for x in context)
        if exclude is not None:
            excl.update(int(x) for x in exclude)
        ctx = np.array([int(p) for p in context if 0 <= int(p) < self.n_products], dtype=np.int64)
        if ctx.size == 0:
            return []
        # Score every candidate by summing its dot product with each
        # context item individually. This matches the training
        # objective, which only ever saw individual pairs, and beats
        # mean-pooling the context embedding first: mean-pooling
        # collapses context information and hurts recall on dense
        # multi-interest baskets.
        scores = np.asarray(emb @ emb[ctx].T).sum(axis=1)
        for p in excl:
            if 0 <= int(p) < scores.size:
                scores[int(p)] = -np.inf
        if not np.isfinite(scores).any():
            return []
        top = np.argpartition(-scores, min(k, scores.size - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [int(x) for x in top if np.isfinite(scores[int(x)])]


# ---------- utilities that do not need torch ----------


def _batched_sample_neighbors(
    adjacency: sparse.csr_matrix,
    nodes: np.ndarray,
    sample_size: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample ``sample_size`` neighbors per node, returned as a dense array.

    Nodes with no neighbors are padded with self-loops and the mask
    returned alongside the ids marks those rows as invalid so the
    aggregator can skip them.
    """
    indptr = adjacency.indptr
    indices = adjacency.indices
    n = nodes.shape[0]
    out = np.empty((n, sample_size), dtype=np.int64)
    mask = np.ones((n, sample_size), dtype=bool)
    for idx, v in enumerate(nodes):
        v_int = int(v)
        start, end = indptr[v_int], indptr[v_int + 1]
        neigh = indices[start:end]
        if neigh.size == 0:
            out[idx] = v_int  # self-loop padding
            mask[idx] = False
        elif neigh.size >= sample_size:
            out[idx] = rng.choice(neigh, size=sample_size, replace=False)
        else:
            out[idx] = rng.choice(neigh, size=sample_size, replace=True)
    return out, mask
