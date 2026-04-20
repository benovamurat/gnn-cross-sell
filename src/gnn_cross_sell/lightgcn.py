"""
LightGCN-style propagation over the co-purchase graph.

LightGCN (He et al. 2020) strips a graph convolution down to its
essentials: no feature transformation, no self-loop re-weighting, no
non-linearity. Each layer is

.. code::

    E^{(k+1)} = \\tilde{A} E^{(k)}

where ``\\tilde{A}`` is the symmetric normalization ``D^{-1/2} (A + I) D^{-1/2}``.
The final embedding is a layer-weighted combination of all intermediate
embeddings:

.. code::

    E = sum_{k=0..K} alpha_k * E^{(k)}

For a homogeneous product co-purchase graph, LightGCN is a strong,
fast baseline that often matches GraphSAGE while being far simpler to
train. We implement it in plain PyTorch so it shares the optional-torch
posture of :mod:`gnn_cross_sell.graphsage` and adds no new dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
from scipy import sparse

from .graph import symmetric_normalize

try:
    import torch
    from torch import nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "torch is required for LightGCN. "
            "Install with: pip install 'gnn-cross-sell[deep]'"
        )


@dataclass
class LightGCNConfig:
    epochs: int = 30
    batch_size: int = 1024
    lr: float = 5e-3
    weight_decay: float = 1e-4
    n_negatives: int = 3
    verbose: bool = False


def _sparse_to_torch(mat: sparse.csr_matrix, device) -> "torch.Tensor":
    coo = mat.tocoo()
    idx = torch.tensor(
        np.stack([coo.row, coo.col], axis=0), dtype=torch.long, device=device
    )
    val = torch.tensor(coo.data, dtype=torch.float32, device=device)
    # Disable the runtime invariant check: it emits a user warning on
    # newer torch builds and we construct the indices deterministically.
    try:
        torch.sparse.check_sparse_tensor_invariants.disable()
    except Exception:
        pass
    return torch.sparse_coo_tensor(idx, val, size=mat.shape).coalesce()


class LightGCN:
    """Lightweight graph convolution for cross-sell link prediction.

    The class is safe to import without torch; the ``_require_torch``
    guard fires only when the user instantiates it.
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        n_layers: int = 3,
        layer_weights: Sequence[float] | None = None,
        seed: int | None = None,
        device: str | None = None,
    ) -> None:
        _require_torch()
        self.embedding_dim = int(embedding_dim)
        self.n_layers = int(n_layers)
        if layer_weights is None:
            layer_weights = [1.0 / (self.n_layers + 1)] * (self.n_layers + 1)
        if len(layer_weights) != self.n_layers + 1:
            raise ValueError("layer_weights must have length n_layers + 1")
        self.layer_weights = tuple(float(x) for x in layer_weights)
        self.seed = seed
        if seed is not None:
            torch.manual_seed(int(seed))
        self.device = torch.device(device) if device else torch.device("cpu")

        self._embedding: "nn.Embedding | None" = None
        self._prop: "torch.Tensor | None" = None
        self.n_products: int = 0
        self._final_embedding: "torch.Tensor | None" = None

    def fit(
        self,
        adjacency: sparse.csr_matrix,
        config: LightGCNConfig | None = None,
    ) -> "LightGCN":
        _require_torch()
        cfg = config or LightGCNConfig()
        self.n_products = int(adjacency.shape[0])
        self._embedding = nn.Embedding(self.n_products, self.embedding_dim).to(self.device)
        nn.init.normal_(self._embedding.weight, std=0.05)

        norm_adj = symmetric_normalize(adjacency).astype(np.float32)
        self._prop = _sparse_to_torch(norm_adj, self.device)

        optimizer = torch.optim.Adam(
            self._embedding.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        coo = sparse.triu(adjacency, k=1).tocoo()
        pos_pairs = np.stack([coo.row, coo.col], axis=1).astype(np.int64)
        if pos_pairs.shape[0] == 0:
            raise ValueError("adjacency contains no positive edges")
        rng = np.random.default_rng(self.seed)

        history: List[float] = []
        for epoch in range(cfg.epochs):
            order = rng.permutation(pos_pairs.shape[0])
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, pos_pairs.shape[0], cfg.batch_size):
                batch = pos_pairs[order[start : start + cfg.batch_size]]
                u = torch.tensor(batch[:, 0], dtype=torch.long, device=self.device)
                v = torch.tensor(batch[:, 1], dtype=torch.long, device=self.device)
                neg_np = rng.integers(
                    0, self.n_products, size=(batch.shape[0], cfg.n_negatives)
                )
                neg = torch.tensor(neg_np, dtype=torch.long, device=self.device)

                all_emb = self._propagate()
                z_u = all_emb[u]
                z_v = all_emb[v]
                z_neg = all_emb[neg]

                pos_score = (z_u * z_v).sum(dim=-1)
                neg_score = (z_u.unsqueeze(1) * z_neg).sum(dim=-1)
                loss = -torch.log(
                    torch.sigmoid(pos_score.unsqueeze(1) - neg_score) + 1e-12
                ).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            if n_batches > 0:
                history.append(epoch_loss / n_batches)
                if cfg.verbose:
                    print(f"epoch {epoch + 1}/{cfg.epochs}  loss={history[-1]:.4f}")
        self._history = history
        # Cache final propagated embeddings for inference.
        with torch.no_grad():
            self._final_embedding = self._propagate().detach()
        return self

    def _propagate(self) -> "torch.Tensor":
        assert self._embedding is not None and self._prop is not None
        e0 = self._embedding.weight
        stacked = [self.layer_weights[0] * e0]
        e = e0
        for k in range(self.n_layers):
            e = torch.sparse.mm(self._prop, e)
            stacked.append(self.layer_weights[k + 1] * e)
        # Sum the weighted stack.
        out = stacked[0]
        for t in stacked[1:]:
            out = out + t
        return out

    def embeddings(self) -> np.ndarray:
        if self._final_embedding is None:
            raise RuntimeError("call .fit() before .embeddings()")
        return self._final_embedding.cpu().numpy()

    def recommend(
        self,
        context: Sequence[int],
        k: int = 10,
        exclude: Iterable[int] | None = None,
    ) -> List[int]:
        if self._final_embedding is None:
            return []
        emb = self.embeddings()
        excl: set[int] = set(int(x) for x in context)
        if exclude is not None:
            excl.update(int(x) for x in exclude)
        ctx = np.array([int(p) for p in context if 0 <= int(p) < self.n_products], dtype=np.int64)
        if ctx.size == 0:
            return []
        # Sum individual dot products from each context item: matches
        # the pairwise training objective better than pooling the
        # context into a single vector.
        scores = np.asarray(emb @ emb[ctx].T).sum(axis=1)
        for p in excl:
            if 0 <= int(p) < scores.size:
                scores[int(p)] = -np.inf
        if not np.isfinite(scores).any():
            return []
        top = np.argpartition(-scores, min(k, scores.size - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [int(x) for x in top if np.isfinite(scores[int(x)])]
