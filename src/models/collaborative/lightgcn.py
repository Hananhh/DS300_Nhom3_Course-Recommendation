"""LightGCN (He et al., SIGIR 2020) - SOTA Graph Collaborative Filtering trên đồ thị hai phía."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Set

import numpy as np
import pandas as pd
from scipy import sparse

from src.models.base import BaseRecommender


class LightGCNRecommender(BaseRecommender):
    """LightGCN lan truyền embedding tuyến tính đa tầng trên đồ thị tương tác User-Course."""

    name = "LightGCN"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 64,
        n_layers: int = 3,
        lr: float = 5e-3,
        reg: float = 1e-4,
        epochs: int = 80,
        batch_size: int = 512,
        patience: int = 8,
        seed: int = 42,
        device: str = "auto",
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self.device = device
        self.final_u_emb_: Optional[np.ndarray] = None
        self.final_i_emb_: Optional[np.ndarray] = None
        self.best_epoch_: int = epochs

    def _build_norm_adj(self, u_pos: np.ndarray, i_pos: np.ndarray):
        import torch

        n_nodes = self.n_users + self.n_items
        rows = np.concatenate([u_pos, i_pos + self.n_users])
        cols = np.concatenate([i_pos + self.n_users, u_pos])
        vals = np.ones(len(rows), dtype=np.float32)
        adj = sparse.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float32).tocsr()
        adj.sum_duplicates()

        deg = np.asarray(adj.sum(axis=1)).ravel()
        safe_deg = np.where(deg > 0, deg, 1.0)
        d_inv_sqrt = np.where(deg > 0, np.power(safe_deg, -0.5), 0.0).astype(np.float32)
        norm_adj = (sparse.diags(d_inv_sqrt) @ adj @ sparse.diags(d_inv_sqrt)).tocoo()

        indices = torch.as_tensor(np.vstack([norm_adj.row, norm_adj.col]), dtype=torch.long)
        values = torch.as_tensor(norm_adj.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(indices, values, size=(n_nodes, n_nodes)).coalesce()

    def fit(
        self,
        train_df: pd.DataFrame,
        val_gt: Optional[Dict[int, Set[int]]] = None,
        val_exclude: Optional[Dict[int, Set[int]]] = None,
        **kwargs,
    ) -> "LightGCNRecommender":
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from src.evaluation.metrics import evaluate_score_matrix

        dev = torch.device(
            "cuda" if (self.device == "auto" and torch.cuda.is_available()) else ("cpu" if self.device == "auto" else self.device)
        )
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        u_pos = train_df["u_idx"].to_numpy(dtype=np.int64)
        i_pos = train_df["i_idx"].to_numpy(dtype=np.int64)
        user_pos_sets: Dict[int, Set[int]] = {}
        for u, i in zip(u_pos, i_pos):
            user_pos_sets.setdefault(int(u), set()).add(int(i))

        norm_adj = self._build_norm_adj(u_pos, i_pos).to(dev)
        u_emb = nn.Embedding(self.n_users, self.emb_dim).to(dev)
        i_emb = nn.Embedding(self.n_items, self.emb_dim).to(dev)
        nn.init.normal_(u_emb.weight, std=0.05)
        nn.init.normal_(i_emb.weight, std=0.05)

        opt = torch.optim.Adam(list(u_emb.parameters()) + list(i_emb.parameters()), lr=self.lr)

        def propagate():
            x = torch.cat([u_emb.weight, i_emb.weight], dim=0)
            embs = [x]
            for _ in range(self.n_layers):
                x = torch.sparse.mm(norm_adj, x)
                embs.append(x)
            out = torch.stack(embs, dim=0).mean(dim=0)
            return out[: self.n_users], out[self.n_users :]

        val_users = sorted(val_gt.keys()) if val_gt else []
        best_ndcg = -1.0
        best_state = None
        no_imp = 0
        n_samples = len(u_pos)

        for epoch in range(1, self.epochs + 1):
            j_neg = rng.integers(0, self.n_items, size=n_samples)
            for idx in range(n_samples):
                u_set = user_pos_sets[int(u_pos[idx])]
                while int(j_neg[idx]) in u_set:
                    j_neg[idx] = int(rng.integers(0, self.n_items))

            perm = rng.permutation(n_samples)
            u_shuf = torch.as_tensor(u_pos[perm], dtype=torch.long, device=dev)
            i_shuf = torch.as_tensor(i_pos[perm], dtype=torch.long, device=dev)
            j_shuf = torch.as_tensor(j_neg[perm], dtype=torch.long, device=dev)

            for s in range(0, n_samples, self.batch_size):
                all_u, all_i = propagate()
                ub = u_shuf[s : s + self.batch_size]
                ib = i_shuf[s : s + self.batch_size]
                jb = j_shuf[s : s + self.batch_size]

                pos_s = (all_u[ub] * all_i[ib]).sum(dim=-1)
                neg_s = (all_u[ub] * all_i[jb]).sum(dim=-1)
                bpr = -F.logsigmoid(pos_s - neg_s).mean()
                reg_loss = (
                    self.reg
                    * (u_emb(ub).pow(2).sum() + i_emb(ib).pow(2).sum() + i_emb(jb).pow(2).sum())
                    / len(ub)
                )
                loss = bpr + reg_loss

                opt.zero_grad()
                loss.backward()
                opt.step()

            if val_users and (epoch % 5 == 0 or epoch == self.epochs):
                with torch.no_grad():
                    fu, fi = propagate()
                    self.final_u_emb_ = fu.detach().cpu().numpy().astype(np.float32)
                    self.final_i_emb_ = fi.detach().cpu().numpy().astype(np.float32)
                scores_val = self.score_users(val_users)
                m_val, _ = evaluate_score_matrix(
                    scores_val, val_users, val_gt, val_exclude or {}, ks=(10,), primary_k=10
                )
                if m_val["NDCG@10"] > best_ndcg + 1e-5:
                    best_ndcg = m_val["NDCG@10"]
                    self.best_epoch_ = epoch
                    best_state = (self.final_u_emb_.copy(), self.final_i_emb_.copy())
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= self.patience:
                        break

        if best_state is not None:
            self.final_u_emb_, self.final_i_emb_ = best_state
        else:
            with torch.no_grad():
                fu, fi = propagate()
                self.final_u_emb_ = fu.detach().cpu().numpy().astype(np.float32)
                self.final_i_emb_ = fi.detach().cpu().numpy().astype(np.float32)
        return self

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        assert self.final_u_emb_ is not None and self.final_i_emb_ is not None
        u_arr = np.asarray(user_indices, dtype=np.int64)
        return (self.final_u_emb_[u_arr] @ self.final_i_emb_.T).astype(np.float32)
