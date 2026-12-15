"""NCF / NeuMF (Neural Collaborative Filtering - He et al., WWW 2017) bằng PyTorch."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Set

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender


class NCFRecommender(BaseRecommender):
    """NeuMF kết hợp nhánh GMF (tích Hadamard) và nhánh MLP (phi tuyến) với BCE loss."""

    name = "NCF"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        gmf_dim: int = 32,
        mlp_dim: int = 32,
        mlp_layers: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
        neg_ratio: int = 4,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        epochs: int = 40,
        batch_size: int = 512,
        patience: int = 6,
        seed: int = 42,
        device: str = "auto",
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.gmf_dim = gmf_dim
        self.mlp_dim = mlp_dim
        self.mlp_layers = mlp_layers
        self.dropout = dropout
        self.neg_ratio = neg_ratio
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self.device = device
        self.model_ = None
        self.dev_ = None
        self.best_epoch_: int = epochs

    def _build_net(self):
        import torch
        import torch.nn as nn

        class NeuMF(nn.Module):
            def __init__(self, n_u, n_i, g_dim, m_dim, layers, drop):
                super().__init__()
                self.u_gmf = nn.Embedding(n_u, g_dim)
                self.i_gmf = nn.Embedding(n_i, g_dim)
                self.u_mlp = nn.Embedding(n_u, m_dim)
                self.i_mlp = nn.Embedding(n_i, m_dim)

                mlp = []
                in_d = m_dim * 2
                for h in layers:
                    mlp.extend([nn.Linear(in_d, h), nn.ReLU(), nn.Dropout(drop)])
                    in_d = h
                self.mlp = nn.Sequential(*mlp)
                self.out = nn.Linear(g_dim + in_d, 1)

                for emb in (self.u_gmf, self.i_gmf, self.u_mlp, self.i_mlp):
                    nn.init.normal_(emb.weight, std=0.05)

            def forward(self, u, i):
                gmf = self.u_gmf(u) * self.i_gmf(i)
                mlp_in = torch.cat([self.u_mlp(u), self.i_mlp(i)], dim=-1)
                mlp_out = self.mlp(mlp_in)
                return self.out(torch.cat([gmf, mlp_out], dim=-1)).squeeze(-1)

        return NeuMF(self.n_users, self.n_items, self.gmf_dim, self.mlp_dim, self.mlp_layers, self.dropout)

    def fit(
        self,
        train_df: pd.DataFrame,
        val_gt: Optional[Dict[int, Set[int]]] = None,
        val_exclude: Optional[Dict[int, Set[int]]] = None,
        **kwargs,
    ) -> "NCFRecommender":
        import copy
        import torch
        import torch.nn.functional as F
        from src.evaluation.metrics import evaluate_score_matrix

        self.dev_ = torch.device(
            "cuda" if (self.device == "auto" and torch.cuda.is_available()) else ("cpu" if self.device == "auto" else self.device)
        )
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        self.model_ = self._build_net().to(self.dev_)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        u_pos = train_df["u_idx"].to_numpy(dtype=np.int64)
        i_pos = train_df["i_idx"].to_numpy(dtype=np.int64)
        user_pos_sets: Dict[int, Set[int]] = {}
        for u, i in zip(u_pos, i_pos):
            user_pos_sets.setdefault(int(u), set()).add(int(i))

        val_users = sorted(val_gt.keys()) if val_gt else []
        best_ndcg = -1.0
        best_weights = None
        no_imp = 0

        for epoch in range(1, self.epochs + 1):
            self.model_.train()
            n_pos = len(u_pos)
            u_neg = np.repeat(u_pos, self.neg_ratio)
            i_neg = rng.integers(0, self.n_items, size=len(u_neg))
            for idx in range(len(u_neg)):
                u_set = user_pos_sets[int(u_neg[idx])]
                while int(i_neg[idx]) in u_set:
                    i_neg[idx] = int(rng.integers(0, self.n_items))

            u_all = np.concatenate([u_pos, u_neg])
            i_all = np.concatenate([i_pos, i_neg])
            y_all = np.concatenate([np.ones(n_pos, dtype=np.float32), np.zeros(len(u_neg), dtype=np.float32)])

            perm = rng.permutation(len(u_all))
            u_t = torch.as_tensor(u_all[perm], dtype=torch.long, device=self.dev_)
            i_t = torch.as_tensor(i_all[perm], dtype=torch.long, device=self.dev_)
            y_t = torch.as_tensor(y_all[perm], dtype=torch.float32, device=self.dev_)

            for s in range(0, len(u_all), self.batch_size):
                logits = self.model_(u_t[s : s + self.batch_size], i_t[s : s + self.batch_size])
                loss = F.binary_cross_entropy_with_logits(logits, y_t[s : s + self.batch_size])
                opt.zero_grad()
                loss.backward()
                opt.step()

            if val_users and (epoch % 4 == 0 or epoch == self.epochs):
                scores_val = self.score_users(val_users)
                m_val, _ = evaluate_score_matrix(
                    scores_val, val_users, val_gt, val_exclude or {}, ks=(10,), primary_k=10
                )
                if m_val["NDCG@10"] > best_ndcg + 1e-5:
                    best_ndcg = m_val["NDCG@10"]
                    self.best_epoch_ = epoch
                    best_weights = copy.deepcopy(self.model_.state_dict())
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= self.patience:
                        break

        if best_weights is not None:
            self.model_.load_state_dict(best_weights)
        return self

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        import torch

        assert self.model_ is not None and self.dev_ is not None
        self.model_.eval()
        all_items = torch.arange(self.n_items, dtype=torch.long, device=self.dev_)
        out = np.zeros((len(user_indices), self.n_items), dtype=np.float32)
        with torch.no_grad():
            for row_i, u in enumerate(user_indices):
                u_vec = torch.full((self.n_items,), int(u), dtype=torch.long, device=self.dev_)
                out[row_i] = self.model_(u_vec, all_items).cpu().numpy()
        return out
