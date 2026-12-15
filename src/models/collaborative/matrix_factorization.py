"""BPR-MF (Bayesian Personalized Ranking Matrix Factorization) bằng PyTorch cho Implicit Feedback."""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Set

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender


class BPRMFRecommender(BaseRecommender):
    """Matrix Factorization tối ưu BPR pairwise loss cho bài toán xếp hạng Top-K."""

    name = "BPR-MF"

    def __init__(
        self,
        n_users: int,
        n_items: int,
        emb_dim: int = 64,
        lr: float = 5e-3,
        reg: float = 1e-4,
        epochs: int = 60,
        batch_size: int = 512,
        patience: int = 8,
        seed: int = 42,
        device: str = "auto",
    ):
        self.n_users = n_users
        self.n_items = n_items
        self.emb_dim = emb_dim
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self.device = device
        self.user_emb_: Optional[np.ndarray] = None
        self.item_emb_: Optional[np.ndarray] = None
        self.item_bias_: Optional[np.ndarray] = None
        self.best_epoch_: int = epochs

    def fit(
        self,
        train_df: pd.DataFrame,
        val_gt: Optional[Dict[int, Set[int]]] = None,
        val_exclude: Optional[Dict[int, Set[int]]] = None,
        **kwargs,
    ) -> "BPRMFRecommender":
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

        user_emb = nn.Embedding(self.n_users, self.emb_dim).to(dev)
        item_emb = nn.Embedding(self.n_items, self.emb_dim).to(dev)
        item_bias = nn.Embedding(self.n_items, 1).to(dev)
        nn.init.normal_(user_emb.weight, std=0.05)
        nn.init.normal_(item_emb.weight, std=0.05)
        nn.init.zeros_(item_bias.weight)

        opt = torch.optim.Adam(
            list(user_emb.parameters()) + list(item_emb.parameters()) + list(item_bias.parameters()),
            lr=self.lr,
        )

        best_ndcg = -1.0
        best_state = None
        no_imp = 0
        val_users = sorted(val_gt.keys()) if val_gt else []
        n_samples = len(u_pos)

        for epoch in range(1, self.epochs + 1):
            # Lấy mẫu âm (negative sampling) không nằm trong tập dương của user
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
                ub = u_shuf[s : s + self.batch_size]
                ib = i_shuf[s : s + self.batch_size]
                jb = j_shuf[s : s + self.batch_size]

                ue = user_emb(ub)
                ie = item_emb(ib)
                je = item_emb(jb)
                pos_score = (ue * ie).sum(dim=-1) + item_bias(ib).squeeze(-1)
                neg_score = (ue * je).sum(dim=-1) + item_bias(jb).squeeze(-1)

                bpr_loss = -F.logsigmoid(pos_score - neg_score).mean()
                reg_loss = self.reg * (ue.pow(2).sum() + ie.pow(2).sum() + je.pow(2).sum()) / len(ub)
                loss = bpr_loss + reg_loss

                opt.zero_grad()
                loss.backward()
                opt.step()

            if val_users and (epoch % 5 == 0 or epoch == self.epochs):
                with torch.no_grad():
                    self.user_emb_ = user_emb.weight.detach().cpu().numpy().astype(np.float32)
                    self.item_emb_ = item_emb.weight.detach().cpu().numpy().astype(np.float32)
                    self.item_bias_ = item_bias.weight.detach().cpu().numpy().ravel().astype(np.float32)
                scores_val = self.score_users(val_users)
                m_val, _ = evaluate_score_matrix(
                    scores_val, val_users, val_gt, val_exclude or {}, ks=(10,), primary_k=10
                )
                if m_val["NDCG@10"] > best_ndcg + 1e-5:
                    best_ndcg = m_val["NDCG@10"]
                    self.best_epoch_ = epoch
                    best_state = (self.user_emb_.copy(), self.item_emb_.copy(), self.item_bias_.copy())
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= self.patience:
                        break

        if best_state is not None:
            self.user_emb_, self.item_emb_, self.item_bias_ = best_state
        else:
            self.user_emb_ = user_emb.weight.detach().cpu().numpy().astype(np.float32)
            self.item_emb_ = item_emb.weight.detach().cpu().numpy().astype(np.float32)
            self.item_bias_ = item_bias.weight.detach().cpu().numpy().ravel().astype(np.float32)
        return self

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        assert self.user_emb_ is not None and self.item_emb_ is not None and self.item_bias_ is not None
        u_arr = np.asarray(user_indices, dtype=np.int64)
        return (self.user_emb_[u_arr] @ self.item_emb_.T + self.item_bias_[None, :]).astype(np.float32)
