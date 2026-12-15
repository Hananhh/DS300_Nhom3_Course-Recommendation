"""Lọc cộng tác dựa trên bộ nhớ (Memory-based CF): User-KNN và Item-KNN (Cosine / BM25)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from src.models.base import BaseRecommender


def _build_interaction_matrix(
    train_df: pd.DataFrame, n_users: int, n_items: int, weight_col: str | None = None
) -> sparse.csr_matrix:
    rows = train_df["u_idx"].to_numpy(dtype=np.int64)
    cols = train_df["i_idx"].to_numpy(dtype=np.int64)
    vals = (
        train_df[weight_col].to_numpy(dtype=np.float32)
        if weight_col and weight_col in train_df.columns
        else np.ones(len(train_df), dtype=np.float32)
    )
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n_users, n_items), dtype=np.float32)
    mat.sum_duplicates()
    return mat


def _row_l2_normalize(mat: sparse.csr_matrix) -> sparse.csr_matrix:
    norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    inv = np.where(norms > 1e-12, 1.0 / norms, 0.0).astype(np.float32)
    return sparse.diags(inv) @ mat


def _keep_top_k_sparse(sim_mat: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    """Chỉ giữ Top-K láng giềng lớn nhất trên mỗi hàng (bỏ chính nó trên đường chéo)."""
    sim_mat = sim_mat.tocsr(copy=True)
    sim_mat.setdiag(0.0)
    sim_mat.eliminate_zeros()
    if k <= 0:
        return sim_mat

    indptr = sim_mat.indptr
    indices = sim_mat.indices
    data = sim_mat.data
    new_rows, new_cols, new_vals = [], [], []
    for row in range(sim_mat.shape[0]):
        start, end = indptr[row], indptr[row + 1]
        if end <= start:
            continue
        r_idx = indices[start:end]
        r_val = data[start:end]
        if len(r_val) > k:
            top = np.argpartition(-r_val, k - 1)[:k]
            r_idx, r_val = r_idx[top], r_val[top]
        new_rows.append(np.full(len(r_val), row, dtype=np.int32))
        new_cols.append(r_idx)
        new_vals.append(r_val)

    if not new_vals:
        return sparse.csr_matrix(sim_mat.shape, dtype=np.float32)
    return sparse.csr_matrix(
        (np.concatenate(new_vals), (np.concatenate(new_rows), np.concatenate(new_cols))),
        shape=sim_mat.shape,
        dtype=np.float32,
    )


class UserKNNRecommender(BaseRecommender):
    """User-based KNN với độ tương đồng Cosine và trọng số IDF giảm thiên lệch khóa phổ biến."""

    name = "User-KNN"

    def __init__(self, n_users: int, n_items: int, k_neighbors: int = 30, use_idf: bool = True):
        self.n_users = n_users
        self.n_items = n_items
        self.k_neighbors = k_neighbors
        self.use_idf = use_idf
        self.R_: sparse.csr_matrix | None = None
        self.R_norm_: sparse.csr_matrix | None = None

    def fit(self, train_df: pd.DataFrame, **kwargs) -> "UserKNNRecommender":
        self.R_ = _build_interaction_matrix(train_df, self.n_users, self.n_items)
        R_weighted = self.R_
        if self.use_idf:
            item_deg = np.asarray((self.R_ > 0).sum(axis=0)).ravel()
            idf = np.log1p(self.n_users / (item_deg + 1.0)).astype(np.float32)
            R_weighted = self.R_ @ sparse.diags(idf)
        self.R_norm_ = _row_l2_normalize(R_weighted).tocsr()
        return self

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        assert self.R_ is not None and self.R_norm_ is not None
        u_arr = np.asarray(user_indices, dtype=np.int64)
        sim = (self.R_norm_[u_arr] @ self.R_norm_.T).toarray()
        # Bỏ self-similarity
        for row_i, u in enumerate(u_arr):
            sim[row_i, u] = 0.0
        # Chỉ giữ Top-K láng giềng
        if 0 < self.k_neighbors < sim.shape[1]:
            part = np.argpartition(-sim, self.k_neighbors, axis=1)[:, self.k_neighbors :]
            row_idx = np.arange(sim.shape[0])[:, None]
            sim[row_idx, part] = 0.0
        sim = np.clip(sim, 0.0, None)
        scores = sim @ self.R_
        return np.asarray(scores, dtype=np.float32)


class ItemKNNRecommender(BaseRecommender):
    """Item-based KNN với độ tương đồng Cosine (có tùy chọn trọng số IDF theo user)."""

    name = "Item-KNN"

    def __init__(self, n_users: int, n_items: int, k_neighbors: int = 30, shrink: float = 5.0):
        self.n_users = n_users
        self.n_items = n_items
        self.k_neighbors = k_neighbors
        self.shrink = shrink
        self.R_: sparse.csr_matrix | None = None
        self.S_item_: sparse.csr_matrix | None = None

    def fit(self, train_df: pd.DataFrame, **kwargs) -> "ItemKNNRecommender":
        self.R_ = _build_interaction_matrix(train_df, self.n_users, self.n_items)
        # Tính ma trận item-item cosine có shrinkage chống nhiễu khi đồng xuất hiện ít
        R_csc = self.R_.tocsc()
        cooc = (R_csc.T @ R_csc).tocsr()
        item_norms = np.sqrt(np.asarray(R_csc.multiply(R_csc).sum(axis=0)).ravel())
        denom = np.outer(item_norms, item_norms) + self.shrink
        sim_dense = np.divide(cooc.toarray(), denom, out=np.zeros((self.n_items, self.n_items), dtype=np.float32), where=denom > 0)
        np.fill_diagonal(sim_dense, 0.0)
        self.S_item_ = _keep_top_k_sparse(sparse.csr_matrix(sim_dense, dtype=np.float32), self.k_neighbors)
        return self

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        assert self.R_ is not None and self.S_item_ is not None
        u_arr = np.asarray(user_indices, dtype=np.int64)
        scores = (self.R_[u_arr] @ self.S_item_.T).toarray()
        return scores.astype(np.float32)
