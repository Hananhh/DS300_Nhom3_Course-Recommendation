"""Ebbinghaus-Cluster-CF (Kế thừa Bài báo 2 - Applied Sciences Q2, 04/2023).

4 bước cốt lõi:
1. Ma trận sở thích động theo đường cong lãng quên Ebbinghaus (c=1.25, k=1.84).
2. Vector năng lực / thuộc tính khóa học đa chiều (thuộc tính tĩnh + PCA từ semantic embedding, zero leakage).
3. Phân cụm user bằng K-Means trên hồ sơ kết hợp (sở thích động + năng lực đa chiều).
4. Lọc cộng tác trong từng cụm với độ tương đồng gộp 3 thành phần:
   S(u, v) = alpha * S_pref + beta * S_attr + gamma * S_cap.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize

from src.models.base import BaseRecommender
from src.utils import ebbinghaus_decay


class EbbinghausClusterCFRecommender(BaseRecommender):
    """Tái lập & cải tiến bài báo Applied Sciences (2023) cho dữ liệu khóa học Unica."""

    name = "Ebbinghaus-Cluster-CF"

    def __init__(
        self,
        courses_df: pd.DataFrame,
        n_users: int,
        n_items: int,
        n_clusters: int = 15,
        k_neighbors: int = 25,
        alpha: float = 0.50,
        beta: float = 0.25,
        gamma: float = 0.25,
        ebbinghaus_c: float = 1.25,
        ebbinghaus_k: float = 1.84,
        pca_dim: int = 5,
        course_embeddings: Optional[np.ndarray] = None,
        seed: int = 42,
    ):
        self.courses_df = courses_df.reset_index(drop=True)
        self.n_users = n_users
        self.n_items = n_items
        self.n_clusters = n_clusters
        self.k_neighbors = k_neighbors
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.ebbinghaus_c = ebbinghaus_c
        self.ebbinghaus_k = ebbinghaus_k
        self.pca_dim = pca_dim
        self.course_embeddings = course_embeddings
        self.seed = seed

        self.R_dyn_: Optional[sparse.csr_matrix] = None
        self.R_dyn_norm_: Optional[sparse.csr_matrix] = None
        self.U_attr_norm_: Optional[np.ndarray] = None
        self.U_cap_norm_: Optional[np.ndarray] = None
        self.user_clusters_: Optional[np.ndarray] = None
        self.item_cap_matrix_: Optional[np.ndarray] = None

    def _build_static_course_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Xây ma trận thuộc tính tĩnh (không dùng rating_count/students để tránh rò rỉ Cold-Start)."""
        df = self.courses_df
        num = np.column_stack(
            [
                np.log1p(df["price_vnd"].fillna(df["price_vnd"].median()).clip(lower=0).to_numpy()),
                np.log1p(df["duration_hours"].fillna(df["duration_hours"].median()).clip(lower=0).to_numpy()),
                np.log1p(df["num_lectures"].fillna(df["num_lectures"].median()).clip(lower=0).to_numpy()),
                df["discount_pct"].fillna(0.0).to_numpy(),
            ]
        )
        num_scaled = StandardScaler().fit_transform(num)

        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        cat_mat = ohe.fit_transform(df[["primary_category"]].fillna("unknown"))

        # Ma trận thuộc tính khóa học (giá + thời lượng + số bài + danh mục)
        attr_mat = np.hstack([num_scaled, cat_mat]).astype(np.float32)

        # Ma trận năng lực đa chiều (nén PCA 5 chiều theo bài báo 2023, kết hợp semantic embedding nếu có)
        if self.course_embeddings is not None:
            n_comp = min(self.pca_dim, self.course_embeddings.shape[1], len(df) - 1)
            emb_pca = PCA(n_components=n_comp, random_state=self.seed).fit_transform(self.course_embeddings)
            cap_raw = np.hstack([num_scaled, emb_pca])
        else:
            cap_raw = attr_mat
        n_cap = min(self.pca_dim, cap_raw.shape[1], len(df) - 1)
        cap_mat = PCA(n_components=n_cap, random_state=self.seed).fit_transform(cap_raw).astype(np.float32)
        return attr_mat, cap_mat

    def fit(self, train_df: pd.DataFrame, **kwargs) -> "EbbinghausClusterCFRecommender":
        # Bước 1: Đường cong lãng quên Ebbinghaus (mốc ref_date lấy từ tập Train)
        dt = pd.to_datetime(train_df["review_dt"], errors="coerce")
        ref_date = dt.max() if dt.notna().any() else pd.Timestamp("2026-01-01")
        w_ebb = ebbinghaus_decay(train_df["review_dt"], ref_date, c=self.ebbinghaus_c, k=self.ebbinghaus_k)

        # Nếu có sentiment_weight (chỉ trên tập Train), nhân thêm để làm mịn mức hài lòng
        if "sentiment_weight" in train_df.columns:
            w_ebb = w_ebb * train_df["sentiment_weight"].to_numpy(dtype=np.float32)

        rows = train_df["u_idx"].to_numpy(dtype=np.int64)
        cols = train_df["i_idx"].to_numpy(dtype=np.int64)
        R_dyn = sparse.csr_matrix((w_ebb, (rows, cols)), shape=(self.n_users, self.n_items), dtype=np.float32)
        R_dyn.sum_duplicates()
        self.R_dyn_ = R_dyn
        self.R_dyn_norm_ = normalize(R_dyn, norm="l2", axis=1)

        # Bước 2: Hồ sơ thuộc tính & năng lực đa chiều cho từng user (trung bình có trọng số Ebbinghaus)
        attr_mat, cap_mat = self._build_static_course_matrices()
        self.item_cap_matrix_ = cap_mat

        row_sums = np.asarray(R_dyn.sum(axis=1)).ravel()
        inv_sums = np.where(row_sums > 1e-12, 1.0 / row_sums, 0.0).astype(np.float32)
        W_row = sparse.diags(inv_sums) @ R_dyn

        U_attr = np.asarray(W_row @ attr_mat, dtype=np.float32)
        U_cap = np.asarray(W_row @ cap_mat, dtype=np.float32)
        self.U_attr_norm_ = normalize(U_attr, norm="l2", axis=1)
        self.U_cap_norm_ = normalize(U_cap, norm="l2", axis=1)

        # Bước 3: Phân cụm user bằng K-Means trên [SVD(R_dyn), U_cap]
        active_mask = row_sums > 0
        active_idx = np.where(active_mask)[0]
        self.user_clusters_ = np.full(self.n_users, -1, dtype=np.int32)
        if len(active_idx) >= 2:
            svd_dim = min(16, len(active_idx) - 1, self.n_items - 1)
            pref_low = TruncatedSVD(n_components=svd_dim, random_state=self.seed).fit_transform(
                self.R_dyn_norm_[active_idx]
            )
            clust_feat = StandardScaler().fit_transform(np.hstack([pref_low, U_cap[active_idx]]))
            k_eff = min(self.n_clusters, max(1, len(active_idx) // 20))
            km = KMeans(n_clusters=k_eff, n_init=10, random_state=self.seed)
            self.user_clusters_[active_idx] = km.fit_predict(clust_feat)
        return self

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        assert self.R_dyn_ is not None and self.R_dyn_norm_ is not None
        assert self.U_attr_norm_ is not None and self.U_cap_norm_ is not None and self.user_clusters_ is not None

        u_arr = np.asarray(user_indices, dtype=np.int64)
        out = np.zeros((len(u_arr), self.n_items), dtype=np.float32)

        # Bước 4: Lọc cộng tác trong từng cụm bằng độ tương đồng gộp 3 thành phần
        for row_i, u in enumerate(u_arr):
            cid = self.user_clusters_[u]
            if cid < 0:
                continue
            members = np.where(self.user_clusters_ == cid)[0]
            members = members[members != u]
            if len(members) == 0:
                continue

            s_pref = (self.R_dyn_norm_[u] @ self.R_dyn_norm_[members].T).toarray().ravel()
            s_attr = self.U_attr_norm_[members] @ self.U_attr_norm_[u]
            s_cap = self.U_cap_norm_[members] @ self.U_cap_norm_[u]
            sim = np.clip(self.alpha * s_pref + self.beta * s_attr + self.gamma * s_cap, 0.0, None)

            if 0 < self.k_neighbors < len(sim):
                top = np.argpartition(-sim, self.k_neighbors - 1)[: self.k_neighbors]
                members, sim = members[top], sim[top]

            denom = float(sim.sum())
            if denom > 1e-12:
                out[row_i] = np.asarray((sim @ self.R_dyn_[members]) / denom, dtype=np.float32).ravel()
        return out
