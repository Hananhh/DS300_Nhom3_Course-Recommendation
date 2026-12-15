"""Mô hình Content-Based Filtering dùng chung cho TF-IDF (sparse) và Dense Embeddings (VN Bi-Encoder, BGE-M3)."""
from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from src.models.base import BaseRecommender
from src.utils import ebbinghaus_decay


ItemMatrix = Union[np.ndarray, sparse.spmatrix]


class ContentBasedRecommender(BaseRecommender):
    """Lọc dựa trên nội dung với hồ sơ người học trọng số Ebbinghaus + Sentiment (chỉ từ Train)."""

    def __init__(
        self,
        item_features: ItemMatrix,
        n_users: int,
        name: str = "CBF",
        use_ebbinghaus: bool = True,
        use_sentiment: bool = False,
        ebbinghaus_c: float = 1.25,
        ebbinghaus_k: float = 1.84,
    ):
        self.name = name
        self.n_users = n_users
        self.use_ebbinghaus = use_ebbinghaus
        self.use_sentiment = use_sentiment
        self.ebbinghaus_c = ebbinghaus_c
        self.ebbinghaus_k = ebbinghaus_k

        if sparse.issparse(item_features):
            self.item_mat_: ItemMatrix = normalize(item_features.tocsr().astype(np.float32), norm="l2", axis=1)
        else:
            self.item_mat_ = normalize(np.asarray(item_features, dtype=np.float32), norm="l2", axis=1)
        self.n_items = self.item_mat_.shape[0]
        self.user_profiles_: Optional[ItemMatrix] = None

    def fit(self, train_df: pd.DataFrame, **kwargs) -> "ContentBasedRecommender":
        if self.use_ebbinghaus and "review_dt" in train_df.columns:
            dt = pd.to_datetime(train_df["review_dt"], errors="coerce")
            ref_date = dt.max() if dt.notna().any() else pd.Timestamp("2026-01-01")
            weights = ebbinghaus_decay(
                train_df["review_dt"], ref_date, c=self.ebbinghaus_c, k=self.ebbinghaus_k
            )
        else:
            weights = np.ones(len(train_df), dtype=np.float32)

        if self.use_sentiment and "sentiment_weight" in train_df.columns:
            weights = weights * train_df["sentiment_weight"].to_numpy(dtype=np.float32)

        rows = train_df["u_idx"].to_numpy(dtype=np.int64)
        cols = train_df["i_idx"].to_numpy(dtype=np.int64)
        W = sparse.csr_matrix((weights, (rows, cols)), shape=(self.n_users, self.n_items), dtype=np.float32)
        W.sum_duplicates()

        if sparse.issparse(self.item_mat_):
            profiles = (W @ self.item_mat_).tocsr()
            self.user_profiles_ = normalize(profiles, norm="l2", axis=1)
        else:
            profiles = np.asarray(W @ self.item_mat_, dtype=np.float32)
            self.user_profiles_ = normalize(profiles, norm="l2", axis=1)
        return self

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        assert self.user_profiles_ is not None
        u_arr = np.asarray(user_indices, dtype=np.int64)
        if sparse.issparse(self.item_mat_):
            scores = (self.user_profiles_[u_arr] @ self.item_mat_.T).toarray()
            return scores.astype(np.float32)
        return (self.user_profiles_[u_arr] @ self.item_mat_.T).astype(np.float32)

    def score_query_embedding(self, query_vec: np.ndarray) -> np.ndarray:
        """Tính độ tương đồng cosine giữa 1 vector truy vấn (cho Demo tìm kiếm tự do) và toàn bộ khóa học."""
        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        q = normalize(q, norm="l2", axis=1)
        res = q @ self.item_mat_.T
        if sparse.issparse(res):
            return res.toarray().ravel().astype(np.float32)
        return np.asarray(res, dtype=np.float32).ravel()
