"""Các chiến lược Lai ghép (Hybrid): Adaptive Weighted Hybrid và Two-Stage Candidate Re-ranking."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender


def normalize_row_scores(scores: np.ndarray, method: str = "minmax") -> np.ndarray:
    """Chuẩn hóa điểm theo từng user để ghép hai mô hình khác thang đo một cách công bằng."""
    arr = np.asarray(scores, dtype=np.float32)
    if method == "zscore":
        mean = arr.mean(axis=1, keepdims=True)
        std = arr.std(axis=1, keepdims=True)
        safe_std = np.where(std > 1e-8, std, 1.0)
        return np.where(std > 1e-8, (arr - mean) / safe_std, 0.0).astype(np.float32)

    s_min = arr.min(axis=1, keepdims=True)
    s_max = arr.max(axis=1, keepdims=True)
    span = s_max - s_min
    safe_span = np.where(span > 1e-8, span, 1.0)
    return np.where(span > 1e-8, (arr - s_min) / safe_span, 0.0).astype(np.float32)


class AdaptiveHybridRecommender(BaseRecommender):
    """Lai ghép trọng số thích ứng theo độ dài lịch sử học tập |I_u| (chỉ tính từ Train).

    Công thức:
        alpha(u) = alpha_max * |I_u| / (|I_u| + lam)
        S(u, i)  = alpha(u) * Norm(S_cf(u, i)) + (1 - alpha(u)) * Norm(S_cbf(u, i))

    Ý nghĩa:
    - User mới (|I_u| nhỏ) -> ưu tiên tín hiệu ngữ nghĩa nội dung (BGE-M3 CBF).
    - User có lịch sử dày -> tăng dần đóng góp của đồ thị tri thức / lọc cộng tác (S-KGCN-UP+).
    """

    name = "Adaptive-Hybrid"

    def __init__(
        self,
        cf_model: BaseRecommender,
        cbf_model: BaseRecommender,
        n_users: int,
        alpha_max: float = 0.65,
        lam: float = 3.0,
        norm_method: str = "minmax",
        fit_submodels: bool = False,
        name: str = "Adaptive-Hybrid",
    ):
        self.name = name
        self.cf_model = cf_model
        self.cbf_model = cbf_model
        self.n_users = n_users
        self.alpha_max = alpha_max
        self.lam = lam
        self.norm_method = norm_method
        self.fit_submodels = fit_submodels
        self.user_hist_len_: Optional[np.ndarray] = None

    def fit(self, train_df: pd.DataFrame, **kwargs) -> "AdaptiveHybridRecommender":
        if self.fit_submodels:
            self.cf_model.fit(train_df, **kwargs)
            self.cbf_model.fit(train_df, **kwargs)

        counts = np.zeros(self.n_users, dtype=np.float32)
        u_counts = train_df.groupby("u_idx")["i_idx"].nunique()
        for u_idx, cnt in u_counts.items():
            if 0 <= int(u_idx) < self.n_users:
                counts[int(u_idx)] = float(cnt)
        self.user_hist_len_ = counts
        return self

    def fuse_precomputed(
        self,
        user_indices: Sequence[int],
        cf_scores: np.ndarray,
        cbf_scores: np.ndarray,
        alpha_max: Optional[float] = None,
        lam: Optional[float] = None,
    ) -> np.ndarray:
        """Gộp trực tiếp hai ma trận điểm đã tính sẵn (rất nhanh khi tìm siêu tham số trên Val)."""
        assert self.user_hist_len_ is not None
        a_max = self.alpha_max if alpha_max is None else alpha_max
        l_val = self.lam if lam is None else lam

        u_arr = np.asarray(user_indices, dtype=np.int64)
        hist_len = self.user_hist_len_[u_arr].reshape(-1, 1)
        alpha = (a_max * (hist_len / (hist_len + max(l_val, 1e-8)))).astype(np.float32)

        s_cf = normalize_row_scores(cf_scores, method=self.norm_method)
        s_cbf = normalize_row_scores(cbf_scores, method=self.norm_method)
        return (alpha * s_cf + (1.0 - alpha) * s_cbf).astype(np.float32)

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        cf_scores = self.cf_model.score_users(user_indices)
        cbf_scores = self.cbf_model.score_users(user_indices)
        return self.fuse_precomputed(user_indices, cf_scores, cbf_scores)


class TwoStageHybridRecommender(BaseRecommender):
    """Lai ghép 2 tầng: Tầng 1 truy xuất Top-M ứng viên (BGE-M3 CBF), Tầng 2 tái xếp hạng (S-KGCN-UP+)."""

    name = "Two-Stage-Hybrid"

    def __init__(
        self,
        stage1_model: BaseRecommender,
        stage2_model: BaseRecommender,
        top_m: int = 100,
        stage2_weight: float = 0.7,
        norm_method: str = "minmax",
        fit_submodels: bool = False,
        name: str = "Two-Stage-Hybrid",
    ):
        self.name = name
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model
        self.top_m = top_m
        self.stage2_weight = stage2_weight
        self.norm_method = norm_method
        self.fit_submodels = fit_submodels

    def fit(self, train_df: pd.DataFrame, **kwargs) -> "TwoStageHybridRecommender":
        if self.fit_submodels:
            self.stage1_model.fit(train_df, **kwargs)
            self.stage2_model.fit(train_df, **kwargs)
        return self

    def rerank_precomputed(
        self,
        stage1_scores: np.ndarray,
        stage2_scores: np.ndarray,
        top_m: Optional[int] = None,
        stage2_weight: Optional[float] = None,
    ) -> np.ndarray:
        """Tái xếp hạng Top-M ứng viên từ hai ma trận điểm đã tính sẵn."""
        m_cap = self.top_m if top_m is None else top_m
        w2 = self.stage2_weight if stage2_weight is None else stage2_weight

        s1 = normalize_row_scores(stage1_scores, method=self.norm_method)
        s2 = normalize_row_scores(stage2_scores, method=self.norm_method)
        n_users, n_items = s1.shape
        m_eff = min(m_cap, n_items)

        # Khóa học ngoài Top-M nhận điểm thấp hơn hẳn [0, 1] nhưng vẫn giữ thứ tự của Tầng 1 cho AUC toàn cục
        out = (s1 - 2.0).astype(np.float32)
        for u in range(n_users):
            cand = np.argpartition(-s1[u], m_eff - 1)[:m_eff]
            out[u, cand] = w2 * s2[u, cand] + (1.0 - w2) * s1[u, cand]
        return out

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        s1 = self.stage1_model.score_users(user_indices)
        s2 = self.stage2_model.score_users(user_indices)
        return self.rerank_precomputed(s1, s2)
