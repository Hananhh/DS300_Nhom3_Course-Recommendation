"""Giao diện chuẩn (Abstract Base Class) cho toàn bộ các mô hình khuyến nghị."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd


class BaseRecommender(ABC):
    """Mọi mô hình (Baseline, CF, CBF, Graph, Hybrid) đều kế thừa lớp này."""

    name: str = "BaseRecommender"

    @abstractmethod
    def fit(self, train_df: pd.DataFrame, **kwargs) -> "BaseRecommender":
        """Huấn luyện mô hình chỉ trên tập train_df (chứa cột u_idx, i_idx)."""
        raise NotImplementedError

    @abstractmethod
    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        """Trả về ma trận điểm dự đoán shape (len(user_indices), n_items) kiểu float32."""
        raise NotImplementedError

    def recommend_top_k(
        self,
        user_idx: int,
        k: int = 10,
        exclude_items: Optional[Set[int]] = None,
    ) -> List[Tuple[int, float]]:
        """Trả về danh sách Top-K (item_idx, score) cho 1 user, đã loại exclude_items."""
        scores = self.score_users([user_idx])[0].astype(np.float64, copy=True)
        if exclude_items:
            for item_idx in exclude_items:
                if 0 <= item_idx < len(scores):
                    scores[item_idx] = -np.inf
        k = min(k, len(scores))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(int(i), float(scores[i])) for i in top_idx if np.isfinite(scores[i])]
