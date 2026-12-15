"""Baseline độ phổ biến (Popularity) tính hoàn toàn trên tập Train."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    """Xếp hạng khóa học theo số lượt tương tác tích cực trong tập Train (zero leakage)."""

    name = "Popularity"

    def __init__(self, n_items: int):
        self.n_items = n_items
        self.item_scores_: np.ndarray = np.zeros(n_items, dtype=np.float32)

    def fit(self, train_df: pd.DataFrame, **kwargs) -> "PopularityRecommender":
        counts = np.bincount(train_df["i_idx"].to_numpy(dtype=np.int64), minlength=self.n_items)
        self.item_scores_ = counts.astype(np.float32)
        return self

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        return np.tile(self.item_scores_[None, :], (len(user_indices), 1))
