"""Tiện ích dùng chung: cố định seed, nạp bộ dữ liệu đã chia và trọng số Ebbinghaus."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


def seed_everything(seed: int = 42) -> None:
    """Cố định random seed cho Python, NumPy và PyTorch (nếu có)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def ebbinghaus_decay(
    review_dates: pd.Series,
    ref_date: pd.Timestamp,
    c: float = 1.25,
    k: float = 1.84,
) -> np.ndarray:
    """Tính trọng số suy giảm thời gian theo đường cong lãng quên Ebbinghaus.

    Công thức (Applied Sciences, 2023):
        f(dt) = k / ( (log10(dt_days + 1))^c + k )  thuộc (0, 1]
    - dt_days = 0 (tương tác gần nhất với mốc ref_date) -> trọng số = 1.0
    - dt_days càng lớn -> trọng số giảm dần trơn về (0, 1).
    Lưu ý: ref_date PHẢI lấy từ tập Train để tránh rò rỉ dữ liệu tương lai.
    """
    dt = pd.to_datetime(review_dates, errors="coerce")
    delta_days = (ref_date - dt).dt.days.clip(lower=0).fillna(365.0).to_numpy(dtype=np.float64)
    denom = np.power(np.log10(delta_days + 1.0), c) + k
    return (k / denom).astype(np.float32)


@dataclass
class DatasetBundle:
    """Chứa toàn bộ bảng dữ liệu sạch và ánh xạ chỉ số cố định dùng chung cho mọi mô hình."""

    courses: pd.DataFrame
    train_main: pd.DataFrame
    val_warm: pd.DataFrame
    test_warm: pd.DataFrame
    test_user_cold: pd.DataFrame
    train_for_item_cold: pd.DataFrame
    test_item_cold: pd.DataFrame
    kg_triples: pd.DataFrame
    stopwords: Set[str]

    item2idx: Dict[str, int]
    idx2item: List[str]
    user2idx: Dict[str, int]
    idx2user: List[str]

    @property
    def n_items(self) -> int:
        return len(self.idx2item)

    @property
    def n_users(self) -> int:
        return len(self.idx2user)

    def map_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Gắn cột u_idx, i_idx nhất quán vào bảng tương tác."""
        out = df.copy()
        out["u_idx"] = out["user_id"].map(self.user2idx)
        out["i_idx"] = out["course_id"].map(self.item2idx)
        out = out.dropna(subset=["u_idx", "i_idx"]).copy()
        out["u_idx"] = out["u_idx"].astype(np.int64)
        out["i_idx"] = out["i_idx"].astype(np.int64)
        return out

    def build_history_dict(self, *dfs: pd.DataFrame) -> Dict[int, Set[int]]:
        """Gom tập i_idx đã tương tác của từng u_idx (dùng để che lịch sử khi đánh giá)."""
        hist: Dict[int, Set[int]] = {}
        for df in dfs:
            m = self.map_interactions(df)
            for u, i in zip(m["u_idx"].to_numpy(), m["i_idx"].to_numpy()):
                hist.setdefault(int(u), set()).add(int(i))
        return hist

    def build_ground_truth(self, eval_df: pd.DataFrame) -> Dict[int, Set[int]]:
        """Tạo dict {u_idx: {i_idx_true, ...}} cho tập validation/test."""
        return self.build_history_dict(eval_df)


def load_dataset_bundle(repo_root: Path) -> DatasetBundle:
    """Nạp toàn bộ dữ liệu từ data/processed và data/external."""
    proc = Path(repo_root) / "data" / "processed"
    ext = Path(repo_root) / "data" / "external"

    courses = pd.read_csv(proc / "courses_clean.csv").reset_index(drop=True)
    train_main = pd.read_csv(proc / "train_main.csv")
    val_warm = pd.read_csv(proc / "val_warm.csv")
    test_warm = pd.read_csv(proc / "test_warm.csv")
    test_user_cold = pd.read_csv(proc / "test_user_cold.csv")
    train_for_item_cold = pd.read_csv(proc / "train_for_item_cold.csv")
    test_item_cold = pd.read_csv(proc / "test_item_cold.csv")
    kg_triples = pd.read_csv(proc / "unica_kg_triples.csv")

    sw_path = ext / "vietnamese-stopwords-dash.txt"
    stopwords: Set[str] = set()
    if sw_path.exists():
        stopwords = {
            line.strip().lower()
            for line in sw_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    idx2item = courses["course_id"].astype(str).tolist()
    item2idx = {cid: idx for idx, cid in enumerate(idx2item)}

    all_users = pd.concat(
        [
            train_main["user_id"],
            val_warm["user_id"],
            test_warm["user_id"],
            test_user_cold["user_id"],
            train_for_item_cold["user_id"],
            test_item_cold["user_id"],
        ],
        ignore_index=True,
    ).dropna().astype(str).unique()
    idx2user = sorted(all_users.tolist())
    user2idx = {uid: idx for idx, uid in enumerate(idx2user)}

    return DatasetBundle(
        courses=courses,
        train_main=train_main,
        val_warm=val_warm,
        test_warm=test_warm,
        test_user_cold=test_user_cold,
        train_for_item_cold=train_for_item_cold,
        test_item_cold=test_item_cold,
        kg_triples=kg_triples,
        stopwords=stopwords,
        item2idx=item2idx,
        idx2item=idx2item,
        user2idx=user2idx,
        idx2user=idx2user,
    )
