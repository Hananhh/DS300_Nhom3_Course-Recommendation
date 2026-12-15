"""Khung đánh giá Full-Ranking thống nhất & kiểm định ý nghĩa thống kê (Wilcoxon)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import wilcoxon


def compute_item_novelty(train_item_indices: np.ndarray, n_items: int) -> np.ndarray:
    """Self-information Novelty: -log2(p(i)), tính hoàn toàn trên tập Train (có làm mịn Laplace)."""
    counts = np.bincount(train_item_indices, minlength=n_items).astype(np.float64)
    probs = (counts + 1.0) / (counts.sum() + n_items)
    return (-np.log2(probs)).astype(np.float32)


def evaluate_score_matrix(
    score_matrix: np.ndarray,
    eval_users: Sequence[int],
    ground_truth: Dict[int, Set[int]],
    exclude_history: Dict[int, Set[int]],
    ks: Sequence[int] = (5, 10, 20),
    item_embeddings: Optional[np.ndarray] = None,
    item_novelty: Optional[np.ndarray] = None,
    primary_k: int = 10,
    tie_seed: int = 42,
) -> Tuple[Dict[str, float], Dict[int, float]]:
    """Đánh giá Full-Ranking trên toàn bộ không gian khóa học.

    Trả về:
        - metrics: dict gồm HR@K, Recall@K, Precision@K, NDCG@K, MRR@10, AUC,
                   Coverage@primary_k, ILD@primary_k, Novelty@primary_k.
        - per_user_ndcg: dict {u_idx: ndcg@primary_k} dùng cho kiểm định thống kê Wilcoxon.
    Lưu ý:
        Trong thiết lập Leave-One-Out (mỗi user có đúng 1 ground-truth item),
        HR@K == Recall@K và Precision@K == HR@K / K.
    """
    n_users, n_items = score_matrix.shape
    max_k = max(ks)

    # Chuẩn hóa L2 embedding 1 lần để tính ILD nhanh
    emb_norm = None
    if item_embeddings is not None:
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        emb_norm = item_embeddings / np.clip(norms, 1e-12, None)

    hrs = {k: [] for k in ks}
    recalls = {k: [] for k in ks}
    precisions = {k: [] for k in ks}
    ndcgs = {k: [] for k in ks}
    mrrs: List[float] = []
    aucs: List[float] = []
    ilds: List[float] = []
    novs: List[float] = []
    recommended_pool: Set[int] = set()
    per_user_ndcg: Dict[int, float] = {}

    for row_idx, u in enumerate(eval_users):
        gt_items = ground_truth.get(u, set())
        if not gt_items:
            continue

        scores = score_matrix[row_idx].astype(np.float64, copy=True)
        # Xử lý NaN nếu mô hình nào trả về giá trị lỗi
        scores = np.where(np.isfinite(scores), scores, -1e9)

        # Che lịch sử train/val (không bao giờ che ground_truth)
        excl = exclude_history.get(u, set()) - gt_items
        if excl:
            excl_arr = np.fromiter(excl, dtype=np.int64)
            scores[excl_arr] = -np.inf

        # Full-ranking exact ROC-AUC (tính xác suất score(pos) > score(neg))
        valid_mask = np.isfinite(scores)
        gt_arr = np.fromiter(gt_items, dtype=np.int64)
        neg_mask = valid_mask.copy()
        neg_mask[gt_arr] = False
        neg_scores = scores[neg_mask]
        if len(neg_scores) > 0:
            pos_scores = scores[gt_arr]
            # Vectorized pairwise comparison: > counts 1.0, == counts 0.5
            gt_cmp = (pos_scores[:, None] > neg_scores[None, :]).astype(np.float64)
            eq_cmp = (pos_scores[:, None] == neg_scores[None, :]).astype(np.float64) * 0.5
            aucs.append(float((gt_cmp + eq_cmp).mean()))

        # Lấy Top-max_k: phá hòa công bằng bằng khóa ngẫu nhiên cố định theo user (tránh thiên lệch theo chỉ số i_idx)
        u_rng = np.random.default_rng(tie_seed + int(u))
        tie_key = u_rng.random(n_items)
        order = np.lexsort((tie_key, -scores))
        top_k_idx = order[: min(max_k, n_items)]

        hits_bin = np.array([1.0 if int(i) in gt_items else 0.0 for i in top_k_idx], dtype=np.float64)

        for k in ks:
            h = hits_bin[:k]
            n_hit = float(h.sum())
            hrs[k].append(1.0 if n_hit > 0 else 0.0)
            recalls[k].append(n_hit / len(gt_items))
            precisions[k].append(n_hit / k)

            discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
            dcg = float((h * discounts).sum())
            ideal_len = min(len(gt_items), k)
            idcg = float(discounts[:ideal_len].sum())
            ndcg_val = dcg / idcg if idcg > 0 else 0.0
            ndcgs[k].append(ndcg_val)
            if k == primary_k:
                per_user_ndcg[int(u)] = ndcg_val

        # MRR@primary_k
        hit_pos = np.where(hits_bin[:primary_k] > 0)[0]
        mrrs.append(1.0 / (int(hit_pos[0]) + 1) if len(hit_pos) > 0 else 0.0)

        # Beyond-Accuracy @ primary_k
        top_p = top_k_idx[:primary_k]
        recommended_pool.update(int(i) for i in top_p)

        if emb_norm is not None and len(top_p) >= 2:
            vecs = emb_norm[top_p]
            sim_mat = vecs @ vecs.T
            triu = sim_mat[np.triu_indices(len(top_p), k=1)]
            ilds.append(float(np.mean(1.0 - np.clip(triu, -1.0, 1.0))))

        if item_novelty is not None:
            novs.append(float(np.mean(item_novelty[top_p])))

    metrics: Dict[str, float] = {}
    for k in ks:
        metrics[f"HR@{k}"] = float(np.mean(hrs[k])) if hrs[k] else 0.0
        metrics[f"Recall@{k}"] = float(np.mean(recalls[k])) if recalls[k] else 0.0
        metrics[f"Precision@{k}"] = float(np.mean(precisions[k])) if precisions[k] else 0.0
        metrics[f"NDCG@{k}"] = float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0

    metrics[f"MRR@{primary_k}"] = float(np.mean(mrrs)) if mrrs else 0.0
    metrics["AUC"] = float(np.mean(aucs)) if aucs else 0.5
    metrics[f"Coverage@{primary_k}"] = len(recommended_pool) / float(n_items)
    if ilds:
        metrics[f"ILD@{primary_k}"] = float(np.mean(ilds))
    if novs:
        metrics[f"Novelty@{primary_k}"] = float(np.mean(novs))

    return metrics, per_user_ndcg


def wilcoxon_significance(
    per_user_a: Dict[int, float],
    per_user_b: Dict[int, float],
) -> Dict[str, float]:
    """Kiểm định Wilcoxon signed-rank (paired, two-sided) so sánh 2 mô hình trên cùng tập user."""
    common_users = sorted(set(per_user_a.keys()) & set(per_user_b.keys()))
    a = np.array([per_user_a[u] for u in common_users], dtype=np.float64)
    b = np.array([per_user_b[u] for u in common_users], dtype=np.float64)
    diff = a - b
    mean_diff = float(diff.mean()) if len(diff) > 0 else 0.0
    if np.allclose(diff, 0.0):
        return {"n_users": len(common_users), "mean_diff": 0.0, "p_value": 1.0}
    stat, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return {"n_users": len(common_users), "mean_diff": mean_diff, "stat": float(stat), "p_value": float(p_val)}
