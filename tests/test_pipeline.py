"""Kiểm thử toàn diện đường ống dữ liệu, độ đo đánh giá và các mô hình khuyến nghị (Zero-Leakage)."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.metrics import (
    compute_item_novelty,
    evaluate_score_matrix,
    wilcoxon_significance,
)
from src.features.text_features import (
    augment_kg_with_semantic_edges,
    build_tfidf_matrix,
)
from src.models.baselines import PopularityRecommender
from src.models.collaborative.ebbinghaus_cf import EbbinghausClusterCFRecommender
from src.models.collaborative.knn import ItemKNNRecommender, UserKNNRecommender
from src.models.content_based.cbf import ContentBasedRecommender
from src.models.hybrid import AdaptiveHybridRecommender, TwoStageHybridRecommender
from src.utils import ebbinghaus_decay, load_dataset_bundle, seed_everything


def test_syntax_all_src_modules() -> None:
    """Kiểm tra cú pháp và mã hóa UTF-8 (không BOM) cho mọi file Python trong src/."""
    py_files = sorted((REPO_ROOT / "src").rglob("*.py"))
    assert len(py_files) >= 12, f"Quá ít file trong src/: {len(py_files)}"
    for path in py_files:
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"Phát hiện UTF-8 BOM ở {path.relative_to(REPO_ROOT)}"
        ast.parse(raw.decode("utf-8"), filename=str(path.relative_to(REPO_ROOT)))
    print(f"[PASS] Syntax & UTF-8 check: {len(py_files)} files in src/")


def test_ebbinghaus_decay() -> None:
    """Đường cong Ebbinghaus phải bằng 1.0 tại dt=0 và giảm đơn điệu theo thời gian."""
    ref = pd.Timestamp("2026-03-01")
    dates = pd.Series(["2026-03-01", "2026-02-20", "2025-03-01", "2020-03-01", None])
    w = ebbinghaus_decay(dates, ref_date=ref, c=1.25, k=1.84)
    assert np.isfinite(w).all()
    assert abs(float(w[0]) - 1.0) < 1e-6
    assert w[0] > w[1] > w[2] > w[3] > 0.0
    print("[PASS] Ebbinghaus decay monotonicity & NaT safety")


def test_metrics_exactness_and_masking() -> None:
    """Kiểm chứng chính xác HR@K, NDCG@K, MRR@10, AUC, Coverage, Novelty, ILD và che lịch sử."""
    # 2 user, 6 item
    # User 0: history={0}, ground_truth={2}. Scores: item 0 cực cao (phải bị che), item 2 hạng 2 -> NDCG=1/log2(3)
    # User 1: history={1}, ground_truth={4}. Scores: item 4 hạng 1 -> NDCG=1.0
    scores = np.array(
        [
            [100.0, 0.9, 0.8, 0.5, 0.2, 0.1],
            [0.1, 99.0, 0.3, 0.4, 0.95, 0.2],
        ],
        dtype=np.float32,
    )
    user_ids = [0, 1]
    gt = {0: {2}, 1: {4}}
    excl = {0: {0}, 1: {1}}
    item_emb = np.eye(6, dtype=np.float32)
    novelty = np.ones(6, dtype=np.float32) * 2.5

    res, per_u = evaluate_score_matrix(
        scores,
        user_ids,
        gt,
        excl,
        ks=(1, 5),
        primary_k=5,
        item_embeddings=item_emb,
        item_novelty=novelty,
    )
    assert abs(res["HR@1"] - 0.5) < 1e-6
    assert abs(res["HR@5"] - 1.0) < 1e-6
    expected_ndcg = 0.5 * (1.0 / np.log2(3.0) + 1.0)
    assert abs(res["NDCG@5"] - expected_ndcg) < 1e-6
    assert abs(res["MRR@5"] - 0.5 * (0.5 + 1.0)) < 1e-6
    # User 0: 4 negatives (items 1,3,4,5), item 2 beats 3 of them -> AUC = 0.75
    # User 1: 4 negatives (items 0,2,3,5), item 4 beats all 4 -> AUC = 1.0
    assert abs(res["AUC"] - 0.875) < 1e-6
    assert abs(res["Novelty@5"] - 2.5) < 1e-6
    assert abs(res["ILD@5"] - 1.0) < 1e-6  # vector trực giao -> cosine=0 -> dist=1
    assert len(per_u) == 2

    # Kiểm tra Wilcoxon significance
    a = {i: v for i, v in enumerate([0.8, 0.9, 0.7, 0.85, 0.95, 0.88, 0.91, 0.77])}
    b = {i: v for i, v in enumerate([0.2, 0.3, 0.1, 0.25, 0.35, 0.28, 0.31, 0.17])}
    sig = wilcoxon_significance(a, b)
    assert sig["mean_diff"] > 0.5 and sig["p_value"] < 0.05
    print("[PASS] Metrics exactness, history masking & Wilcoxon test")


def test_real_dataset_and_cpu_models() -> None:
    """Chạy kiểm thử tích hợp end-to-end các mô hình CPU trên bộ dữ liệu Unica thật."""
    seed_everything(42)
    bundle = load_dataset_bundle(REPO_ROOT)
    assert bundle.n_items == 2084
    assert len(bundle.train_main) == 6889
    assert len(bundle.val_warm) == 516
    assert len(bundle.test_warm) == 516
    assert len(bundle.test_user_cold) == 739
    assert len(bundle.test_item_cold) == 176

    # Kiểm tra Zero-Leakage trên Item Cold-Start
    cold_items = set(bundle.test_item_cold["course_id"])
    train_cold_items = set(bundle.train_for_item_cold["course_id"])
    assert len(cold_items & train_cold_items) == 0, "Rò rỉ Item Cold-Start!"

    train_m = bundle.map_interactions(bundle.train_main)
    val_gt = bundle.build_ground_truth(bundle.val_warm)
    val_excl = bundle.build_history_dict(bundle.train_main)
    val_users = sorted(val_gt.keys())[:60]
    val_gt_sub = {u: val_gt[u] for u in val_users}

    tfidf_mat, _ = build_tfidf_matrix(bundle.courses, stopwords=bundle.stopwords)
    assert tfidf_mat.shape[0] == bundle.n_items

    # Kiểm tra mở rộng Semantic KG trên ma trận giả lập rút gọn
    rng = np.random.default_rng(42)
    toy_emb = rng.standard_normal((bundle.n_items, 16)).astype(np.float32)
    aug_kg = augment_kg_with_semantic_edges(bundle.kg_triples, bundle.idx2item, toy_emb, top_k=3, min_sim=0.5)
    assert len(aug_kg) >= len(bundle.kg_triples)

    item_nov = compute_item_novelty(train_m["i_idx"].to_numpy(), bundle.n_items)

    pop = PopularityRecommender(bundle.n_items).fit(train_m)
    uknn = UserKNNRecommender(bundle.n_users, bundle.n_items, k_neighbors=20).fit(train_m)
    iknn = ItemKNNRecommender(bundle.n_users, bundle.n_items, k_neighbors=20).fit(train_m)
    ebb = EbbinghausClusterCFRecommender(
        bundle.courses, bundle.n_users, bundle.n_items, n_clusters=8, k_neighbors=15
    ).fit(train_m)
    cbf = ContentBasedRecommender(tfidf_mat, bundle.n_users, name="TF-IDF-CBF", use_ebbinghaus=True).fit(train_m)
    hyb_a = AdaptiveHybridRecommender(
        iknn, cbf, bundle.n_users, bundle.n_items, alpha_max=0.6, lam_u=3.0, lam_i=1.0
    ).fit(train_m)
    hyb_2 = TwoStageHybridRecommender(cbf, iknn, top_m=100, stage2_weight=0.6).fit(train_m)

    # Kiểm tra Adaptive-Hybrid 2 chiều: khóa có 0 tương tác trong train phải có alpha = 0.0
    zero_items = np.where(hyb_a.item_hist_len_ == 0)[0]
    assert len(zero_items) > 0
    alpha_mat = hyb_a.compute_alpha_matrix(val_users)
    assert np.allclose(alpha_mat[:, zero_items], 0.0), "Khóa lạnh phải nhận alpha=0 trong Adaptive-Hybrid 2 chiều!"

    for model in [pop, uknn, iknn, ebb, cbf, hyb_a, hyb_2]:
        scores = model.score_users(val_users)
        assert scores.shape == (len(val_users), bundle.n_items), f"Sai shape ở {model.name}"
        assert np.isfinite(scores).all(), f"Có NaN/Inf ở {model.name}"
        metrics, _ = evaluate_score_matrix(
            scores, val_users, val_gt_sub, val_excl, ks=(5, 10), primary_k=10, item_novelty=item_nov
        )
        print(
            f"  [SMOKE] {model.name:<22} | HR@10={metrics['HR@10']:.4f} | "
            f"NDCG@10={metrics['NDCG@10']:.4f} | AUC={metrics['AUC']:.4f}"
        )

    # Kiểm tra fuse_precomputed / rerank_precomputed khớp score_users
    s_iknn = iknn.score_users(val_users)
    s_cbf = cbf.score_users(val_users)
    assert np.allclose(hyb_a.fuse_precomputed(val_users, s_iknn, s_cbf), hyb_a.score_users(val_users), atol=1e-6)
    assert np.allclose(hyb_2.rerank_precomputed(s_cbf, s_iknn), hyb_2.score_users(val_users), atol=1e-6)

    # Kiểm tra query scoring cho Demo
    q_scores = cbf.score_query_embedding(tfidf_mat[0].toarray().ravel())
    assert q_scores.shape == (bundle.n_items,) and int(np.argmax(q_scores)) == 0
    print("[PASS] End-to-end CPU models smoke test on real Unica data")


def test_pytorch_models_if_available() -> None:
    """Nếu máy có PyTorch, chạy kiểm thử 2 epoch + kiểm chứng tương đương toán học của KGCN-UP."""
    try:
        import torch
    except ImportError:
        print("[SKIP] PyTorch chưa cài ở môi trường local (sẽ chạy trên Kaggle GPU)")
        return

    from src.models.collaborative.lightgcn import LightGCNRecommender
    from src.models.collaborative.matrix_factorization import BPRMFRecommender
    from src.models.collaborative.ncf import NCFRecommender
    from src.models.graph_based.kgcn_up import KGCNUPRecommender, SemanticKGCNUPRecommender

    seed_everything(42)
    rng = np.random.default_rng(42)
    n_u, n_i = 25, 40
    train_df = pd.DataFrame(
        {
            "u_idx": rng.integers(0, n_u, size=120),
            "i_idx": rng.integers(0, n_i, size=120),
            "review_dt": pd.date_range("2025-01-01", periods=120, freq="D").astype(str),
            "sentiment_weight": rng.uniform(0.7, 1.2, size=120).astype(np.float32),
        }
    ).drop_duplicates(subset=["u_idx", "i_idx"])

    item2idx = {f"c{i}": i for i in range(n_i)}
    kg_rows = []
    for i in range(n_i):
        kg_rows.append((f"c{i}", "belongs_to", f"cat:{i % 5}"))
        kg_rows.append((f"c{i}", "taught_by", f"teacher:{i % 10}"))
        kg_rows.append((f"c{i}", "has_keyword", f"kw:{i % 8}"))
    kg_df = pd.DataFrame(kg_rows, columns=["head", "relation", "tail"])
    sem_emb = rng.standard_normal((n_i, 16)).astype(np.float32)

    for model in [
        BPRMFRecommender(n_u, n_i, emb_dim=16, epochs=2, batch_size=32, device="cpu"),
        NCFRecommender(n_u, n_i, gmf_dim=16, mlp_dim=16, epochs=2, batch_size=32, device="cpu"),
        LightGCNRecommender(n_u, n_i, emb_dim=16, n_layers=2, epochs=2, batch_size=32, device="cpu"),
    ]:
        model.fit(train_df)
        s = model.score_users([0, 1, 2])
        assert s.shape == (3, n_i) and np.isfinite(s).all()

    # Kiểm chứng tương đương toán học 100% giữa forward_pairs (tree) và score_user_chunk (full-graph)
    # Kiểm tra cả bản đầy đủ (Module 1 + Module 2) lẫn bản KGCN-UP1 (use_user_prop=False)
    for hops in (1, 2, 3):
        for use_up in (True, False):
            kgcn = KGCNUPRecommender(
                kg_df, item2idx, n_u, emb_dim=16, n_hops=hops, n_neighbors=4,
                user_triple_size=8, use_user_prop=use_up, epochs=2, device="cpu",
            )
            kgcn.fit(train_df)
            s_chunk = kgcn.score_users([0, 1])
            with torch.no_grad():
                u_t = torch.tensor([0] * n_i + [1] * n_i, dtype=torch.long)
                i_t = torch.tensor(list(range(n_i)) * 2, dtype=torch.long)
                s_pairs = kgcn.model_.forward_pairs(u_t, i_t).numpy().reshape(2, n_i)
            max_diff = float(np.max(np.abs(s_chunk - s_pairs)))
            assert max_diff < 1e-5, f"Lệch KGCN-UP hops={hops}, use_up={use_up}: max_diff={max_diff}"

    skgcn = SemanticKGCNUPRecommender(
        kg_df, item2idx, n_u, course_embeddings=sem_emb, emb_dim=16, n_hops=2, n_neighbors=4,
        user_triple_size=8, epochs=2, device="cpu",
    ).fit(train_df)
    s_chunk = skgcn.score_users([0, 1])
    with torch.no_grad():
        u_t = torch.tensor([0] * n_i + [1] * n_i, dtype=torch.long)
        i_t = torch.tensor(list(range(n_i)) * 2, dtype=torch.long)
        s_pairs = skgcn.model_.forward_pairs(u_t, i_t).numpy().reshape(2, n_i)
    assert float(np.max(np.abs(s_chunk - s_pairs))) < 1e-5
    print("[PASS] PyTorch models & 2-module KGCN-UP / S-KGCN-UP+ exact equivalence verified")


if __name__ == "__main__":
    test_syntax_all_src_modules()
    test_ebbinghaus_decay()
    test_metrics_exactness_and_masking()
    test_real_dataset_and_cpu_models()
    test_pytorch_models_if_available()
    print("\nALL TESTS PASSED!")
