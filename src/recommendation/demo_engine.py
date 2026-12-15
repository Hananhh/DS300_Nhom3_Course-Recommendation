"""Engine nạp nhanh toàn bộ 14 mô hình, giải thích khuyến nghị qua KG/BGE-M3 và tìm kiếm tiếng Việt tự do."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src.features.text_features import build_tfidf_matrix
from src.models.base import BaseRecommender
from src.models.baselines import PopularityRecommender
from src.models.collaborative.ebbinghaus_cf import EbbinghausClusterCFRecommender
from src.models.collaborative.knn import ItemKNNRecommender, UserKNNRecommender
from src.models.collaborative.lightgcn import LightGCNRecommender
from src.models.collaborative.matrix_factorization import BPRMFRecommender
from src.models.collaborative.ncf import NCFRecommender
from src.models.content_based.cbf import ContentBasedRecommender
from src.models.graph_based.kgcn_up import KGCNUPRecommender, SemanticKGCNUPRecommender
from src.models.hybrid import AdaptiveHybridRecommender, TwoStageHybridRecommender, normalize_row_scores
from src.utils import DatasetBundle, load_dataset_bundle, seed_everything


def _clean_query_vn(text: str) -> str:
    """Làm sạch nhẹ và tách từ tiếng Việt bằng pyvi cho truy vấn TF-IDF."""
    cleaned = re.sub(r"[^\w\s]", " ", str(text).lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    try:
        from pyvi import ViTokenizer

        return ViTokenizer.tokenize(cleaned)
    except ImportError:
        return cleaned


class UnicaDemoEngine:
    """Tải dữ liệu sạch, checkpoint từ Kaggle và cung cấp API suy luận tức thì cho Streamlit Demo."""

    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root)
        self.artifacts_dir = self.repo_root / "artifacts"
        self.configs_dir = self.repo_root / "experiments" / "configs"
        self.results_dir = self.repo_root / "experiments" / "results"
        self.figures_dir = self.repo_root / "reports" / "figures"

        seed_everything(42)
        self.bundle: DatasetBundle = load_dataset_bundle(self.repo_root)
        self.train_m: pd.DataFrame = self.bundle.map_interactions(self.bundle.train_main)

        # Nạp trọng số cảm xúc train_main nếu đã cache
        sent_path = self.artifacts_dir / "sent_train_main.npy"
        if sent_path.exists():
            sw = np.load(sent_path).astype(np.float32)
            if len(sw) == len(self.train_m):
                self.train_m["sentiment_weight"] = sw

        # Cấu hình siêu tham số từ Notebook 02 & Notebook 03
        self.tuned_cfg: Dict[str, Any] = self._load_json(self.configs_dir / "tuned_hparams.json")
        self.demo_cfg: Dict[str, Any] = self._load_json(self.artifacts_dir / "demo_config.json")

        # Lịch sử học & tập ẩn (để đối chiếu minh họa trong Tab Đấu trường)
        self.train_history: Dict[int, Set[int]] = self.bundle.build_history_dict(self.bundle.train_main)
        self.val_gt: Dict[int, Set[int]] = self.bundle.build_ground_truth(self.bundle.val_warm)
        self.test_warm_gt: Dict[int, Set[int]] = self.bundle.build_ground_truth(self.bundle.test_warm)
        self.test_ucold_gt: Dict[int, Set[int]] = self.bundle.build_ground_truth(self.bundle.test_user_cold)

        # Từ khóa KG theo từng khóa học phục vụ giải thích (Explainable RecSys)
        self.course_keywords: Dict[int, Set[str]] = self._build_course_keywords()

        # Trích xuất / nạp đặc trưng nội dung
        self.tfidf_mat, self.tfidf_vec = build_tfidf_matrix(
            self.bundle.courses, text_col="text_segmented", stopwords=self.bundle.stopwords
        )
        self.emb_bge: Optional[np.ndarray] = self._load_npy("emb_bge_m3_full.npy")
        self.emb_vn: Optional[np.ndarray] = self._load_npy("emb_vn_biencoder.npy")
        self.emb_bge_norm: Optional[np.ndarray] = (
            normalize(self.emb_bge, norm="l2", axis=1) if self.emb_bge is not None else None
        )

        # Tập hợp các mô hình sẵn sàng suy luận
        self.models: Dict[str, BaseRecommender] = {}
        self.checkpoint_status: Dict[str, bool] = {}
        self._init_cpu_models()
        self._load_kaggle_checkpoints()
        self._init_hybrid_models()

    def _load_json(self, path: Path) -> Dict[str, Any]:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def _load_npy(self, filename: str) -> Optional[np.ndarray]:
        p = self.artifacts_dir / filename
        if p.exists():
            arr = np.load(p).astype(np.float32)
            if arr.shape[0] == self.bundle.n_items:
                return arr
        return None

    def _build_course_keywords(self) -> Dict[int, Set[str]]:
        kw_map: Dict[int, Set[str]] = {}
        kg = self.bundle.kg_triples
        sub = kg[kg["relation"] == "has_keyword"]
        for h, t in zip(sub["head"].astype(str), sub["tail"].astype(str)):
            idx = self.bundle.item2idx.get(h)
            if idx is not None:
                kw = t.replace("kw:", "").replace("_", " ")
                kw_map.setdefault(idx, set()).add(kw)
        return kw_map

    def _init_cpu_models(self) -> None:
        uk = self.tuned_cfg.get("user_knn", {"k_neighbors": 50, "use_idf": True})
        ik = self.tuned_cfg.get("item_knn", {"k_neighbors": 50, "shrink": 0.0})
        eb = self.tuned_cfg.get(
            "ebbinghaus_cluster_cf",
            {"n_clusters": 10, "alpha": 0.8, "beta": 0.1, "gamma": 0.1, "k_neighbors": 30},
        )

        cpu_specs: List[BaseRecommender] = [
            PopularityRecommender(self.bundle.n_items),
            UserKNNRecommender(
                self.bundle.n_users,
                self.bundle.n_items,
                k_neighbors=int(uk.get("k_neighbors", 50)),
                use_idf=bool(uk.get("use_idf", True)),
            ),
            ItemKNNRecommender(
                self.bundle.n_users,
                self.bundle.n_items,
                k_neighbors=int(ik.get("k_neighbors", 50)),
                shrink=float(ik.get("shrink", 0.0)),
            ),
            EbbinghausClusterCFRecommender(
                self.bundle.courses,
                self.bundle.n_users,
                self.bundle.n_items,
                n_clusters=int(eb.get("n_clusters", 10)),
                k_neighbors=int(eb.get("k_neighbors", 30)),
                alpha=float(eb.get("alpha", 0.8)),
                beta=float(eb.get("beta", 0.1)),
                gamma=float(eb.get("gamma", 0.1)),
                course_embeddings=self.emb_bge,
                seed=42,
            ),
            ContentBasedRecommender(self.tfidf_mat, self.bundle.n_users, name="TF-IDF-CBF", use_ebbinghaus=True),
        ]
        if self.emb_vn is not None:
            cpu_specs.append(
                ContentBasedRecommender(self.emb_vn, self.bundle.n_users, name="VN-BiEncoder-CBF", use_ebbinghaus=True)
            )
        if self.emb_bge is not None:
            cpu_specs.append(
                ContentBasedRecommender(
                    self.emb_bge,
                    self.bundle.n_users,
                    name="BGE-M3-CBF",
                    use_ebbinghaus=True,
                    use_sentiment=True,
                )
            )

        for model in cpu_specs:
            model.fit(self.train_m)
            self.models[model.name] = model
            self.checkpoint_status[model.name] = True

    def _restore_kgcn_checkpoint(self, ckpt_path: Path, is_semantic: bool) -> Optional[KGCNUPRecommender]:
        if not ckpt_path.exists():
            return None
        try:
            import torch
        except ImportError:
            return None

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hp = ckpt["hparams"]
        cls = SemanticKGCNUPRecommender if is_semantic else KGCNUPRecommender
        kwargs: Dict[str, Any] = {
            "kg_df": self.bundle.kg_triples.iloc[:0],
            "item2idx": self.bundle.item2idx,
            "n_users": int(hp["n_users"]),
            "emb_dim": int(hp["emb_dim"]),
            "n_hops": int(hp["n_hops"]),
            "n_neighbors": int(hp["n_neighbors"]),
            "user_triple_size": int(hp.get("user_triple_size", 32)),
            "use_user_prop": bool(hp.get("use_user_prop", True)),
            "device": "cpu",
            "name": "S-KGCN-UP+" if is_semantic else "KGCN-UP",
        }
        if is_semantic:
            if self.emb_bge is None:
                return None
            kwargs["course_embeddings"] = self.emb_bge
            kwargs["use_semantic_init"] = True

        model = cls(**kwargs)
        model.entity2idx_ = ckpt["entity2idx"]
        model.rel2idx_ = ckpt["rel2idx"]
        model.adj_entity_ = ckpt["adj_entity"]
        model.adj_relation_ = ckpt["adj_relation"]
        model.adj_mask_ = ckpt["adj_mask"]
        model.user_seed_items_ = ckpt.get("user_seed_items", np.zeros((model.n_users, 1), dtype=np.int64))
        model.user_seed_mask_ = ckpt.get("user_seed_mask", np.zeros((model.n_users, 1), dtype=bool))
        model.user_prop_tails_ = ckpt.get("user_prop_tails", np.zeros((model.n_users, 1), dtype=np.int64))
        model.user_prop_rels_ = ckpt.get("user_prop_rels", np.zeros((model.n_users, 1), dtype=np.int64))
        model.user_prop_mask_ = ckpt.get("user_prop_mask", np.zeros((model.n_users, 1), dtype=bool))

        net = model._build_torch_module(len(model.entity2idx_), len(model.rel2idx_))
        net.load_state_dict(ckpt["state_dict"], strict=True)
        net.eval()
        model.model_ = net
        model.device_ = torch.device("cpu")
        return model

    def _load_kaggle_checkpoints(self) -> None:
        # 1. S-KGCN-UP+ & KGCN-UP
        for fname, mname, is_sem in [
            ("s_kgcn_up_checkpoint.pt", "S-KGCN-UP+", True),
            ("kgcn_up_checkpoint.pt", "KGCN-UP", False),
        ]:
            restored = self._restore_kgcn_checkpoint(self.artifacts_dir / fname, is_semantic=is_sem)
            self.checkpoint_status[mname] = restored is not None
            if restored is not None:
                self.models[mname] = restored

        # 2. BPR-MF
        bpr_p = self.artifacts_dir / "bpr_mf_weights.npz"
        self.checkpoint_status["BPR-MF"] = bpr_p.exists()
        if bpr_p.exists():
            d = np.load(bpr_p)
            m = BPRMFRecommender(self.bundle.n_users, self.bundle.n_items, emb_dim=d["user_emb"].shape[1])
            m.user_emb_ = d["user_emb"].astype(np.float32)
            m.item_emb_ = d["item_emb"].astype(np.float32)
            m.item_bias_ = d["item_bias"].astype(np.float32)
            self.models["BPR-MF"] = m

        # 3. LightGCN
        lg_p = self.artifacts_dir / "lightgcn_weights.npz"
        self.checkpoint_status["LightGCN"] = lg_p.exists()
        if lg_p.exists():
            d = np.load(lg_p)
            m = LightGCNRecommender(self.bundle.n_users, self.bundle.n_items, emb_dim=d["final_u_emb"].shape[1])
            m.final_u_emb_ = d["final_u_emb"].astype(np.float32)
            m.final_i_emb_ = d["final_i_emb"].astype(np.float32)
            self.models["LightGCN"] = m

        # 4. NCF
        ncf_p = self.artifacts_dir / "ncf_checkpoint.pt"
        self.checkpoint_status["NCF"] = False
        if ncf_p.exists():
            try:
                import torch

                ckpt = torch.load(ncf_p, map_location="cpu", weights_only=False)
                hp = ckpt["hparams"]
                m = NCFRecommender(
                    n_users=int(hp["n_users"]),
                    n_items=int(hp["n_items"]),
                    gmf_dim=int(hp["gmf_dim"]),
                    mlp_dim=int(hp["mlp_dim"]),
                    mlp_layers=tuple(hp["mlp_layers"]),
                    dropout=float(hp["dropout"]),
                    device="cpu",
                )
                m.dev_ = torch.device("cpu")
                m.model_ = m._build_net()
                m.model_.load_state_dict(ckpt["state_dict"], strict=True)
                m.model_.eval()
                self.models["NCF"] = m
                self.checkpoint_status["NCF"] = True
            except Exception:
                pass

    def _init_hybrid_models(self) -> None:
        cbf = self.models.get("BGE-M3-CBF") or self.models["TF-IDF-CBF"]
        graph_or_cf = self.models.get("S-KGCN-UP+") or self.models["Ebbinghaus-Cluster-CF"]
        self.hybrid_uses_skgcn: bool = "S-KGCN-UP+" in self.models

        ah_cfg = self.demo_cfg.get("adaptive_hybrid", {"alpha_max": 0.65, "lam_u": 3.0, "lam_i": 1.0})
        ts_cfg = self.demo_cfg.get("two_stage_hybrid", {"top_m": 50, "stage2_weight": 0.2})

        hyb_a = AdaptiveHybridRecommender(
            graph_or_cf,
            cbf,
            self.bundle.n_users,
            self.bundle.n_items,
            alpha_max=float(ah_cfg.get("alpha_max", 0.65)),
            lam_u=float(ah_cfg.get("lam_u", ah_cfg.get("lam", 3.0))),
            lam_i=float(ah_cfg.get("lam_i", 1.0)),
            fit_submodels=False,
        ).fit(self.train_m)
        hyb_2 = TwoStageHybridRecommender(
            cbf,
            graph_or_cf,
            top_m=int(ts_cfg.get("top_m", 50)),
            stage2_weight=float(ts_cfg.get("stage2_weight", 0.2)),
            fit_submodels=False,
        ).fit(self.train_m)
        self.models["Adaptive-Hybrid"] = hyb_a
        self.models["Two-Stage-Hybrid"] = hyb_2

    @property
    def available_models(self) -> List[str]:
        preferred = [
            "Adaptive-Hybrid",
            "Two-Stage-Hybrid",
            "BGE-M3-CBF",
            "TF-IDF-CBF",
            "VN-BiEncoder-CBF",
            "S-KGCN-UP+",
            "KGCN-UP",
            "Ebbinghaus-Cluster-CF",
            "Item-KNN",
            "User-KNN",
            "LightGCN",
            "BPR-MF",
            "NCF",
            "Popularity",
        ]
        return [m for m in preferred if m in self.models]

    def get_sample_users(self, group: str = "warm", limit: int = 80) -> List[Tuple[int, str, int]]:
        """Trả về danh sách (u_idx, user_id, n_train_courses) cho nhóm Warm hoặc User Cold-Start."""
        if group == "warm":
            u_list = sorted(self.test_warm_gt.keys(), key=lambda u: -len(self.train_history.get(u, set())))
        else:
            u_list = sorted(self.test_ucold_gt.keys())
        return [(u, self.bundle.idx2user[u], len(self.train_history.get(u, set()))) for u in u_list[:limit]]

    def explain_recommendation(
        self,
        history_items: Sequence[int],
        cand_idx: int,
        user_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Sinh lời giải thích trực quan dựa trên KG (giảng viên, danh mục, từ khóa) và độ tương đồng BGE-M3."""
        courses = self.bundle.courses
        c_row = courses.iloc[cand_idx]
        reasons: List[str] = []

        best_hist_idx = None
        best_sim = -1.0
        if history_items and self.emb_bge_norm is not None:
            h_arr = np.asarray(list(history_items), dtype=np.int64)
            sims = self.emb_bge_norm[h_arr] @ self.emb_bge_norm[cand_idx]
            pos = int(np.argmax(sims))
            best_hist_idx = int(h_arr[pos])
            best_sim = float(sims[pos])
            anchor_title = str(courses.iloc[best_hist_idx]["title"])[:55]
            reasons.append(f"Tương đồng ngữ nghĩa BGE-M3 ({best_sim:.2f}) với \"{anchor_title}\"")

        # Kiểm tra liên kết trực tiếp trong Knowledge Graph
        if history_items:
            hist_df = courses.iloc[list(history_items)]
            if str(c_row["teacher"]) in set(hist_df["teacher"].astype(str)):
                reasons.append(f"Cùng giảng viên: {c_row['teacher']}")
            if str(c_row["primary_category"]) in set(hist_df["primary_category"].astype(str)):
                reasons.append(f"Cùng danh mục: {c_row['primary_category']}")

            cand_kws = self.course_keywords.get(cand_idx, set())
            hist_kws: Set[str] = set()
            for hi in history_items:
                hist_kws.update(self.course_keywords.get(int(hi), set()))
            shared_kws = sorted(cand_kws & hist_kws)[:3]
            if shared_kws:
                reasons.append("Từ khóa KG chung: " + ", ".join(shared_kws))

        alpha_val = None
        hyb = self.models.get("Adaptive-Hybrid")
        if user_idx is not None and isinstance(hyb, AdaptiveHybridRecommender):
            alpha_val = float(hyb.compute_alpha_matrix([user_idx])[0, cand_idx])

        return {
            "reasons": reasons or ["Khóa học nổi bật phù hợp xu hướng chung của cộng đồng Unica"],
            "semantic_sim": best_sim if best_sim >= 0 else None,
            "alpha_graph_weight": alpha_val,
        }

    def recommend_for_user(
        self,
        user_idx: int,
        model_name: str = "Adaptive-Hybrid",
        top_k: int = 10,
        exclude_train: bool = True,
    ) -> pd.DataFrame:
        """Trả về DataFrame Top-K khóa học gợi ý cho user_idx kèm điểm số & giải thích."""
        model = self.models[model_name]
        scores = model.score_users([user_idx])[0].astype(np.float64, copy=True)
        hist = self.train_history.get(user_idx, set())
        if exclude_train and hist:
            scores[list(hist)] = -np.inf

        k_eff = min(top_k, self.bundle.n_items)
        top_idx = np.argpartition(-scores, k_eff - 1)[:k_eff]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        hidden_gt = self.test_warm_gt.get(user_idx, set()) | self.test_ucold_gt.get(user_idx, set())
        rows = []
        for rank, i_idx in enumerate(top_idx, 1):
            if not np.isfinite(scores[i_idx]):
                continue
            r = self.bundle.courses.iloc[int(i_idx)]
            exp = self.explain_recommendation(list(hist), int(i_idx), user_idx=user_idx)
            rows.append(
                {
                    "rank": rank,
                    "i_idx": int(i_idx),
                    "course_id": str(r["course_id"]),
                    "title": str(r["title"]),
                    "teacher": str(r["teacher"]),
                    "category": str(r["primary_category"]),
                    "price_vnd": float(r["price_vnd"]) if pd.notna(r["price_vnd"]) else 0.0,
                    "duration_hours": float(r["duration_hours"]) if pd.notna(r["duration_hours"]) else 0.0,
                    "rating": float(r["rating_num"]) if pd.notna(r["rating_num"]) else 0.0,
                    "url": str(r["url"]) if pd.notna(r["url"]) else "",
                    "score": float(scores[i_idx]),
                    "alpha_graph": exp["alpha_graph_weight"],
                    "reasons": " • ".join(exp["reasons"]),
                    "is_hidden_gt": int(i_idx) in hidden_gt,
                }
            )
        return pd.DataFrame(rows)

    def recommend_from_custom_courses(
        self,
        selected_indices: Sequence[int],
        top_k: int = 10,
    ) -> pd.DataFrame:
        """Gợi ý ngay lập tức cho người học giả lập vừa chọn 1-5 khóa yêu thích (BGE-M3 / TF-IDF)."""
        sel = [int(i) for i in selected_indices if 0 <= int(i) < self.bundle.n_items]
        if not sel:
            return pd.DataFrame()

        if self.emb_bge_norm is not None:
            profile = self.emb_bge_norm[sel].mean(axis=0, keepdims=True)
            profile = normalize(profile, norm="l2", axis=1)
            scores = (profile @ self.emb_bge_norm.T).ravel().astype(np.float64)
        else:
            profile = np.asarray(self.tfidf_mat[sel].mean(axis=0), dtype=np.float32)
            profile = normalize(profile, norm="l2", axis=1)
            scores = np.asarray(profile @ self.tfidf_mat.T, dtype=np.float64).ravel()

        scores[sel] = -np.inf
        k_eff = min(top_k, self.bundle.n_items - len(sel))
        top_idx = np.argpartition(-scores, k_eff - 1)[:k_eff]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        rows = []
        for rank, i_idx in enumerate(top_idx, 1):
            r = self.bundle.courses.iloc[int(i_idx)]
            exp = self.explain_recommendation(sel, int(i_idx), user_idx=None)
            rows.append(
                {
                    "rank": rank,
                    "i_idx": int(i_idx),
                    "title": str(r["title"]),
                    "teacher": str(r["teacher"]),
                    "category": str(r["primary_category"]),
                    "price_vnd": float(r["price_vnd"]) if pd.notna(r["price_vnd"]) else 0.0,
                    "duration_hours": float(r["duration_hours"]) if pd.notna(r["duration_hours"]) else 0.0,
                    "rating": float(r["rating_num"]) if pd.notna(r["rating_num"]) else 0.0,
                    "url": str(r["url"]) if pd.notna(r["url"]) else "",
                    "score": float(scores[i_idx]),
                    "reasons": " • ".join(exp["reasons"]),
                }
            )
        return pd.DataFrame(rows)

    def search_by_query(
        self,
        query_text: str,
        top_k: int = 10,
        category: Optional[str] = None,
        max_price_vnd: Optional[float] = None,
        max_duration_hours: Optional[float] = None,
    ) -> pd.DataFrame:
        """Tìm kiếm khóa học theo câu nhu cầu tiếng Việt: TF-IDF (pyvi) + mở rộng ngữ nghĩa BGE-M3 (<20ms CPU)."""
        q_seg = _clean_query_vn(query_text)
        if not q_seg:
            return pd.DataFrame()

        q_vec = self.tfidf_vec.transform([q_seg]).astype(np.float32)
        s_lex = (q_vec @ self.tfidf_mat.T).toarray().ravel().astype(np.float32)

        # Mở rộng ngữ nghĩa BGE-M3 (Pseudo-Relevance Feedback từ Top-3 khóa khớp từ khóa nhất)
        if self.emb_bge_norm is not None and float(s_lex.max()) > 1e-4:
            top_seeds = np.argpartition(-s_lex, 2)[:3]
            seed_w = np.clip(s_lex[top_seeds], 1e-4, None)
            seed_w = seed_w / seed_w.sum()
            q_sem = (seed_w[:, None] * self.emb_bge_norm[top_seeds]).sum(axis=0, keepdims=True)
            q_sem = normalize(q_sem, norm="l2", axis=1)
            s_sem = (q_sem @ self.emb_bge_norm.T).ravel().astype(np.float32)
            scores = (
                0.55 * normalize_row_scores(s_lex[None, :])[0]
                + 0.45 * normalize_row_scores(s_sem[None, :])[0]
            )
        else:
            scores = s_lex.copy()

        df_c = self.bundle.courses
        mask = np.ones(self.bundle.n_items, dtype=bool)
        if category and category != "Tất cả":
            mask &= df_c["primary_category"].astype(str).to_numpy() == category
        if max_price_vnd is not None and max_price_vnd > 0:
            prices = df_c["price_vnd"].fillna(0.0).to_numpy()
            mask &= prices <= max_price_vnd
        if max_duration_hours is not None and max_duration_hours > 0:
            durs = df_c["duration_hours"].fillna(0.0).to_numpy()
            mask &= durs <= max_duration_hours

        scores_masked = np.where(mask, scores, -np.inf)
        valid_count = int(mask.sum())
        if valid_count == 0:
            return pd.DataFrame()

        k_eff = min(top_k, valid_count)
        top_idx = np.argpartition(-scores_masked, k_eff - 1)[:k_eff]
        top_idx = top_idx[np.argsort(-scores_masked[top_idx])]

        rows = []
        for rank, i_idx in enumerate(top_idx, 1):
            if not np.isfinite(scores_masked[i_idx]):
                continue
            r = df_c.iloc[int(i_idx)]
            rows.append(
                {
                    "rank": rank,
                    "i_idx": int(i_idx),
                    "title": str(r["title"]),
                    "teacher": str(r["teacher"]),
                    "category": str(r["primary_category"]),
                    "price_vnd": float(r["price_vnd"]) if pd.notna(r["price_vnd"]) else 0.0,
                    "duration_hours": float(r["duration_hours"]) if pd.notna(r["duration_hours"]) else 0.0,
                    "rating": float(r["rating_num"]) if pd.notna(r["rating_num"]) else 0.0,
                    "url": str(r["url"]) if pd.notna(r["url"]) else "",
                    "score": float(scores_masked[i_idx]),
                    "lex_score": float(s_lex[i_idx]),
                    "short_desc": str(r["short_description"])[:180] if pd.notna(r["short_description"]) else "",
                }
            )
        return pd.DataFrame(rows)
