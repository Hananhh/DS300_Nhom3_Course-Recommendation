"""KGCN-UP đầy đủ (Hua, Yang & Ji, Scientific Reports Q1, 08/2025) và phiên bản cải tiến S-KGCN-UP+.

Kiến trúc bám sát bài báo gốc (Fig. 3, Eqs. 1-21):
1. Module 1 – User Preference Propagation (Eqs. 1-11):
   Lan truyền sở thích người học từ các khóa đã học (epsilon_u^0) dọc theo các bộ ba KG được nhóm theo quan hệ (S_r^l),
   tính trọng số chú ý đường dẫn zeta(t, r) = softmax(MLP(e_t || e_r)) và gộp thành vector đại diện người học e^u.
   (Bật/tắt qua `use_user_prop` để tái lập chính Ablation KGCN-UP1 trong Fig. 5 của bài báo).
2. Module 2 – Item Neighbor Enhancement (Eqs. 12-16):
   Lan truyền đa bước (H = 1..3 hops) trên lân cận KG của khóa học ứng viên với chú ý sở thích quan hệ w_{r_i}^u = e^u · R_i
   và hàm gộp cộng (sum aggregator).
3. Hàm mất mát kết hợp (Eqs. 18-21):
   L = L_CF + lambda_kge * L_KG + lambda_reg * L_reg (ràng buộc KGE bảo toàn cấu trúc đồ thị tri thức).

Cải tiến của nhóm trong S-KGCN-UP+:
- Khởi tạo/chiếu ngữ nghĩa BGE-M3 cho nút khóa học (tăng sức mạnh cho CẢ Module 1 lẫn Module 2 trên dữ liệu siêu thưa).
- Mở rộng đồ thị bằng cạnh ngữ nghĩa (similar_to) ở ngưỡng phân vị P99.83.
- Trọng số hóa mẫu dương bằng đường cong lãng quên Ebbinghaus và cảm xúc review PhoBERT (chỉ trên Train).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.models.base import BaseRecommender
from src.utils import ebbinghaus_decay


class KGCNUPRecommender(BaseRecommender):
    """Tái lập đầy đủ KGCN-UP (Scientific Reports 2025): Module 1 (User Prop) + Module 2 (Item GCN) + KGE Loss."""

    name = "KGCN-UP"

    def __init__(
        self,
        kg_df: pd.DataFrame,
        item2idx: Dict[str, int],
        n_users: int,
        emb_dim: int = 32,
        n_hops: int = 2,
        n_neighbors: int = 8,
        user_triple_size: int = 32,
        max_user_seeds: int = 8,
        use_user_prop: bool = True,
        lambda_kge: float = 1e-2,
        neg_ratio: int = 4,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        epochs: int = 50,
        batch_size: int = 256,
        patience: int = 6,
        eval_chunk_users: int = 32,
        seed: int = 42,
        device: str = "auto",
        name: Optional[str] = None,
    ):
        if name is not None:
            self.name = name
        self.kg_df = kg_df
        self.item2idx = item2idx
        self.n_users = n_users
        self.n_items = len(item2idx)
        self.emb_dim = emb_dim
        self.n_hops = n_hops
        self.n_neighbors = n_neighbors
        self.user_triple_size = user_triple_size
        self.max_user_seeds = max_user_seeds
        self.use_user_prop = use_user_prop
        self.lambda_kge = lambda_kge
        self.neg_ratio = neg_ratio
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.eval_chunk_users = eval_chunk_users
        self.seed = seed
        self.device = device

        self.entity2idx_: Dict[str, int] = {}
        self.rel2idx_: Dict[str, int] = {}
        self.adj_entity_: Optional[np.ndarray] = None
        self.adj_relation_: Optional[np.ndarray] = None
        self.adj_mask_: Optional[np.ndarray] = None
        self.kg_triples_arr_: Optional[np.ndarray] = None

        # Bảng phục vụ Module 1 (User Preference Propagation, xây từ train_df)
        self.user_seed_items_: Optional[np.ndarray] = None
        self.user_seed_mask_: Optional[np.ndarray] = None
        self.user_prop_tails_: Optional[np.ndarray] = None
        self.user_prop_rels_: Optional[np.ndarray] = None
        self.user_prop_mask_: Optional[np.ndarray] = None

        self.model_ = None
        self.device_ = None
        self.best_epoch_: int = epochs

    def _build_kg_structures(self) -> Dict[int, List[Tuple[int, int]]]:
        """Xây bảng láng giềng cố định (adj_entity, adj_relation, adj_mask) và danh sách bộ ba KGE."""
        entity2idx: Dict[str, int] = dict(self.item2idx)
        rel2idx: Dict[str, int] = {}

        def get_ent(e: str) -> int:
            if e not in entity2idx:
                entity2idx[e] = len(entity2idx)
            return entity2idx[e]

        def get_rel(r: str) -> int:
            if r not in rel2idx:
                rel2idx[r] = len(rel2idx)
            return rel2idx[r]

        adj_dict: Dict[int, List[Tuple[int, int]]] = {}
        triples_list: List[Tuple[int, int, int]] = []
        for h_raw, r_raw, t_raw in self.kg_df[["head", "relation", "tail"]].itertuples(index=False):
            h = get_ent(str(h_raw))
            t = get_ent(str(t_raw))
            r_str = str(r_raw)
            r_fwd = get_rel(r_str)
            adj_dict.setdefault(h, []).append((t, r_fwd))
            triples_list.append((h, r_fwd, t))

            r_rev_str = r_str if r_str == "similar_to" else f"rev_{r_str}"
            r_rev = get_rel(r_rev_str)
            adj_dict.setdefault(t, []).append((h, r_rev))

        if not rel2idx:
            rel2idx["self"] = 0

        n_entities = len(entity2idx)
        rng = np.random.default_rng(self.seed)
        adj_entity = np.zeros((n_entities, self.n_neighbors), dtype=np.int64)
        adj_relation = np.zeros((n_entities, self.n_neighbors), dtype=np.int64)
        adj_mask = np.zeros((n_entities, self.n_neighbors), dtype=bool)

        for e in range(n_entities):
            nbrs = adj_dict.get(e)
            if not nbrs:
                adj_entity[e, :] = e
                adj_relation[e, :] = 0
                adj_mask[e, :] = False
                continue

            unique_nbrs = list(dict.fromkeys(nbrs))
            m = len(unique_nbrs)
            if m >= self.n_neighbors:
                chosen_idx = rng.choice(m, size=self.n_neighbors, replace=False)
                for k_i, idx in enumerate(chosen_idx):
                    adj_entity[e, k_i] = unique_nbrs[int(idx)][0]
                    adj_relation[e, k_i] = unique_nbrs[int(idx)][1]
                    adj_mask[e, k_i] = True
            else:
                for k_i, (nb_e, nb_r) in enumerate(unique_nbrs):
                    adj_entity[e, k_i] = nb_e
                    adj_relation[e, k_i] = nb_r
                    adj_mask[e, k_i] = True
                adj_entity[e, m:] = e
                adj_relation[e, m:] = 0

        self.entity2idx_ = entity2idx
        self.rel2idx_ = rel2idx
        self.adj_entity_ = adj_entity
        self.adj_relation_ = adj_relation
        self.adj_mask_ = adj_mask
        self.kg_triples_arr_ = (
            np.asarray(triples_list, dtype=np.int64) if triples_list else np.zeros((0, 3), dtype=np.int64)
        )
        return adj_dict

    def _build_user_propagation_sets(
        self, train_df: pd.DataFrame, adj_dict: Dict[int, List[Tuple[int, int]]]
    ) -> None:
        """Xây tập hạt giống epsilon_u^0 và tập bộ ba lan truyền nhóm theo quan hệ S_r^1 cho từng user (Eqs. 1-5)."""
        rng = np.random.default_rng(self.seed + 17)
        # Ưu tiên giữ các khóa gần nhất nếu user có nhiều hơn max_user_seeds khóa
        if "review_dt" in train_df.columns:
            df_sorted = train_df.sort_values("review_dt", ascending=False)
        else:
            df_sorted = train_df

        user_items: Dict[int, List[int]] = {}
        for u, i in zip(df_sorted["u_idx"].to_numpy(dtype=np.int64), df_sorted["i_idx"].to_numpy(dtype=np.int64)):
            lst = user_items.setdefault(int(u), [])
            if int(i) not in lst:
                lst.append(int(i))

        seed_items = np.zeros((self.n_users, self.max_user_seeds), dtype=np.int64)
        seed_mask = np.zeros((self.n_users, self.max_user_seeds), dtype=bool)
        prop_tails = np.zeros((self.n_users, self.user_triple_size), dtype=np.int64)
        prop_rels = np.zeros((self.n_users, self.user_triple_size), dtype=np.int64)
        prop_mask = np.zeros((self.n_users, self.user_triple_size), dtype=bool)

        for u, items in user_items.items():
            if not (0 <= u < self.n_users):
                continue
            chosen_seeds = items[: self.max_user_seeds]
            seed_items[u, : len(chosen_seeds)] = chosen_seeds
            seed_mask[u, : len(chosen_seeds)] = True

            # Nhóm các bộ ba 1-hop theo từng loại quan hệ (Path Grouping, Eqs. 4-5) để không bị 1 quan hệ lấn át
            by_rel: Dict[int, List[int]] = {}
            for c_idx in chosen_seeds:
                for t_idx, r_idx in adj_dict.get(c_idx, []):
                    by_rel.setdefault(r_idx, []).append(t_idx)

            if not by_rel:
                continue

            # Lấy vòng tròn cân bằng giữa các loại quan hệ tới đủ user_triple_size
            rel_keys = sorted(by_rel.keys())
            for r in rel_keys:
                uniq_t = list(dict.fromkeys(by_rel[r]))
                rng.shuffle(uniq_t)
                by_rel[r] = uniq_t

            collected: List[Tuple[int, int]] = []
            ptr = {r: 0 for r in rel_keys}
            while len(collected) < self.user_triple_size:
                progressed = False
                for r in rel_keys:
                    if ptr[r] < len(by_rel[r]):
                        collected.append((by_rel[r][ptr[r]], r))
                        ptr[r] += 1
                        progressed = True
                        if len(collected) >= self.user_triple_size:
                            break
                if not progressed:
                    break

            for idx, (t_e, r_e) in enumerate(collected):
                prop_tails[u, idx] = t_e
                prop_rels[u, idx] = r_e
                prop_mask[u, idx] = True

        self.user_seed_items_ = seed_items
        self.user_seed_mask_ = seed_mask
        self.user_prop_tails_ = prop_tails
        self.user_prop_rels_ = prop_rels
        self.user_prop_mask_ = prop_mask

    def _build_torch_module(self, n_entities: int, n_relations: int):
        """Khởi tạo mạng PyTorch KGCN-UP (Module 1 + Module 2 + KGE)."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        adj_e = torch.as_tensor(self.adj_entity_, dtype=torch.long)
        adj_r = torch.as_tensor(self.adj_relation_, dtype=torch.long)
        adj_m = torch.as_tensor(self.adj_mask_, dtype=torch.bool)

        u_seeds = torch.as_tensor(self.user_seed_items_, dtype=torch.long)
        u_smask = torch.as_tensor(self.user_seed_mask_, dtype=torch.bool)
        u_ptails = torch.as_tensor(self.user_prop_tails_, dtype=torch.long)
        u_prels = torch.as_tensor(self.user_prop_rels_, dtype=torch.long)
        u_pmask = torch.as_tensor(self.user_prop_mask_, dtype=torch.bool)

        n_hops = self.n_hops
        n_neighbors = self.n_neighbors
        n_items = self.n_items
        use_user_prop = self.use_user_prop

        class _KGCNUPNet(nn.Module):
            def __init__(self, n_u: int, n_e: int, n_r: int, dim: int):
                super().__init__()
                self.n_e = n_e
                self.n_items = n_items
                self.dim = dim
                self.n_hops = n_hops
                self.n_neighbors = n_neighbors
                self.use_user_prop = use_user_prop

                self.u_emb = nn.Embedding(n_u, dim)
                self.e_emb = nn.Embedding(n_e, dim)
                self.r_emb = nn.Embedding(n_r, dim)
                nn.init.xavier_uniform_(self.u_emb.weight)
                nn.init.xavier_uniform_(self.e_emb.weight)
                nn.init.xavier_uniform_(self.r_emb.weight)

                # Module 1 (Eqs. 8-11): chú ý đường dẫn quan hệ zeta(o_n, r_n) = ReLU(W2(ReLU(W1(t||r))))
                self.path_attn = nn.Sequential(
                    nn.Linear(dim * 2, dim),
                    nn.ReLU(),
                    nn.Linear(dim, 1),
                )
                self.user_fuse = nn.Sequential(
                    nn.Linear(dim * 2, dim),
                    nn.LayerNorm(dim),
                )

                # Module 2 (Eqs. 15-16): tích chập lân cận khóa học đa bước
                self.agg_layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_hops)])

                self.register_buffer("adj_entity", adj_e)
                self.register_buffer("adj_relation", adj_r)
                self.register_buffer("adj_mask", adj_m)
                self.register_buffer("user_seed_items", u_seeds)
                self.register_buffer("user_seed_mask", u_smask)
                self.register_buffer("user_prop_tails", u_ptails)
                self.register_buffer("user_prop_rels", u_prels)
                self.register_buffer("user_prop_mask", u_pmask)

            def get_base_entity_emb(self, entity_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
                if entity_ids is None:
                    return self.e_emb.weight
                return self.e_emb(entity_ids)

            def compute_user_repr(self, u_idx: torch.Tensor) -> torch.Tensor:
                """Tính vector đại diện user e^u: nếu use_user_prop=True thì lan truyền qua KG (Eqs. 1-11)."""
                if not self.use_user_prop:
                    return self.u_emb(u_idx)

                # 0-hop: trung bình các khóa hạt giống epsilon_u^0 đã học
                seeds = self.user_seed_items[u_idx]  # (B, M)
                smask = self.user_seed_mask[u_idx]  # (B, M)
                seed_vecs = self.get_base_entity_emb(seeds)  # (B, M, D)
                s_weights = smask.float().unsqueeze(-1)
                seed_mean = (seed_vecs * s_weights).sum(dim=1) / s_weights.sum(dim=1).clamp(min=1.0)

                # 1-hop: lan truyền các bộ ba nhóm theo quan hệ với chú ý zeta(t, r) (Eqs. 8-11)
                tails = self.user_prop_tails[u_idx]  # (B, S)
                rels = self.user_prop_rels[u_idx]  # (B, S)
                pmask = self.user_prop_mask[u_idx]  # (B, S)

                t_vecs = self.get_base_entity_emb(tails)  # (B, S, D)
                r_vecs = self.r_emb(rels)  # (B, S, D)
                attn_in = torch.cat([t_vecs, r_vecs], dim=-1)  # (B, S, 2D)
                attn_logits = F.relu(self.path_attn(attn_in)).squeeze(-1)  # (B, S)
                attn_logits = attn_logits.masked_fill(~pmask, -1e9)
                attn_w = torch.softmax(attn_logits, dim=-1) * pmask.float()
                prop_vec = (attn_w.unsqueeze(-1) * t_vecs).sum(dim=1)  # (B, D)

                kg_u = self.user_fuse(torch.cat([seed_mean, prop_vec], dim=-1))
                # Kết hợp phần dư ID nhỏ (hoặc hoàn toàn KG nếu user không có lịch sử)
                has_hist = smask.any(dim=1, keepdim=True).float()
                return has_hist * (kg_u + 0.1 * self.u_emb(u_idx)) + (1.0 - has_hist) * self.u_emb(u_idx)

            def kge_loss(self, h_idx: torch.Tensor, r_idx: torch.Tensor, t_pos: torch.Tensor, t_neg: torch.Tensor) -> torch.Tensor:
                """Ràng buộc KGE (Eq. 19) dạng DistMult giữa bộ ba thật và bộ ba nhiễu."""
                h_v = self.get_base_entity_emb(h_idx)
                r_v = self.r_emb(r_idx)
                tp_v = self.get_base_entity_emb(t_pos)
                tn_v = self.get_base_entity_emb(t_neg)
                pos_s = (h_v * r_v * tp_v).sum(dim=-1)
                neg_s = (h_v * r_v * tn_v).sum(dim=-1)
                return -F.logsigmoid(pos_s - neg_s).mean()

            def forward_pairs(self, u_idx: torch.Tensor, i_idx: torch.Tensor) -> torch.Tensor:
                """Lan truyền theo cây receptive-field cho mini-batch cặp (user, item)."""
                bsz = u_idx.shape[0]
                u_vec = self.compute_user_repr(u_idx)  # (B, D)
                u_rel_logits = u_vec @ self.r_emb.weight.T  # (B, R)

                entities = [i_idx.unsqueeze(1)]
                relations: List[torch.Tensor] = []
                masks: List[torch.Tensor] = []
                for _ in range(self.n_hops):
                    cur = entities[-1]
                    entities.append(self.adj_entity[cur].reshape(bsz, -1))
                    relations.append(self.adj_relation[cur].reshape(bsz, -1))
                    masks.append(self.adj_mask[cur].reshape(bsz, -1))

                h_levels = [self.get_base_entity_emb(ent) for ent in entities]
                b_arange = torch.arange(bsz, device=u_idx.device)[:, None, None]

                for step in range(self.n_hops):
                    next_levels: List[torch.Tensor] = []
                    is_last = step == self.n_hops - 1
                    for lvl in range(self.n_hops - step):
                        self_v = h_levels[lvl]
                        m_nodes = self_v.shape[1]
                        nbr_v = h_levels[lvl + 1].reshape(bsz, m_nodes, self.n_neighbors, self.dim)
                        rel_ids = relations[lvl].reshape(bsz, m_nodes, self.n_neighbors)
                        mask = masks[lvl].reshape(bsz, m_nodes, self.n_neighbors)

                        logits = u_rel_logits[b_arange, rel_ids].masked_fill(~mask, -1e9)
                        attn = torch.softmax(logits, dim=-1) * mask.float()
                        agg = (attn.unsqueeze(-1) * nbr_v).sum(dim=2)

                        out = self.agg_layers[step](self_v + agg)
                        out = torch.tanh(out) if is_last else F.relu(out)
                        next_levels.append(out)
                    h_levels = next_levels

                i_vec = h_levels[0].squeeze(1)
                return (u_vec * i_vec).sum(dim=-1)

            def score_user_chunk(self, u_chunk: torch.Tensor) -> torch.Tensor:
                """Lan truyền đồng bộ toàn đồ thị cho một nhóm user (tương đương toán học 100% với forward_pairs)."""
                bsz = u_chunk.shape[0]
                u_vec = self.compute_user_repr(u_chunk)  # (B, D)
                u_rel_logits = u_vec @ self.r_emb.weight.T  # (B, R)

                logits = u_rel_logits[:, self.adj_relation]  # (B, E, K)
                mask = self.adj_mask.unsqueeze(0)
                logits = logits.masked_fill(~mask, -1e9)
                attn = torch.softmax(logits, dim=-1) * mask.float()

                base_h = self.get_base_entity_emb(None)  # (E, D)
                h = None
                for step in range(self.n_hops):
                    agg = torch.zeros((bsz, self.n_e, self.dim), device=u_chunk.device, dtype=base_h.dtype)
                    if step == 0:
                        for k_i in range(self.n_neighbors):
                            agg = agg + attn[:, :, k_i : k_i + 1] * base_h[self.adj_entity[:, k_i]].unsqueeze(0)
                        h_in = base_h.unsqueeze(0) + agg
                    else:
                        assert h is not None
                        for k_i in range(self.n_neighbors):
                            agg = agg + attn[:, :, k_i : k_i + 1] * h[:, self.adj_entity[:, k_i], :]
                        h_in = h + agg

                    h = self.agg_layers[step](h_in)
                    h = torch.tanh(h) if step == self.n_hops - 1 else F.relu(h)

                assert h is not None
                item_vecs = h[:, : self.n_items, :]
                return (item_vecs * u_vec.unsqueeze(1)).sum(dim=-1)

        return _KGCNUPNet(self.n_users, n_entities, n_relations, self.emb_dim)

    def _compute_positive_weights(self, train_df: pd.DataFrame) -> np.ndarray:
        return np.ones(len(train_df), dtype=np.float32)

    def fit(
        self,
        train_df: pd.DataFrame,
        val_gt: Optional[Dict[int, Set[int]]] = None,
        val_exclude: Optional[Dict[int, Set[int]]] = None,
        **kwargs,
    ) -> "KGCNUPRecommender":
        import torch
        import torch.nn.functional as F
        from src.evaluation.metrics import evaluate_score_matrix

        adj_dict = self._build_kg_structures()
        self._build_user_propagation_sets(train_df, adj_dict)

        dev = torch.device(
            "cuda" if (self.device == "auto" and torch.cuda.is_available()) else ("cpu" if self.device == "auto" else self.device)
        )
        self.device_ = dev
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        n_entities = len(self.entity2idx_)
        model = self._build_torch_module(n_entities, len(self.rel2idx_)).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.model_ = model

        u_pos = train_df["u_idx"].to_numpy(dtype=np.int64)
        i_pos = train_df["i_idx"].to_numpy(dtype=np.int64)
        w_pos = self._compute_positive_weights(train_df)
        if w_pos.mean() > 1e-8:
            w_pos = (w_pos / w_pos.mean()).astype(np.float32)

        user_pos_sets: Dict[int, Set[int]] = {}
        for u, i in zip(u_pos, i_pos):
            user_pos_sets.setdefault(int(u), set()).add(int(i))

        kg_arr = self.kg_triples_arr_
        has_kge = self.lambda_kge > 0.0 and kg_arr is not None and len(kg_arr) > 0

        val_users = sorted(val_gt.keys()) if val_gt else []
        best_ndcg = -1.0
        best_state = None
        self.best_epoch_ = self.epochs
        no_imp = 0
        n_pos = len(u_pos)

        for epoch in range(1, self.epochs + 1):
            model.train()
            u_neg = np.repeat(u_pos, self.neg_ratio)
            i_neg = rng.integers(0, self.n_items, size=len(u_neg))
            for idx in range(len(u_neg)):
                u_set = user_pos_sets[int(u_neg[idx])]
                while int(i_neg[idx]) in u_set:
                    i_neg[idx] = int(rng.integers(0, self.n_items))

            u_all = np.concatenate([u_pos, u_neg])
            i_all = np.concatenate([i_pos, i_neg])
            y_all = np.concatenate([np.ones(n_pos, dtype=np.float32), np.zeros(len(u_neg), dtype=np.float32)])
            w_all = np.concatenate([w_pos, np.ones(len(u_neg), dtype=np.float32)])

            perm = rng.permutation(len(u_all))
            u_t = torch.as_tensor(u_all[perm], dtype=torch.long, device=dev)
            i_t = torch.as_tensor(i_all[perm], dtype=torch.long, device=dev)
            y_t = torch.as_tensor(y_all[perm], dtype=torch.float32, device=dev)
            w_t = torch.as_tensor(w_all[perm], dtype=torch.float32, device=dev)

            for s in range(0, len(u_all), self.batch_size):
                logits = model.forward_pairs(u_t[s : s + self.batch_size], i_t[s : s + self.batch_size])
                loss = F.binary_cross_entropy_with_logits(
                    logits, y_t[s : s + self.batch_size], weight=w_t[s : s + self.batch_size]
                )
                if has_kge:
                    assert kg_arr is not None
                    k_idx = rng.integers(0, len(kg_arr), size=min(self.batch_size, len(kg_arr)))
                    tri_b = kg_arr[k_idx]
                    h_b = torch.as_tensor(tri_b[:, 0], dtype=torch.long, device=dev)
                    r_b = torch.as_tensor(tri_b[:, 1], dtype=torch.long, device=dev)
                    tp_b = torch.as_tensor(tri_b[:, 2], dtype=torch.long, device=dev)
                    tn_b = torch.as_tensor(rng.integers(0, n_entities, size=len(tri_b)), dtype=torch.long, device=dev)
                    loss = loss + self.lambda_kge * model.kge_loss(h_b, r_b, tp_b, tn_b)

                opt.zero_grad()
                loss.backward()
                opt.step()

            if val_users and (epoch % 5 == 0 or epoch == self.epochs):
                scores_val = self.score_users(val_users)
                m_val, _ = evaluate_score_matrix(
                    scores_val, val_users, val_gt, val_exclude or {}, ks=(10,), primary_k=10
                )
                if m_val["NDCG@10"] > best_ndcg + 1e-5:
                    best_ndcg = m_val["NDCG@10"]
                    self.best_epoch_ = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= self.patience:
                        break

        if best_state is not None:
            model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
        model.eval()
        return self

    def score_users(self, user_indices: Sequence[int]) -> np.ndarray:
        import torch

        assert self.model_ is not None and self.device_ is not None
        self.model_.eval()
        u_arr = np.asarray(user_indices, dtype=np.int64)
        out = np.empty((len(u_arr), self.n_items), dtype=np.float32)

        with torch.no_grad():
            for s in range(0, len(u_arr), self.eval_chunk_users):
                chunk = torch.as_tensor(u_arr[s : s + self.eval_chunk_users], dtype=torch.long, device=self.device_)
                scores = self.model_.score_user_chunk(chunk)
                out[s : s + self.eval_chunk_users] = scores.cpu().numpy().astype(np.float32)
        return out


class SemanticKGCNUPRecommender(KGCNUPRecommender):
    """S-KGCN-UP+: Cải tiến KGCN-UP đầy đủ bằng BGE-M3 ngữ nghĩa, Semantic KG, Ebbinghaus và Sentiment."""

    name = "S-KGCN-UP+"

    def __init__(
        self,
        kg_df: pd.DataFrame,
        item2idx: Dict[str, int],
        n_users: int,
        course_embeddings: Optional[np.ndarray] = None,
        use_semantic_init: bool = True,
        use_ebbinghaus_loss: bool = True,
        use_sentiment_loss: bool = True,
        use_user_prop: bool = True,
        id_dropout: float = 0.25,
        ebbinghaus_c: float = 1.25,
        ebbinghaus_k: float = 1.84,
        emb_dim: int = 32,
        n_hops: int = 2,
        n_neighbors: int = 8,
        user_triple_size: int = 32,
        lambda_kge: float = 1e-2,
        neg_ratio: int = 4,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        epochs: int = 50,
        batch_size: int = 256,
        patience: int = 6,
        eval_chunk_users: int = 32,
        seed: int = 42,
        device: str = "auto",
        name: str = "S-KGCN-UP+",
    ):
        super().__init__(
            kg_df=kg_df,
            item2idx=item2idx,
            n_users=n_users,
            emb_dim=emb_dim,
            n_hops=n_hops,
            n_neighbors=n_neighbors,
            user_triple_size=user_triple_size,
            use_user_prop=use_user_prop,
            lambda_kge=lambda_kge,
            neg_ratio=neg_ratio,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            eval_chunk_users=eval_chunk_users,
            seed=seed,
            device=device,
            name=name,
        )
        self.course_embeddings = course_embeddings
        self.use_semantic_init = use_semantic_init and (course_embeddings is not None)
        self.use_ebbinghaus_loss = use_ebbinghaus_loss
        self.use_sentiment_loss = use_sentiment_loss
        self.id_dropout = id_dropout
        self.ebbinghaus_c = ebbinghaus_c
        self.ebbinghaus_k = ebbinghaus_k

    def _compute_positive_weights(self, train_df: pd.DataFrame) -> np.ndarray:
        weights = np.ones(len(train_df), dtype=np.float32)
        if self.use_ebbinghaus_loss and "review_dt" in train_df.columns:
            dt = pd.to_datetime(train_df["review_dt"], errors="coerce")
            ref_date = dt.max() if dt.notna().any() else pd.Timestamp("2026-01-01")
            weights = weights * ebbinghaus_decay(
                train_df["review_dt"], ref_date, c=self.ebbinghaus_c, k=self.ebbinghaus_k
            )
        if self.use_sentiment_loss and "sentiment_weight" in train_df.columns:
            weights = weights * train_df["sentiment_weight"].to_numpy(dtype=np.float32)
        return weights

    def _build_torch_module(self, n_entities: int, n_relations: int):
        base_net = super()._build_torch_module(n_entities, n_relations)
        if not self.use_semantic_init or self.course_embeddings is None:
            return base_net

        import torch
        import torch.nn as nn

        sem_np = np.asarray(self.course_embeddings, dtype=np.float32)
        sem_dim = sem_np.shape[1]
        id_dropout = self.id_dropout

        with torch.no_grad():
            base_net.e_emb.weight[: self.n_items].mul_(0.15)

        base_net.register_buffer("course_sem_emb", torch.as_tensor(sem_np, dtype=torch.float32))
        base_net.sem_proj = nn.Sequential(
            nn.Linear(sem_dim, self.emb_dim),
            nn.LayerNorm(self.emb_dim),
        )

        def _get_base_entity_emb(entity_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
            if entity_ids is None:
                all_e = base_net.e_emb.weight.clone()
                sem_h = base_net.sem_proj(base_net.course_sem_emb)
                if base_net.training and id_dropout > 0.0:
                    keep = (torch.rand((base_net.n_items, 1), device=all_e.device) > id_dropout).float()
                    all_e[: base_net.n_items] = all_e[: base_net.n_items] * keep + sem_h
                else:
                    all_e[: base_net.n_items] = all_e[: base_net.n_items] + sem_h
                return all_e

            e_vec = base_net.e_emb(entity_ids)
            is_course = entity_ids < base_net.n_items
            if is_course.any():
                c_ids = entity_ids[is_course]
                sem_h = base_net.sem_proj(base_net.course_sem_emb[c_ids])
                if base_net.training and id_dropout > 0.0:
                    keep = (torch.rand((c_ids.shape[0], 1), device=e_vec.device) > id_dropout).float()
                    updated = e_vec[is_course] * keep + sem_h
                else:
                    updated = e_vec[is_course] + sem_h
                e_vec = e_vec.clone()
                e_vec[is_course] = updated
            return e_vec

        base_net.get_base_entity_emb = _get_base_entity_emb
        return base_net
