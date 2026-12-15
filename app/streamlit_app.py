"""Unica Course Recommender Demo (DS300 – Nhóm 3).

Giao diện tối giản, mật độ thông tin cao, vào thẳng vấn đề.
Chạy từ thư mục gốc repo:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.recommendation.demo_engine import UnicaDemoEngine


st.set_page_config(
    page_title="Unica RecSys – DS300",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Thu gọn khoảng trắng thừa của Streamlit để tăng mật độ hiển thị */
    .block-container {
        padding-top: 1.1rem !important;
        padding-bottom: 1.5rem !important;
        padding-left: 1.6rem !important;
        padding-right: 1.6rem !important;
        max-width: 1380px;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.1rem !important;
    }
    h1, h2, h3 { letter-spacing: -0.02em; color: #0f172a; }
    .topbar {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 8px;
        margin-bottom: 12px;
    }
    .topbar-title { font-size: 1.15rem; font-weight: 700; color: #0f172a; }
    .topbar-meta {
        font-size: 0.78rem;
        color: #64748b;
        font-variant-numeric: tabular-nums;
    }
    .status-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        margin-right: 5px;
        vertical-align: middle;
    }
    .dot-ok { background: #16a34a; }
    .dot-warn { background: #d97706; }

    /* Hàng khóa học mật độ cao (dense row) */
    .c-row {
        border: 1px solid #e2e8f0;
        border-left: 3px solid #cbd5e1;
        border-radius: 6px;
        padding: 8px 12px;
        margin-bottom: 6px;
        background: #ffffff;
        transition: border-color 0.12s ease;
    }
    .c-row:hover { border-left-color: #2563eb; background: #fafcff; }
    .c-row-hit {
        border: 1px solid #86efac;
        border-left: 3px solid #16a34a;
        border-radius: 6px;
        padding: 8px 12px;
        margin-bottom: 6px;
        background: #f0fdf4;
    }
    .c-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 10px;
    }
    .c-title-wrap {
        font-size: 0.90rem;
        font-weight: 600;
        color: #0f172a;
        line-height: 1.3;
    }
    .c-title-wrap a {
        color: #0f172a;
        text-decoration: none;
    }
    .c-title-wrap a:hover { color: #2563eb; text-decoration: underline; }
    .c-rank {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.78rem;
        color: #64748b;
        margin-right: 6px;
    }
    .c-metrics {
        flex-shrink: 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.77rem;
        color: #334155;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
    }
    .c-score {
        font-weight: 700;
        color: #2563eb;
        margin-left: 6px;
    }
    .c-sub {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px;
        margin-top: 4px;
        font-size: 0.78rem;
        color: #64748b;
    }
    .tag {
        display: inline-block;
        padding: 1px 6px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 600;
        background: #f1f5f9;
        color: #334155;
    }
    .tag-hit {
        background: #16a34a;
        color: #ffffff;
    }
    .alpha-wrap {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.72rem;
        color: #475569;
    }
    .alpha-bar {
        display: inline-flex;
        width: 48px;
        height: 5px;
        border-radius: 3px;
        overflow: hidden;
        background: #e2e8f0;
    }
    .alpha-g { background: #2563eb; }
    .alpha-c { background: #94a3b8; }
    .c-reason {
        font-size: 0.79rem;
        color: #475569;
        margin-top: 3px;
        line-height: 1.35;
    }
    .arena-item {
        border-bottom: 1px solid #f1f5f9;
        padding: 6px 6px;
        font-size: 0.82rem;
        line-height: 1.3;
    }
    .arena-item-hit {
        background: #f0fdf4;
        border-left: 3px solid #16a34a;
        border-bottom: 1px solid #dcfce7;
        padding: 6px 8px;
        font-size: 0.82rem;
        line-height: 1.3;
    }
    .arena-meta {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.73rem;
        color: #64748b;
        margin-top: 2px;
    }
    .gt-banner {
        border: 1px solid #bbf7d0;
        background: #f0fdf4;
        color: #166534;
        border-radius: 6px;
        padding: 6px 10px;
        font-size: 0.82rem;
        margin: 6px 0 10px 0;
    }
    /* Thu gọn tabs */
    button[data-baseweb="tab"] {
        padding-top: 6px !important;
        padding-bottom: 6px !important;
        font-size: 0.86rem !important;
        font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp dữ liệu và mô hình...")
def load_engine() -> UnicaDemoEngine:
    return UnicaDemoEngine(REPO_ROOT)


def fmt_vnd(val: float) -> str:
    if val <= 0:
        return "0đ"
    return f"{int(round(val)):,}".replace(",", ".") + "đ"


def render_dense_row(row: pd.Series, show_alpha: bool = False, show_gt: bool = False) -> None:
    is_hit = bool(row.get("is_hidden_gt", False)) and show_gt
    cls = "c-row-hit" if is_hit else "c-row"

    rank = int(row["rank"])
    title = html.escape(str(row["title"]))
    url = str(row.get("url", ""))
    title_html = f'<a href="{html.escape(url)}" target="_blank">{title}</a>' if url else title
    cat = html.escape(str(row["category"]))
    teacher = html.escape(str(row["teacher"]))
    price = fmt_vnd(float(row["price_vnd"]))
    dur = f"{float(row['duration_hours']):.1f}h"
    rating = f"{float(row['rating']):.1f}/5"
    score = f"{float(row['score']):.3f}"

    hit_tag = '<span class="tag tag-hit">HIT TEST</span>' if is_hit else ""
    alpha_html = ""
    if show_alpha and pd.notna(row.get("alpha_graph")):
        a = max(0.0, min(1.0, float(row["alpha_graph"])))
        g_pct = int(round(a * 100))
        c_pct = 100 - g_pct
        alpha_html = (
            f'<span class="alpha-wrap">'
            f'<span class="alpha-bar"><span class="alpha-g" style="width:{g_pct}%"></span>'
            f'<span class="alpha-c" style="width:{c_pct}%"></span></span>'
            f'KG {g_pct}% / BGE {c_pct}%</span>'
        )

    reason = html.escape(str(row.get("reasons", "") or row.get("short_desc", "")))
    reason_html = f'<div class="c-reason">{reason}</div>' if reason else ""

    st.markdown(
        f"""
        <div class="{cls}">
            <div class="c-head">
                <div class="c-title-wrap"><span class="c-rank">{rank:02d}</span>{title_html}</div>
                <div class="c-metrics">{price} · {dur} · {rating}<span class="c-score">{score}</span></div>
            </div>
            <div class="c-sub">
                {hit_tag}<span class="tag">{cat}</span><span>{teacher}</span>{alpha_html}
            </div>
            {reason_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_arena_item(row: pd.Series, show_gt: bool = False) -> None:
    is_hit = bool(row.get("is_hidden_gt", False)) and show_gt
    cls = "arena-item-hit" if is_hit else "arena-item"
    rank = int(row["rank"])
    title = html.escape(str(row["title"]))
    cat = html.escape(str(row["category"]))
    score = f"{float(row['score']):.3f}"
    hit_tag = ' <span class="tag tag-hit">HIT</span>' if is_hit else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div><span class="c-rank">{rank:02d}</span><b>{title}</b>{hit_tag}</div>
            <div class="arena-meta">{cat} · {fmt_vnd(float(row['price_vnd']))} · score={score}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    engine = load_engine()

    with st.sidebar:
        st.markdown("### Cấu hình")
        top_k = st.slider("Top-K hiển thị", min_value=5, max_value=20, value=10, step=1)
        show_gt = st.toggle("Đối chiếu khóa Test ẩn", value=False)
        st.divider()

        st.markdown("**Trạng thái hệ thống**")
        st.caption(
            f"Khóa học: `{engine.bundle.n_items:,}`  \n"
            f"Tương tác Train: `{len(engine.train_m):,}`  \n"
            f"Mô hình sẵn sàng: `{len(engine.available_models)}/14`"
        )
        if engine.hybrid_uses_skgcn:
            st.caption("Hybrid: `S-KGCN-UP+` + `BGE-M3` (Kaggle ckpt)")
        else:
            st.caption("Hybrid: chế độ nhẹ (`Ebbinghaus-CF` + `BGE-M3`). Giải nén `kaggle_outputs.zip` để nạp `S-KGCN-UP+`.")

        with st.expander("Danh sách mô hình", expanded=False):
            st.code("\n".join(engine.available_models), language=None)

    dot_cls = "dot-ok" if engine.hybrid_uses_skgcn else "dot-warn"
    mode_lbl = "Full 14 models (Kaggle ckpt)" if engine.hybrid_uses_skgcn else f"Lite ({len(engine.available_models)}/14 models)"
    st.markdown(
        f"""
        <div class="topbar">
            <div class="topbar-title">Unica Course Recommender · DS300</div>
            <div class="topbar-meta"><span class="status-dot {dot_cls}"></span>{mode_lbl} · {engine.bundle.n_items:,} courses · KG {len(engine.bundle.kg_triples):,} triples</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_rec, tab_search, tab_arena, tab_eval = st.tabs(
        ["Gợi ý cá nhân hóa", "Tìm kiếm tiếng Việt", "So sánh mô hình", "Kết quả thực nghiệm"]
    )

    # -------------------------------------------------------------------------
    # TAB 1: GỢI Ý CÁ NHÂN HÓA (2 CỘT: TRÁI = HỒ SƠ/LỊCH SỬ, PHẢI = TOP-K)
    # -------------------------------------------------------------------------
    with tab_rec:
        c_mode, c_sel, c_mod = st.columns([1.15, 1.85, 1.0])
        mode = c_mode.selectbox(
            "Kịch bản",
            ["Warm (>=3 khóa)", "User Cold-Start (1 khóa)", "Giả lập chọn khóa"],
            label_visibility="collapsed",
        )

        if mode == "Giả lập chọn khóa":
            course_opts = [f"[{r['primary_category']}] {r['title']}" for _, r in engine.bundle.courses.iterrows()]
            chosen = c_sel.multiselect(
                "Khóa đã học",
                options=list(range(len(course_opts))),
                default=[0, 10],
                format_func=lambda idx: course_opts[idx],
                max_selections=5,
                label_visibility="collapsed",
                placeholder="Chọn 1–5 khóa học...",
            )
            c_mod.selectbox("Mô hình", ["BGE-M3-CBF (Custom)"], disabled=True, label_visibility="collapsed")
            if chosen:
                recs = engine.recommend_from_custom_courses(chosen, top_k=top_k)
                for _, r in recs.iterrows():
                    render_dense_row(r, show_alpha=False, show_gt=False)
            else:
                st.caption("Chọn ít nhất 1 khóa học ở ô trên.")
        else:
            grp = "warm" if "Warm" in mode else "cold"
            samples = engine.get_sample_users(group=grp, limit=120)
            u_idx, u_id, n_hist = c_sel.selectbox(
                "Người học",
                options=samples,
                format_func=lambda x: f"{x[1]}  ({x[2]} khóa Train)",
                label_visibility="collapsed",
            )
            m_name = c_mod.selectbox("Mô hình", engine.available_models, index=0, label_visibility="collapsed")

            left, right = st.columns([1.05, 1.95], gap="medium")
            hist_idx = sorted(engine.train_history.get(u_idx, set()))
            with left:
                st.markdown(f"**Lịch sử Train ({len(hist_idx)} khóa)**")
                hdf = engine.bundle.courses.iloc[hist_idx][["title", "primary_category", "teacher"]].copy()
                hdf.columns = ["Khóa học", "Danh mục", "Giảng viên"]
                st.dataframe(hdf, use_container_width=True, hide_index=True, height=min(480, 42 + 35 * len(hdf)))

                hidden_gt = engine.test_warm_gt.get(u_idx, set()) | engine.test_ucold_gt.get(u_idx, set())
                if show_gt and hidden_gt:
                    gt_str = " | ".join(engine.bundle.courses.iloc[i]["title"] for i in sorted(hidden_gt))
                    st.markdown(f'<div class="gt-banner"><b>Test ẩn:</b> {html.escape(gt_str)}</div>', unsafe_allow_html=True)

            with right:
                st.markdown(f"**Top-{top_k} gợi ý · `{m_name}`**")
                recs = engine.recommend_for_user(u_idx, model_name=m_name, top_k=top_k)
                for _, r in recs.iterrows():
                    render_dense_row(r, show_alpha=(m_name == "Adaptive-Hybrid"), show_gt=show_gt)

    # -------------------------------------------------------------------------
    # TAB 2: TÌM KIẾM TIẾNG VIỆT TỰ DO (ZERO-HISTORY)
    # -------------------------------------------------------------------------
    with tab_search:
        q_col, f_cat, f_price, f_dur = st.columns([2.4, 1.0, 0.85, 0.75])
        if "q_text" not in st.session_state:
            st.session_state["q_text"] = "Phân tích dữ liệu với Excel và Power BI cho người mới"

        query_text = q_col.text_input(
            "Nhu cầu học tập",
            value=st.session_state["q_text"],
            label_visibility="collapsed",
            placeholder="Nhập mục tiêu học tập bằng tiếng Việt...",
        )
        cats = ["Tất cả"] + sorted(engine.bundle.courses["primary_category"].dropna().astype(str).unique().tolist())
        cat_f = f_cat.selectbox("Danh mục", cats, label_visibility="collapsed")
        price_f = f_price.selectbox(
            "Giá",
            options=[0, 300_000, 500_000, 800_000, 1_500_000],
            format_func=lambda v: "Mọi giá" if v == 0 else f"<= {fmt_vnd(v)}",
            label_visibility="collapsed",
        )
        dur_f = f_dur.selectbox(
            "Thời lượng",
            options=[0.0, 3.0, 6.0, 12.0, 25.0],
            format_func=lambda v: "Mọi giờ" if v == 0 else f"<= {v:.0f}h",
            label_visibility="collapsed",
        )

        # Nút mẫu nhanh 1 hàng gọn
        presets = [
            "Excel và Power BI phân tích dữ liệu",
            "Quảng cáo Facebook Ads và TikTok bán hàng",
            "Tiếng Anh giao tiếp đi làm và IELTS",
            "Thiết kế Photoshop, Canva, dựng video",
        ]
        pcols = st.columns(len(presets))
        for i, p_txt in enumerate(presets):
            if pcols[i].button(p_txt, key=f"p_{i}", use_container_width=True):
                st.session_state["q_text"] = p_txt
                st.rerun()

        if query_text.strip():
            q_res = engine.search_by_query(
                query_text,
                top_k=top_k,
                category=cat_f,
                max_price_vnd=float(price_f) if price_f > 0 else None,
                max_duration_hours=float(dur_f) if dur_f > 0 else None,
            )
            if q_res.empty:
                st.caption("Không có khóa học nào thỏa điều kiện lọc.")
            else:
                for _, r in q_res.iterrows():
                    render_dense_row(r, show_alpha=False, show_gt=False)

    # -------------------------------------------------------------------------
    # TAB 3: SO SÁNH MÔ HÌNH SONG SONG (ARENA MẬT ĐỘ CAO)
    # -------------------------------------------------------------------------
    with tab_arena:
        a1, a2, a3 = st.columns([0.9, 1.3, 1.8])
        agrp = a1.selectbox("Nhóm", ["Warm (>=3)", "User-Cold (1)"], label_visibility="collapsed", key="a_grp")
        asamples = engine.get_sample_users(group="warm" if "Warm" in agrp else "cold", limit=120)
        au_idx, au_id, _ = a2.selectbox(
            "User",
            options=asamples,
            format_func=lambda x: f"{x[1]} ({x[2]} khóa)",
            label_visibility="collapsed",
            key="a_usr",
        )
        default_m = [m for m in ["Popularity", "Ebbinghaus-Cluster-CF", "Adaptive-Hybrid"] if m in engine.available_models]
        if len(default_m) < 2:
            default_m = engine.available_models[: min(3, len(engine.available_models))]
        picked = a3.multiselect(
            "Mô hình",
            options=engine.available_models,
            default=default_m,
            max_selections=3,
            label_visibility="collapsed",
        )

        hidden_gt = engine.test_warm_gt.get(au_idx, set()) | engine.test_ucold_gt.get(au_idx, set())
        if show_gt and hidden_gt:
            gt_str = " | ".join(engine.bundle.courses.iloc[i]["title"] for i in sorted(hidden_gt))
            st.markdown(f'<div class="gt-banner"><b>Đáp án Test ẩn của {html.escape(au_id)}:</b> {html.escape(gt_str)}</div>', unsafe_allow_html=True)

        if picked:
            cols = st.columns(len(picked), gap="medium")
            for col, m_name in zip(cols, picked):
                with col:
                    st.markdown(f"**`{m_name}`**")
                    df_rec = engine.recommend_for_user(au_idx, model_name=m_name, top_k=min(top_k, 10))
                    for _, r in df_rec.iterrows():
                        render_arena_item(r, show_gt=show_gt)

    # -------------------------------------------------------------------------
    # TAB 4: KẾT QUẢ THỰC NGHIỆM & BIỂU ĐỒ
    # -------------------------------------------------------------------------
    with tab_eval:
        c_tbl, c_fig = st.columns([1.15, 1.0], gap="medium")
        with c_tbl:
            st.markdown("**Bảng số liệu thực nghiệm**")
            res_map = {
                "Warm Temporal LOO (test_warm)": engine.results_dir / "test_warm_results.csv",
                "User Cold-Start (test_user_cold)": engine.results_dir / "test_user_cold_results.csv",
                "Item Cold-Start (test_item_cold)": engine.results_dir / "test_item_cold_results.csv",
                "Kiểm định Wilcoxon": engine.results_dir / "wilcoxon_tests.csv",
                "Tune Neural trên val_warm": engine.results_dir / "neural_tuning_val.csv",
                "Ablation 1 – KGCN-UP Hops": engine.results_dir / "ablation1_kgcn_hops.csv",
                "Ablation 2 – Thành phần S-KGCN-UP+": engine.results_dir / "ablation2_skgcn_components.csv",
                "Ablation 3 – Trọng số alpha_max": engine.results_dir / "ablation3_hybrid_alpha.csv",
                "Ablation 4 – Biểu diễn văn bản": engine.results_dir / "ablation4_content_repr.csv",
            }
            avail = {k: p for k, p in res_map.items() if p.exists()}
            if avail:
                pick_t = st.selectbox("Bảng", list(avail.keys()), label_visibility="collapsed")
                df_t = pd.read_csv(avail[pick_t])
                if "NDCG@10" in df_t.columns:
                    df_t = df_t.sort_values("NDCG@10", ascending=False)
                st.dataframe(df_t, use_container_width=True, hide_index=True, height=460)
            else:
                st.caption("Chưa có CSV thực nghiệm mới (sẽ tự hiện sau khi giải nén `kaggle_outputs.zip`).")

        with c_fig:
            st.markdown("**Biểu đồ 300 DPI**")
            pngs = sorted(engine.figures_dir.glob("*.png"))
            if pngs:
                pick_f = st.selectbox("Biểu đồ", [p.name for p in pngs], label_visibility="collapsed")
                st.image(str(engine.figures_dir / pick_f), use_container_width=True)
            else:
                st.caption("Chưa có biểu đồ trong `reports/figures/`.")


if __name__ == "__main__":
    main()
