"""Unica Course Recommender Demo (DS300 – Nhóm 3).

Giao diện 3 tab tập trung vào trải nghiệm khuyến nghị: rõ ràng, thoáng, dễ đọc.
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

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 2rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1360px;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.4rem !important;
    }
    h1, h2, h3 { letter-spacing: -0.015em; color: #0f172a; }

    .topbar {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 10px;
        margin-bottom: 16px;
    }
    .topbar-title { font-size: 1.2rem; font-weight: 700; color: #0f172a; }
    .topbar-meta { font-size: 0.82rem; color: #64748b; }
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
        vertical-align: middle;
    }
    .dot-ok { background: #16a34a; }
    .dot-warn { background: #d97706; }

    /* Thẻ khóa học thoáng, phân tầng thông tin rõ ràng */
    .c-card {
        border: 1px solid #e2e8f0;
        border-left: 3px solid #cbd5e1;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
        background: #ffffff;
        transition: border-color 0.12s ease, background-color 0.12s ease;
    }
    .c-card:hover { border-left-color: #2563eb; background: #fafcff; }
    .c-card-hit {
        border: 1px solid #86efac;
        border-left: 4px solid #16a34a;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
        background: #f0fdf4;
    }
    .c-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 16px;
    }
    .c-title {
        font-size: 0.96rem;
        font-weight: 650;
        color: #0f172a;
        line-height: 1.4;
    }
    .c-title a { color: #0f172a; text-decoration: none; }
    .c-title a:hover { color: #2563eb; text-decoration: underline; }
    .c-rank {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.82rem;
        color: #64748b;
        margin-right: 8px;
    }
    .score-pill {
        flex-shrink: 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.80rem;
        font-weight: 600;
        color: #1d4ed8;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 6px;
        padding: 3px 9px;
        white-space: nowrap;
    }
    .c-meta-grid {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px 18px;
        margin-top: 8px;
        font-size: 0.83rem;
        color: #334155;
    }
    .meta-lbl { color: #64748b; margin-right: 4px; }
    .tag {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.76rem;
        font-weight: 600;
        background: #f1f5f9;
        color: #334155;
    }
    .tag-hit {
        background: #16a34a;
        color: #ffffff;
    }
    .alpha-box {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 0.78rem;
        color: #475569;
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 4px;
        padding: 2px 8px;
    }
    .alpha-bar {
        display: inline-flex;
        width: 52px;
        height: 6px;
        border-radius: 3px;
        overflow: hidden;
        background: #e2e8f0;
    }
    .alpha-g { background: #2563eb; }
    .alpha-c { background: #94a3b8; }

    .c-reason {
        margin-top: 9px;
        padding-top: 8px;
        border-top: 1px dashed #e2e8f0;
        font-size: 0.83rem;
        color: #475569;
        line-height: 1.45;
    }
    .c-reason b { color: #334155; font-weight: 600; }

    .arena-card {
        border: 1px solid #e2e8f0;
        border-radius: 7px;
        padding: 10px 12px;
        margin-bottom: 8px;
        background: #ffffff;
    }
    .arena-card-hit {
        border: 1px solid #86efac;
        border-left: 4px solid #16a34a;
        border-radius: 7px;
        padding: 10px 12px;
        margin-bottom: 8px;
        background: #f0fdf4;
    }
    .arena-title { font-size: 0.87rem; font-weight: 600; color: #0f172a; line-height: 1.35; }
    .arena-meta {
        margin-top: 5px;
        font-size: 0.78rem;
        color: #64748b;
        display: flex;
        justify-content: space-between;
        gap: 8px;
    }
    .gt-banner {
        border: 1px solid #bbf7d0;
        background: #f0fdf4;
        color: #166534;
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 0.84rem;
        margin: 10px 0 12px 0;
    }
    button[data-baseweb="tab"] {
        padding: 8px 14px !important;
        font-size: 0.90rem !important;
        font-weight: 600 !important;
    }
</style>
"""
st.markdown("\n".join(line.strip() for line in CUSTOM_CSS.splitlines() if line.strip()), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Đang nạp dữ liệu và mô hình...")
def load_engine() -> UnicaDemoEngine:
    return UnicaDemoEngine(REPO_ROOT)


def fmt_vnd(val: float) -> str:
    if val <= 0:
        return "Miễn phí"
    return f"{int(round(val)):,}".replace(",", ".") + "đ"


def render_course_card(
    row: pd.Series,
    show_alpha: bool = False,
    show_gt: bool = False,
    reason_prefix: str = "Lý do gợi ý",
) -> None:
    is_hit = bool(row.get("is_hidden_gt", False)) and show_gt
    cls = "c-card-hit" if is_hit else "c-card"

    rank = int(row["rank"])
    title = html.escape(str(row["title"]))
    url = str(row.get("url", ""))
    title_html = f'<a href="{html.escape(url)}" target="_blank">{title}</a>' if url else title
    cat = html.escape(str(row["category"]))
    teacher = html.escape(str(row["teacher"]))
    price = fmt_vnd(float(row["price_vnd"]))
    dur = f"{float(row['duration_hours']):.1f} giờ"
    rating = f"{float(row['rating']):.1f}/5"
    score = f"{float(row['score']):.3f}"

    hit_tag = '<span class="tag tag-hit">Trúng khóa Test ẩn</span>' if is_hit else ""
    alpha_html = ""
    if show_alpha and pd.notna(row.get("alpha_graph")):
        a = max(0.0, min(1.0, float(row["alpha_graph"])))
        g_pct = int(round(a * 100))
        c_pct = 100 - g_pct
        alpha_html = (
            f'<span class="alpha-box">'
            f'<span class="alpha-bar"><span class="alpha-g" style="width:{g_pct}%"></span>'
            f'<span class="alpha-c" style="width:{c_pct}%"></span></span>'
            f'Tỷ trọng: Đồ thị {g_pct}% · BGE-M3 {c_pct}%</span>'
        )

    raw_reason = str(row.get("reasons", "") or row.get("short_desc", "")).strip()
    reason_html = ""
    if raw_reason:
        reason_html = f'<div class="c-reason"><b>{html.escape(reason_prefix)}:</b> {html.escape(raw_reason)}</div>'

    meta_parts = []
    if hit_tag:
        meta_parts.append(hit_tag)
    meta_parts.extend(
        [
            f'<span class="tag">{cat}</span>',
            f'<span><span class="meta-lbl">Giảng viên:</span>{teacher}</span>',
            f'<span><span class="meta-lbl">Học phí:</span>{price}</span>',
            f'<span><span class="meta-lbl">Thời lượng:</span>{dur}</span>',
            f'<span><span class="meta-lbl">Đánh giá:</span>{rating}</span>',
        ]
    )
    if alpha_html:
        meta_parts.append(alpha_html)

    card_html = (
        f'<div class="{cls}">'
        f'<div class="c-head">'
        f'<div class="c-title"><span class="c-rank">#{rank:02d}</span>{title_html}</div>'
        f'<div class="score-pill">Độ phù hợp: {score}</div>'
        f'</div>'
        f'<div class="c-meta-grid">{"".join(meta_parts)}</div>'
        f'{reason_html}'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_arena_card(row: pd.Series, show_gt: bool = False) -> None:
    is_hit = bool(row.get("is_hidden_gt", False)) and show_gt
    cls = "arena-card-hit" if is_hit else "arena-card"
    rank = int(row["rank"])
    title = html.escape(str(row["title"]))
    cat = html.escape(str(row["category"]))
    price = fmt_vnd(float(row["price_vnd"]))
    score = f"{float(row['score']):.3f}"
    hit_tag = ' <span class="tag tag-hit">Trúng Test</span>' if is_hit else ""
    arena_html = (
        f'<div class="{cls}">'
        f'<div class="arena-title"><span class="c-rank">#{rank:02d}</span>{title}{hit_tag}</div>'
        f'<div class="arena-meta"><span>{cat} · {price}</span><span><b>Điểm: {score}</b></span></div>'
        f'</div>'
    )
    st.markdown(arena_html, unsafe_allow_html=True)


def main() -> None:
    engine = load_engine()

    with st.sidebar:
        st.markdown("### Tùy chọn hiển thị")
        top_k = st.slider("Số khóa học gợi ý (Top-K)", min_value=5, max_value=15, value=8, step=1)
        show_gt = st.toggle("Hiện đối chiếu khóa Test ẩn", value=False)
        st.divider()

        st.markdown("**Trạng thái dữ liệu & mô hình**")
        st.caption(
            f"- Tổng khóa học: `{engine.bundle.n_items:,}`\n"
            f"- Tương tác Train: `{len(engine.train_m):,}`\n"
            f"- Mô hình sẵn sàng: `{len(engine.available_models)} / 14`"
        )
        if engine.hybrid_uses_skgcn:
            st.caption("Động cơ chính: `Adaptive-Hybrid` (`S-KGCN-UP+` + `BGE-M3`).")
        else:
            st.caption("Đang ở chế độ nhẹ (chưa nạp checkpoint Kaggle `S-KGCN-UP+`).")

        with st.expander("Danh sách mô hình đã nạp", expanded=False):
            st.code("\n".join(engine.available_models), language=None)

    dot_cls = "dot-ok" if engine.hybrid_uses_skgcn else "dot-warn"
    mode_lbl = "Đủ 14 mô hình (Kaggle ckpt)" if engine.hybrid_uses_skgcn else f"Chế độ nhẹ ({len(engine.available_models)}/14 mô hình)"
    topbar_html = (
        f'<div class="topbar">'
        f'<div class="topbar-title">Hệ thống Khuyến nghị Khóa học Unica</div>'
        f'<div class="topbar-meta"><span class="status-dot {dot_cls}"></span>{mode_lbl} · {engine.bundle.n_items:,} khóa học</div>'
        f'</div>'
    )
    st.markdown(topbar_html, unsafe_allow_html=True)

    tab_rec, tab_search, tab_arena = st.tabs(
        ["Gợi ý cá nhân hóa", "Tìm kiếm theo nhu cầu", "So sánh mô hình"]
    )

    # -------------------------------------------------------------------------
    # TAB 1: GỢI Ý CÁ NHÂN HÓA
    # -------------------------------------------------------------------------
    with tab_rec:
        c_mode, c_sel, c_mod = st.columns([1.15, 1.85, 1.0], gap="medium")
        mode = c_mode.selectbox(
            "Kịch bản người học",
            ["Người học Warm (>= 3 khóa)", "User Cold-Start (1 khóa)", "Giả lập người học mới"],
        )

        if mode == "Giả lập người học mới":
            course_opts = [f"[{r['primary_category']}] {r['title']}" for _, r in engine.bundle.courses.iterrows()]
            chosen = c_sel.multiselect(
                "Chọn 1–5 khóa học đã học hoặc quan tâm",
                options=list(range(len(course_opts))),
                default=[0, 10],
                format_func=lambda idx: course_opts[idx],
                max_selections=5,
            )
            c_mod.selectbox("Mô hình áp dụng", ["BGE-M3-CBF (theo khóa đã chọn)"], disabled=True)
            st.markdown("")
            if chosen:
                recs = engine.recommend_from_custom_courses(chosen, top_k=top_k)
                st.markdown(f"**Top-{len(recs)} khóa học gợi ý phù hợp nhất**")
                for _, r in recs.iterrows():
                    render_course_card(r, show_alpha=False, show_gt=False)
            else:
                st.info("Hãy chọn ít nhất 1 khóa học ở ô trên để xem gợi ý.")
        else:
            grp = "warm" if "Warm" in mode else "cold"
            samples = engine.get_sample_users(group=grp, limit=120)
            u_idx, u_id, _ = c_sel.selectbox(
                "Chọn tài khoản người học mẫu",
                options=samples,
                format_func=lambda x: f"{x[1]}  ({x[2]} khóa đã học)",
            )
            m_name = c_mod.selectbox("Chọn mô hình gợi ý", engine.available_models, index=0)

            st.markdown("")
            left, right = st.columns([1.0, 2.0], gap="large")
            hist_idx = sorted(engine.train_history.get(u_idx, set()))
            with left:
                st.markdown(f"**Lịch sử học tập ({len(hist_idx)} khóa trong Train)**")
                hdf = engine.bundle.courses.iloc[hist_idx][["title", "primary_category", "teacher"]].copy()
                hdf.columns = ["Tên khóa học", "Danh mục", "Giảng viên"]
                st.dataframe(hdf, use_container_width=True, hide_index=True, height=min(500, 44 + 36 * len(hdf)))

                hidden_gt = engine.test_warm_gt.get(u_idx, set()) | engine.test_ucold_gt.get(u_idx, set())
                if show_gt and hidden_gt:
                    gt_str = " | ".join(engine.bundle.courses.iloc[i]["title"] for i in sorted(hidden_gt))
                    st.markdown(f'<div class="gt-banner"><b>Khóa thật trong Test ẩn:</b> {html.escape(gt_str)}</div>', unsafe_allow_html=True)

            with right:
                st.markdown(f"**Top-{top_k} khóa học gợi ý · `{m_name}`**")
                recs = engine.recommend_for_user(u_idx, model_name=m_name, top_k=top_k)
                for _, r in recs.iterrows():
                    render_course_card(r, show_alpha=(m_name == "Adaptive-Hybrid"), show_gt=show_gt)

    # -------------------------------------------------------------------------
    # TAB 2: TÌM KIẾM THEO NHU CẦU TIẾNG VIỆT (ZERO-HISTORY)
    # -------------------------------------------------------------------------
    with tab_search:
        if "q_text" not in st.session_state:
            st.session_state["q_text"] = "Phân tích dữ liệu với Excel và Power BI cho người mới"

        q_col, f_cat, f_price, f_dur = st.columns([2.3, 1.0, 0.85, 0.85], gap="medium")
        query_text = q_col.text_input(
            "Mô tả nhu cầu học tập (tiếng Việt tự do)",
            value=st.session_state["q_text"],
            placeholder="Ví dụ: muốn học thiết kế Canva và làm video bán hàng...",
        )
        cats = ["Tất cả"] + sorted(engine.bundle.courses["primary_category"].dropna().astype(str).unique().tolist())
        cat_f = f_cat.selectbox("Danh mục", cats)
        price_f = f_price.selectbox(
            "Học phí tối đa",
            options=[0, 300_000, 500_000, 800_000, 1_500_000],
            format_func=lambda v: "Không giới hạn" if v == 0 else f"<= {fmt_vnd(v)}",
        )
        dur_f = f_dur.selectbox(
            "Thời lượng tối đa",
            options=[0.0, 3.0, 6.0, 12.0, 25.0],
            format_func=lambda v: "Không giới hạn" if v == 0 else f"<= {v:.0f} giờ",
        )

        presets = [
            "Excel và Power BI phân tích dữ liệu",
            "Quảng cáo Facebook Ads và TikTok bán hàng",
            "Tiếng Anh giao tiếp đi làm và IELTS",
            "Thiết kế Photoshop, Canva, dựng video",
        ]
        pcols = st.columns(len(presets), gap="small")
        for i, p_txt in enumerate(presets):
            if pcols[i].button(p_txt, key=f"p_{i}", use_container_width=True):
                st.session_state["q_text"] = p_txt
                st.rerun()

        st.markdown("")
        if query_text.strip():
            q_res = engine.search_by_query(
                query_text,
                top_k=top_k,
                category=cat_f,
                max_price_vnd=float(price_f) if price_f > 0 else None,
                max_duration_hours=float(dur_f) if dur_f > 0 else None,
            )
            if q_res.empty:
                st.info("Không có khóa học nào khớp bộ lọc hiện tại. Hãy thử nới lỏng điều kiện lọc.")
            else:
                st.markdown(f"**Kết quả phù hợp nhất (Top-{len(q_res)})**")
                for _, r in q_res.iterrows():
                    render_course_card(r, show_alpha=False, show_gt=False, reason_prefix="Mô tả ngắn")

    # -------------------------------------------------------------------------
    # TAB 3: SO SÁNH MÔ HÌNH TRỰC TIẾP
    # -------------------------------------------------------------------------
    with tab_arena:
        a1, a2, a3 = st.columns([0.95, 1.25, 1.8], gap="medium")
        agrp = a1.selectbox("Nhóm người học", ["Warm (>= 3 khóa)", "User Cold-Start (1 khóa)"], key="a_grp")
        asamples = engine.get_sample_users(group="warm" if "Warm" in agrp else "cold", limit=120)
        au_idx, au_id, _ = a2.selectbox(
            "Chọn tài khoản mẫu",
            options=asamples,
            format_func=lambda x: f"{x[1]} ({x[2]} khóa)",
            key="a_usr",
        )
        default_m = [m for m in ["Popularity", "Ebbinghaus-Cluster-CF", "Adaptive-Hybrid"] if m in engine.available_models]
        if len(default_m) < 2:
            default_m = engine.available_models[: min(3, len(engine.available_models))]
        picked = a3.multiselect(
            "Chọn 2–3 mô hình đặt cạnh nhau",
            options=engine.available_models,
            default=default_m,
            max_selections=3,
        )

        hidden_gt = engine.test_warm_gt.get(au_idx, set()) | engine.test_ucold_gt.get(au_idx, set())
        if show_gt and hidden_gt:
            gt_str = " | ".join(engine.bundle.courses.iloc[i]["title"] for i in sorted(hidden_gt))
            st.markdown(f'<div class="gt-banner"><b>Khóa thật trong Test ẩn của {html.escape(au_id)}:</b> {html.escape(gt_str)}</div>', unsafe_allow_html=True)

        st.markdown("")
        if picked:
            cols = st.columns(len(picked), gap="medium")
            for col, m_name in zip(cols, picked):
                with col:
                    st.markdown(f"**Mô hình: `{m_name}`**")
                    df_rec = engine.recommend_for_user(au_idx, model_name=m_name, top_k=min(top_k, 10))
                    for _, r in df_rec.iterrows():
                        render_arena_card(r, show_gt=show_gt)


if __name__ == "__main__":
    main()
