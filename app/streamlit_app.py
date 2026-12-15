"""Ứng dụng minh họa Hệ thống Khuyến nghị Khóa học Unica (DS300 – Nhóm 3).

Chạy ứng dụng từ thư mục gốc của repo:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.recommendation.demo_engine import UnicaDemoEngine


st.set_page_config(
    page_title="Unica Course Recommender – DS300 Nhóm 3",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .course-card {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
        background-color: #ffffff;
    }
    .course-card-hit {
        border: 2px solid #16a34a;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
        background-color: #f0fdf4;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-cat { background: #e0f2fe; color: #0369a1; }
    .badge-hit { background: #dcfce7; color: #15803d; }
    .badge-alpha { background: #fef3c7; color: #92400e; }
    .reason-text { color: #475569; font-size: 0.88rem; margin-top: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp dữ liệu Unica, KG và các mô hình khuyến nghị...")
def load_engine() -> UnicaDemoEngine:
    return UnicaDemoEngine(REPO_ROOT)


def fmt_vnd(val: float) -> str:
    if val <= 0:
        return "Miễn phí / Chưa cập nhật"
    return f"{int(round(val)):,}".replace(",", ".") + "đ"


def render_course_card(row: pd.Series, show_alpha: bool = False, show_gt_badge: bool = False) -> None:
    is_hit = bool(row.get("is_hidden_gt", False)) and show_gt_badge
    card_cls = "course-card-hit" if is_hit else "course-card"
    title = str(row["title"])
    url = str(row.get("url", ""))
    title_html = f'<a href="{url}" target="_blank" style="text-decoration:none;color:#0f172a;font-weight:700;">#{int(row["rank"])}. {title}</a>' if url else f'<b>#{int(row["rank"])}. {title}</b>'

    badges = [f'<span class="badge badge-cat">{row["category"]}</span>']
    if is_hit:
        badges.append('<span class="badge badge-hit">TRÚNG KHÓA TEST ẨN</span>')
    if show_alpha and pd.notna(row.get("alpha_graph")):
        a = float(row["alpha_graph"])
        badges.append(
            f'<span class="badge badge-alpha">Trọng số 2 chiều: {a*100:.0f}% Đồ thị · {(1-a)*100:.0f}% BGE-M3</span>'
        )

    meta = (
        f"👨‍🏫 {row['teacher']} &nbsp;|&nbsp; "
        f"💰 {fmt_vnd(float(row['price_vnd']))} &nbsp;|&nbsp; "
        f"⏱️ {float(row['duration_hours']):.1f} giờ &nbsp;|&nbsp; "
        f"⭐ {float(row['rating']):.1f} &nbsp;|&nbsp; "
        f"📈 Điểm: `{float(row['score']):.3f}`"
    )
    reason_line = str(row.get("reasons", "") or row.get("short_desc", ""))

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div style="margin-bottom:4px;">{title_html}</div>
            <div style="margin-bottom:6px;">{''.join(badges)}</div>
            <div style="font-size:0.86rem;color:#334155;">{meta}</div>
            {f'<div class="reason-text">💡 {reason_line}</div>' if reason_line else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    engine = load_engine()

    # --- Sidebar: Trạng thái hệ thống & tùy chọn chung ---
    with st.sidebar:
        st.title("🎓 Unica RecSys")
        st.caption("DS300 – Nhóm 3 | Adaptive-Hybrid (S-KGCN-UP+ & BGE-M3)")
        st.divider()

        top_k = st.slider("Số khóa gợi ý (Top-K)", min_value=5, max_value=20, value=8, step=1)
        st.metric("Tổng khóa học sạch", f"{engine.bundle.n_items:,}")
        st.metric("Mô hình đã nạp sẵn", f"{len(engine.available_models)} / 14")

        if engine.hybrid_uses_skgcn:
            st.success("Đang chạy Adaptive-Hybrid chuẩn (S-KGCN-UP+ & BGE-M3).")
        else:
            st.info(
                "Đang ở chế độ nhẹ (chưa có checkpoint `s_kgcn_up_checkpoint.pt`). "
                "Giải nén `kaggle_outputs.zip` vào gốc repo rồi bấm Rerun để tự mở khóa đủ 14 mô hình."
            )

        with st.expander("Danh sách mô hình khả dụng", expanded=False):
            for m_name in engine.available_models:
                st.write(f"- `{m_name}`")

    st.header("Hệ thống Khuyến nghị Khóa học Trực tuyến Unica")
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎯 Gợi ý Cá nhân hóa & Giải thích",
            "🔍 Tìm kiếm Nhu cầu Tiếng Việt",
            "⚔️ Đấu trường So sánh Mô hình",
            "📊 Kết quả Thực nghiệm",
        ]
    )

    # =========================================================================
    # TAB 1: GỢI Ý CÁ NHÂN HÓA + GIẢI THÍCH (WARM / USER COLD-START / GIẢ LẬP)
    # =========================================================================
    with tab1:
        col_mode, col_model = st.columns([2, 1])
        with col_mode:
            user_mode = st.radio(
                "Chọn kịch bản người học",
                ["Người học Warm (>= 3 khóa)", "User Cold-Start (chỉ có 1 khóa)", "Giả lập người học mới (tự chọn khóa)"],
                horizontal=True,
            )
        with col_model:
            selected_model = st.selectbox(
                "Mô hình gợi ý",
                engine.available_models,
                index=0,
                disabled=(user_mode == "Giả lập người học mới (tự chọn khóa)"),
            )

        if user_mode == "Giả lập người học mới (tự chọn khóa)":
            course_labels = [
                f"{i} | [{r['primary_category']}] {r['title']}"
                for i, r in engine.bundle.courses.iterrows()
            ]
            chosen = st.multiselect(
                "Chọn 1–5 khóa học bạn quan tâm hoặc đã học:",
                options=list(range(len(course_labels))),
                default=[0, 10],
                format_func=lambda idx: course_labels[idx],
                max_selections=5,
            )
            if chosen:
                recs = engine.recommend_from_custom_courses(chosen, top_k=top_k)
                st.subheader(f"Top-{len(recs)} khóa học gợi ý theo sở thích vừa chọn (BGE-M3 + Giải thích KG)")
                for _, row in recs.iterrows():
                    render_course_card(row, show_alpha=False, show_gt_badge=False)
            else:
                st.warning("Hãy chọn ít nhất 1 khóa học để hệ thống tạo gợi ý.")
        else:
            grp_key = "warm" if "Warm" in user_mode else "cold"
            samples = engine.get_sample_users(group=grp_key, limit=100)
            chosen_sample = st.selectbox(
                "Chọn tài khoản người học mẫu từ tập dữ liệu Unica:",
                options=samples,
                format_func=lambda x: f"{x[1]} (đã học {x[2]} khóa trong Train)",
            )
            u_idx, u_id, n_hist = chosen_sample

            hist_indices = sorted(engine.train_history.get(u_idx, set()))
            with st.expander(f"📚 Lịch sử học tập trong Train của '{u_id}' ({len(hist_indices)} khóa)", expanded=True):
                hist_df = engine.bundle.courses.iloc[hist_indices][["title", "primary_category", "teacher", "price_vnd"]].copy()
                hist_df["price_vnd"] = hist_df["price_vnd"].apply(lambda v: fmt_vnd(float(v)) if pd.notna(v) else "")
                hist_df.columns = ["Tên khóa học", "Danh mục", "Giảng viên", "Giá"]
                st.dataframe(hist_df, use_container_width=True, hide_index=True)

            show_gt_t1 = st.checkbox("Đối chiếu với khóa thật trong tập Test ẩn", value=False, key="gt_t1")
            recs = engine.recommend_for_user(u_idx, model_name=selected_model, top_k=top_k)
            st.subheader(f"Top-{len(recs)} gợi ý bằng `{selected_model}`")
            for _, row in recs.iterrows():
                render_course_card(
                    row,
                    show_alpha=(selected_model == "Adaptive-Hybrid"),
                    show_gt_badge=show_gt_t1,
                )

    # =========================================================================
    # TAB 2: TÌM KIẾM THEO NHU CẦU TIẾNG VIỆT TỰ DO (ZERO-HISTORY)
    # =========================================================================
    with tab2:
        st.caption("Kết hợp tách từ tiếng Việt `pyvi` (TF-IDF) và mở rộng ngữ nghĩa bằng không gian vector `BGE-M3` (<20ms trên CPU).")

        sample_queries = [
            "Phân tích dữ liệu với Excel và Power BI cho người mới bắt đầu",
            "Chạy quảng cáo Facebook Ads và bán hàng online thực chiến",
            "Luyện giao tiếp tiếng Anh đi làm và phát âm chuẩn",
            "Thiết kế đồ họa Photoshop, Canva và dựng video ngắn",
        ]
        q_cols = st.columns(len(sample_queries))
        if "demo_query" not in st.session_state:
            st.session_state["demo_query"] = sample_queries[0]
        for idx, sq in enumerate(sample_queries):
            if q_cols[idx].button(sq[:34] + "…", key=f"sq_{idx}", use_container_width=True):
                st.session_state["demo_query"] = sq

        query_text = st.text_input(
            "Mô tả mục tiêu học tập của bạn bằng tiếng Việt:",
            value=st.session_state["demo_query"],
        )

        f1, f2, f3 = st.columns(3)
        cats = ["Tất cả"] + sorted(engine.bundle.courses["primary_category"].dropna().astype(str).unique().tolist())
        cat_filter = f1.selectbox("Lọc theo danh mục", cats)
        price_limit = f2.selectbox(
            "Ngân sách tối đa",
            options=[0, 300_000, 500_000, 800_000, 1_500_000],
            format_func=lambda v: "Không giới hạn" if v == 0 else f"<= {fmt_vnd(v)}",
        )
        dur_limit = f3.selectbox(
            "Thời lượng tối đa",
            options=[0.0, 3.0, 6.0, 12.0, 25.0],
            format_func=lambda v: "Không giới hạn" if v == 0 else f"<= {v:.0f} giờ",
        )

        if query_text.strip():
            res_q = engine.search_by_query(
                query_text,
                top_k=top_k,
                category=cat_filter,
                max_price_vnd=float(price_limit) if price_limit > 0 else None,
                max_duration_hours=float(dur_limit) if dur_limit > 0 else None,
            )
            if res_q.empty:
                st.warning("Không tìm thấy khóa học nào khớp điều kiện lọc. Hãy thử nới lỏng bộ lọc hoặc đổi từ khóa.")
            else:
                st.subheader(f"Tìm thấy Top-{len(res_q)} khóa học phù hợp nhất")
                for _, row in res_q.iterrows():
                    render_course_card(row, show_alpha=False, show_gt_badge=False)

    # =========================================================================
    # TAB 3: ĐẤU TRƯỜNG SO SÁNH MÔ HÌNH TRỰC TIẾP (LIVE MODEL ARENA)
    # =========================================================================
    with tab3:
        st.caption("Đặt 2–3 mô hình cạnh nhau trên cùng một người học để quan sát trực tiếp sự khác biệt về độ liên quan và độ đa dạng.")
        a1, a2 = st.columns([1, 2])
        arena_grp = a1.radio("Nhóm người học", ["Warm (>=3 khóa)", "User Cold-Start (1 khóa)"], key="arena_grp")
        arena_samples = engine.get_sample_users(group="warm" if "Warm" in arena_grp else "cold", limit=100)
        arena_user = a2.selectbox(
            "Chọn người học để so sánh:",
            options=arena_samples,
            format_func=lambda x: f"{x[1]} ({x[2]} khóa Train)",
            key="arena_user",
        )
        au_idx, au_id, _ = arena_user

        default_arena = [m for m in ["Popularity", "Ebbinghaus-Cluster-CF", "Adaptive-Hybrid"] if m in engine.available_models]
        if len(default_arena) < 2:
            default_arena = engine.available_models[: min(3, len(engine.available_models))]
        chosen_models = st.multiselect(
            "Chọn 2–3 mô hình đặt cạnh nhau:",
            options=engine.available_models,
            default=default_arena,
            max_selections=3,
        )

        hidden_gt = engine.test_warm_gt.get(au_idx, set()) | engine.test_ucold_gt.get(au_idx, set())
        show_gt_arena = st.checkbox("Hiển thị đáp án khóa thật trong tập Test ẩn", value=True, key="gt_arena")
        if show_gt_arena and hidden_gt:
            gt_titles = [engine.bundle.courses.iloc[i]["title"] for i in sorted(hidden_gt)]
            st.success("🎯 Khóa học thật người học đã chọn ở tương lai (Test ẩn): **" + " | ".join(gt_titles) + "**")

        if chosen_models:
            cols = st.columns(len(chosen_models))
            for col, m_name in zip(cols, chosen_models):
                with col:
                    st.markdown(f"### `{m_name}`")
                    df_rec = engine.recommend_for_user(au_idx, model_name=m_name, top_k=min(top_k, 10))
                    for _, row in df_rec.iterrows():
                        render_course_card(row, show_alpha=(m_name == "Adaptive-Hybrid"), show_gt_badge=show_gt_arena)

    # =========================================================================
    # TAB 4: DASHBOARD KẾT QUẢ THỰC NGHIỆM & BIỂU ĐỒ
    # =========================================================================
    with tab4:
        res_files = {
            "Warm Temporal LOO (test_warm)": engine.results_dir / "test_warm_results.csv",
            "User Cold-Start (test_user_cold)": engine.results_dir / "test_user_cold_results.csv",
            "Item Cold-Start (test_item_cold)": engine.results_dir / "test_item_cold_results.csv",
            "Kiểm định thống kê Wilcoxon": engine.results_dir / "wilcoxon_tests.csv",
            "Ablation 1 – KGCN-UP Hops": engine.results_dir / "ablation1_kgcn_hops.csv",
            "Ablation 2 – Thành phần S-KGCN-UP+": engine.results_dir / "ablation2_skgcn_components.csv",
            "Ablation 3 – Độ nhạy alpha_max": engine.results_dir / "ablation3_hybrid_alpha.csv",
            "Ablation 4 – Biểu diễn văn bản": engine.results_dir / "ablation4_content_repr.csv",
        }
        available_tables = {k: p for k, p in res_files.items() if p.exists()}

        if available_tables:
            t_choice = st.selectbox("Chọn bảng kết quả thực nghiệm:", list(available_tables.keys()))
            df_show = pd.read_csv(available_tables[t_choice])
            if "NDCG@10" in df_show.columns:
                df_show = df_show.sort_values("NDCG@10", ascending=False)
            st.dataframe(df_show, use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có bảng kết quả mới trong `experiments/results/` (sẽ tự hiện ngay khi giải nén `kaggle_outputs.zip`).")

        st.divider()
        st.subheader("Biểu đồ phân tích quyết định & thực nghiệm (300 DPI)")
        pngs = sorted(engine.figures_dir.glob("*.png"))
        if pngs:
            fig_pick = st.selectbox("Chọn biểu đồ để xem:", [p.name for p in pngs])
            st.image(str(engine.figures_dir / fig_pick), use_container_width=True)
        else:
            st.info("Chưa có biểu đồ trong `reports/figures/`.")


if __name__ == "__main__":
    main()
