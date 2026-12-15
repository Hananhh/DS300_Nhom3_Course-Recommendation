# DS300 – Nhóm 3: Hệ thống Khuyến nghị Khóa học Trực tuyến trên Nền tảng Unica

Đồ án môn học **DS300 – Hệ khuyến nghị**: Xây dựng, so sánh và đánh giá toàn diện các phương pháp khuyến nghị khóa học trực tuyến tiếng Việt trên bộ dữ liệu tự thu thập từ [Unica.vn](https://unica.vn), kết hợp kế thừa & cải tiến từ 2 công trình tham khảo:
- **KGCN-UP** (*Knowledge graph convolutional networks with user preferences for course recommendation*, Scientific Reports – Q1, 08/2025).
- **Ebbinghaus Dynamic Hybrid CF** (*Personalized Hybrid Recommendation Algorithm for MOOCs Based on Learners' Dynamic Preferences and Multidimensional Capabilities*, Applied Sciences – Q2, 04/2023).

## Cấu trúc thư mục

```text
DS300_Nhom3_Course-Recommendation/
├── data/
│   ├── external/                        # Tài nguyên chuẩn bên ngoài
│   │   └── vietnamese-stopwords-dash.txt # 1.942 stopwords tiếng Việt chuẩn (stopwords/vietnamese-stopwords)
│   ├── raw/                             # Dữ liệu thô cào từ 14 danh mục Unica
│   │   ├── unica_courses.csv            # 2.085 khóa học (giá, giảng viên, rating, URL)
│   │   ├── unica_courses_detail.csv     # Chi tiết từng khóa (mô tả, mục tiêu, mục lục, số học viên)
│   │   ├── unica_courses_full.csv       # Bảng gộp listing + detail (đầu vào cho tiền xử lý)
│   │   └── unica_reviews.csv            # 12.075 đánh giá thô (tên, 1–5 sao, nhận xét, ngày)
│   ├── processed/                       # Dữ liệu sạch & các tập chia cho thực nghiệm
│   │   ├── courses_clean.csv            # 2.084 khóa học sạch + 3 cột văn bản (có tách từ pyvi)
│   │   ├── interactions_clean.csv       # 9.022 tương tác sạch (bỏ NaN rating, seeding/bot, P99.5 spam)
│   │   ├── train_main.csv               # Tập train chính (6.889 tương tác) cho Warm & User Cold-Start
│   │   ├── val_warm.csv                 # Tập validation Warm (516 users >= 3 khóa, khóa kế cuối)
│   │   ├── test_warm.csv                # Tập test Warm (516 users >= 3 khóa, khóa cuối cùng)
│   │   ├── test_user_cold.csv           # Tập test User Cold-Start (739 users có 1 khóa train)
│   │   ├── train_for_item_cold.csv      # Tập train đã ẩn 15% khóa học (6.289 dòng) cho Item Cold-Start
│   │   ├── test_item_cold.csv           # Tập test Item Cold-Start (176 dòng trên 119 khóa mới)
│   │   ├── unica_kg_triples.csv         # Đồ thị tri thức Unica (18.746 cạnh, 4.921 nút) cho KGCN-UP
│   │   ├── cleaning_funnel.csv          # Số liệu qua 5 bước lọc nhiễu
│   │   ├── split_summary.csv            # Thống kê số dòng/user/khóa của các tập chia
│   │   └── dataset_stats.json           # Chỉ số tóm tắt nhanh của bộ dữ liệu sạch
│   └── README.md                        # Chi tiết schema & thống kê dữ liệu
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb     # EDA, lọc seeding/bot, tách từ pyvi, chia tập & tạo KG
│   ├── 02_design_decisions_and_tuning.ipynb # Phân tích trực quan căn cứ kế thừa 2 bài báo & tune val_warm
│   └── 03_kaggle_experiments.ipynb        # Thực nghiệm 14 mô hình (Warm, Cold-Start, 4 Ablation, Wilcoxon) trên Kaggle GPU
├── src/
│   ├── utils.py                         # Cố định seed, nạp DatasetBundle, đường cong Ebbinghaus
│   ├── data/                            # Scripts cào dữ liệu local & kiểm toán EDA
│   ├── features/
│   │   └── text_features.py             # TF-IDF, VN Bi-Encoder, BGE-M3, PhoBERT-Sentiment (Train-only), Semantic KG
│   ├── models/
│   │   ├── base.py                      # Giao diện trừu tượng BaseRecommender
│   │   ├── baselines.py                 # Popularity baseline
│   │   ├── collaborative/               # User-KNN, Item-KNN, BPR-MF, NCF, LightGCN, Ebbinghaus-Cluster-CF
│   │   ├── content_based/               # ContentBasedRecommender (TF-IDF, VN Bi-Encoder, BGE-M3)
│   │   ├── graph_based/                 # KGCN-UP (Bài báo 1) & S-KGCN-UP+ (Cải tiến của nhóm)
│   │   └── hybrid.py                    # Adaptive-Hybrid & Two-Stage-Hybrid
│   ├── evaluation/
│   │   └── metrics.py                   # Full-ranking evaluator (HR/Recall/Precision/NDCG/MRR/AUC/Coverage/ILD/Novelty + Wilcoxon)
│   └── recommendation/
│       └── demo_engine.py               # Điều phối 14 mô hình, giải thích KG/BGE-M3 & tìm kiếm tiếng Việt cho Demo
├── experiments/
│   ├── configs/                         # Cấu hình thực nghiệm
│   └── results/                         # Bảng kết quả raw từ thực nghiệm Kaggle
├── artifacts/                           # Embeddings & checkpoint nhẹ từ Kaggle cho Demo
├── app/
│   └── streamlit_app.py                 # Ứng dụng minh họa Streamlit 3 tab (Cá nhân hóa, Tìm kiếm, So sánh mô hình)
├── reports/
│   ├── figures/                         # Biểu đồ EDA & so sánh mô hình (PNG 300 DPI)
│   ├── tables/                          # Bảng tổng hợp đưa vào báo cáo ACL
│   └── paper/                           # Báo cáo cuối kỳ định dạng ACL (LaTeX & PDF)
├── tests/
│   └── test_pipeline.py                 # Kiểm thử độ đo, chống rò rỉ dữ liệu & toàn bộ pipeline mô hình
├── docs/
│   ├── PROJECT_DOCUMENTATION.md         # Tài liệu mô tả chi tiết lộ trình 6 giai đoạn, kỹ thuật, công cụ & trích dẫn
│   └── architecture_pipeline.drawio     # Sơ đồ kiến trúc Draw.io 2 trang (End-to-End Pipeline & S-KGCN-UP+ Hybrid)
├── requirements.txt
└── .gitignore
```

## Tóm tắt Bộ dữ liệu
- **Khóa học sạch:** `2.084` khóa (14 danh mục, 970 giảng viên), đã lọc emoji/URL và tách từ tiếng Việt bằng `pyvi`.
- **Tương tác sạch:** `9.022` tương tác trên `5.910` người dùng (độ nhất quán cùng danh mục `22,99%` = gấp `2,32×` ngẫu nhiên), độ thưa `99,93%`.
- **Đồ thị tri thức:** `18.746` bộ ba, `4.921` thực thể (5 loại quan hệ; stopwords chuẩn + `ViPosTagger` + `qcut`).

## Hướng dẫn nhanh

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. (Tùy chọn) Chạy lại crawler thu thập dữ liệu Unica
python -u src/data/scrape_listing.py
python -u src/data/scrape_details_reviews.py --workers 3

# 3. Chạy lại EDA, tiền xử lý, chia tập & dựng Knowledge Graph
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_preprocessing.ipynb

# 4. Chạy phân tích trực quan quyết định thiết kế & tune siêu tham số CPU trên val_warm
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_design_decisions_and_tuning.ipynb

# 5. Chạy bộ kiểm thử pipeline & mô hình tại máy local
python tests/test_pipeline.py

# 6. Chạy full thực nghiệm 14 mô hình + 4 Ablation trên Kaggle GPU
# Upload notebooks/03_kaggle_experiments.ipynb lên Kaggle (bật GPU T4/P100 + Internet ON) -> Run All
# Tải kaggle_outputs.zip và giải nén vào thư mục gốc của repo

# 7. Khởi chạy ứng dụng minh họa Streamlit (3 tab)
streamlit run app/streamlit_app.py
```
