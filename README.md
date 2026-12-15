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
│   ├── 01_eda_and_preprocessing.ipynb   # EDA, lọc seeding/bot, tách từ pyvi, chia tập & tạo KG
│   └── colab_scrapers/                  # Bản notebook scraper chạy trên Colab
├── src/
│   ├── data/                            # Scripts cào dữ liệu local & kiểm toán EDA
│   ├── features/                        # TF-IDF & Vietnamese Sentence Embeddings
│   ├── models/
│   │   ├── collaborative/               # User-KNN, Item-KNN, BPR-MF, NCF, LightGCN, Ebbinghaus-CF
│   │   ├── content_based/               # TF-IDF CBF, Vietnamese Bi-Encoder, BGE-M3 CBF
│   │   └── graph_based/                 # KGCN-UP & S-KGCN-UP+ trên đồ thị tri thức Unica
│   └── evaluation/                      # Full-ranking evaluator (HR/Precision/Recall/NDCG/AUC/ILD/Coverage)
├── experiments/
│   ├── configs/                         # Cấu hình thực nghiệm
│   └── results/                         # Bảng kết quả raw từ thực nghiệm Kaggle
├── artifacts/                           # Embeddings & precomputed scores từ Kaggle cho Demo
├── app/                                 # Ứng dụng minh họa Streamlit (User-based & Query-based)
├── reports/
│   ├── figures/                         # Biểu đồ EDA & so sánh mô hình (PNG độ phân giải cao)
│   ├── tables/                          # Bảng tổng hợp đưa vào báo cáo ACL
│   └── paper/                           # Báo cáo cuối kỳ định dạng ACL (LaTeX & PDF)
├── tests/                               # Unit tests cơ bản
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

# 3. Kiểm toán nhanh dữ liệu raw
python -u src/data/eda_audit.py

# 4. Chạy lại EDA, tiền xử lý, chia tập & dựng Knowledge Graph
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_preprocessing.ipynb
```
