# DS300 – Nhóm 3: Hệ thống Khuyến nghị Khóa học Trực tuyến trên Nền tảng Unica

Đồ án môn học **DS300 – Hệ khuyến nghị**: Xây dựng, so sánh và đánh giá toàn diện các phương pháp khuyến nghị khóa học trực tuyến tiếng Việt trên bộ dữ liệu tự thu thập từ [Unica.vn](https://unica.vn), kết hợp kế thừa & cải tiến từ 2 công trình tham khảo:
- **KGCN-UP** (*Knowledge graph convolutional networks with user preferences for course recommendation*, Scientific Reports – Q1, 08/2025).
- **Ebbinghaus Dynamic Hybrid CF** (*Personalized Hybrid Recommendation Algorithm for MOOCs Based on Learners' Dynamic Preferences and Multidimensional Capabilities*, Applied Sciences – Q2, 04/2023).

## Cấu trúc thư mục

```text
DS300_Nhom3_Course-Recommendation/
├── data/
│   ├── raw/                     # Dữ liệu thô cào từ Unica (2.085 khóa, 12.075 reviews)
│   ├── processed/               # Dữ liệu sạch, tập train/val/test, cold-start & KG triples
│   └── README.md                # Chi tiết schema & thống kê dữ liệu
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb   # EDA, kiểm toán bot/seeding, chia tập & tạo KG
│   └── colab_scrapers/                  # Bản notebook scraper chạy trên Colab
├── src/
│   ├── data/                    # Scripts cào dữ liệu local & kiểm toán EDA
│   ├── features/                # TF-IDF & Vietnamese Sentence Embeddings
│   ├── models/
│   │   ├── collaborative/       # User-KNN, Item-KNN, BPR-MF, NCF, Ebbinghaus-Cluster-CF
│   │   ├── content_based/       # TF-IDF CBF, Vietnamese Bi-Encoder CBF
│   │   └── graph_based/         # KGCN-UP trên đồ thị tri thức Unica
│   └── evaluation/              # Full-ranking evaluator (Precision/Recall/NDCG/HR/AUC/ILD/Coverage)
├── experiments/
│   ├── configs/                 # Cấu hình thực nghiệm
│   └── results/                 # Bảng kết quả raw từ thực nghiệm Kaggle
├── artifacts/                   # Embeddings & precomputed scores từ Kaggle cho Demo
├── app/                         # Ứng dụng minh họa Streamlit (User-based & Query-based)
├── reports/
│   ├── figures/                 # Biểu đồ EDA & so sánh mô hình (PNG độ phân giải cao)
│   ├── tables/                  # Bảng tổng hợp đưa vào báo cáo ACL
│   └── paper/                   # Báo cáo cuối kỳ định dạng ACL (LaTeX & PDF)
├── tests/                       # Unit tests cơ bản
├── requirements.txt
└── .gitignore
```

## Tóm tắt Bộ dữ liệu Hiện tại
- **Khóa học sạch:** `2.084` khóa phủ **14 danh mục**, **970 giảng viên**, `0%` thiếu mô tả & mục lục chương.
- **Tương tác sạch:** `9.079` tương tác trên `5.940` người dùng (`1.329` user $\ge 2$ khóa, `540` user $\ge 3$ khóa), độ thưa `99.93%`.
- **Kịch bản đánh giá:** Warm Temporal Leave-One-Out (`518` val / `518` test), User Cold-Start (`747` test), Item Cold-Start (`179` test trên `123` khóa mới).
- **Đồ thị tri thức Unica:** `18.756` triples, `4.200` entities (5 loại quan hệ).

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
