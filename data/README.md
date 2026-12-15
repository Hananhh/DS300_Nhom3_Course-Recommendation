# Dữ liệu Khóa học Trực tuyến Unica (DS300 – Nhóm 3)

Dữ liệu được thu thập trực tiếp từ nền tảng giáo dục trực tuyến [Unica.vn](https://unica.vn) trên **14 danh mục chính** bằng Selenium (`src/data/scrape_listing.py` và `src/data/scrape_details_reviews.py`).

## 1. Dữ liệu thô (`data/raw/`)
- `unica_courses.csv`: **2.085** khóa học duy nhất phủ 14 danh mục (100% link `href` thật, tiêu đề, giảng viên, giá, thời lượng, số bài giảng, rating trung bình, số lượt đánh giá).
- `unica_courses_detail.csv`: Mô tả ngắn, mô tả dài, mục tiêu học tập (`learning_outcomes`), số học viên (`course_students`), thống kê giảng viên, mục lục chương (`chapter_toc`). Tỷ lệ thu thập thành công: **2.084 / 2.085 (99.95%)**.
- `unica_courses_full.csv`: Bảng hợp nhất giữa `unica_courses.csv` và `unica_courses_detail.csv`.
- `unica_reviews.csv`: **12.075** đánh giá (gồm `8.436` đánh giá có văn bản + `3.639` lượt chỉ chấm sao, điểm thật 1–5 sao, 100% ngày đánh giá hợp lệ từ 2016–2026).

## 2. Dữ liệu sau tiền xử lý (`data/processed/`)
Được sinh hoàn toàn tự động và tái lập từ `notebooks/01_eda_and_preprocessing.ipynb`:
- `courses_clean.csv`: **2.084** khóa học đã chuẩn hóa thuộc tính số, lọc emoji/boilerplate và 3 cột văn bản (`text_title_short`, `text_full`, `text_segmented` tách từ bằng `pyvi`).
- `interactions_clean.csv`: **9.079** tương tác sạch trên **5.940** người dùng và **1.630** khóa học (đã loại tài khoản seeding/hệ thống như `thanh bình`, `unica`, mẫu câu chúc mừng hệ thống, tên 1 từ và burst-spam $\ge 8$ review/ngày). Độ nhất quán cùng danh mục của người dùng đạt **23.0%** (gấp **2.32×** ngẫu nhiên `9.92%`).
- Bộ chia tập thực nghiệm (Positive Implicit Feedback `rating >= 4`, Temporal Leave-One-Out):
  - `train_main.csv` (`6.934` dòng), `val_warm.csv` (`518` users), `test_warm.csv` (`518` users).
  - `test_user_cold.csv` (`747` users có đúng 2 khóa: khóa 1 trong train, khóa 2 để test).
  - `train_for_item_cold.csv` (`6.365` dòng) & `test_item_cold.csv` (`179` dòng trên `123` khóa học mới ẩn hoàn toàn khỏi train).
- `unica_kg_triples.csv`: Đồ thị tri thức Unica gồm **18.756 bộ ba** và **4.740 thực thể** với 5 loại quan hệ (`taught_by`, `belongs_to`, `has_keyword` tách từ bằng `pyvi`, `has_price_tier`, `has_duration_tier`).
- `cleaning_funnel.csv`, `split_summary.csv`, `dataset_stats.json`: Bảng thống kê và tóm tắt dùng trực tiếp cho báo cáo ACL.
