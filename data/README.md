# Dữ liệu Khóa học Trực tuyến Unica (DS300 – Nhóm 3)

Dữ liệu được thu thập trực tiếp từ nền tảng giáo dục trực tuyến [Unica.vn](https://unica.vn) trên **14 danh mục chính** bằng Selenium (`src/data/scrape_listing.py` và `src/data/scrape_details_reviews.py`).

## 1. Dữ liệu thô (`data/raw/`)
- `unica_courses.csv`: **2.085** khóa học duy nhất phủ 14 danh mục (100% link `href` thật, tiêu đề, giảng viên, giá, thời lượng, số bài giảng, rating trung bình, số lượt đánh giá).
- `unica_courses_detail.csv`: Mô tả ngắn, mô tả dài, mục tiêu học tập (`learning_outcomes`), số học viên (`course_students`), thống kê giảng viên, mục lục chương (`chapter_toc`). Tỷ lệ thu thập thành công: **2.084 / 2.085 (99.95%)**.
- `unica_courses_full.csv`: Bảng hợp nhất giữa `unica_courses.csv` và `unica_courses_detail.csv`.
- `unica_reviews.csv`: **12.075** đánh giá (gồm `8.436` đánh giá có văn bản + `3.639` lượt chỉ chấm sao, điểm thật 1–5 sao, 100% ngày đánh giá hợp lệ từ 2016–2026).

## 2. Tài nguyên ngoài (`data/external/`)
- `vietnamese-stopwords-dash.txt`: Bộ **1.942** stopwords tiếng Việt chuẩn dạng tách gạch dưới (nguồn: `github.com/stopwords/vietnamese-stopwords`).

## 3. Dữ liệu sau tiền xử lý (`data/processed/`)
Được sinh hoàn toàn tự động và tái lập từ `notebooks/01_eda_and_preprocessing.ipynb`:
- `courses_clean.csv`: **2.084** khóa học đã chuẩn hóa thuộc tính số, chia tam phân vị (`price_tier`, `duration_tier`), lọc emoji/boilerplate và 3 cột văn bản (`text_title_short`, `text_full`, `text_segmented` tách từ bằng `pyvi`).
- `interactions_clean.csv`: **9.022** tương tác sạch trên **5.910** người dùng và **1.573** khóa học (đã bỏ dòng thiếu `review_rating`, lọc tài khoản seeding/hệ thống, tên 1 từ và ngoại lai burst-spam `> P99.5 = 7` review/ngày). Độ nhất quán cùng danh mục của người dùng đạt **22,99%** (gấp **2,32×** ngẫu nhiên `9,92%`).
- Bộ chia tập thực nghiệm (Positive Implicit Feedback `review_rating >= 4`, Temporal Leave-One-Out + tie-break cố định `seed=42`):
  - `train_main.csv` (`6.889` dòng), `val_warm.csv` (`516` users), `test_warm.csv` (`516` users).
  - `test_user_cold.csv` (`739` users có đúng 1 khóa train, dự đoán khóa thứ 2).
  - `train_for_item_cold.csv` (`6.289` dòng) & `test_item_cold.csv` (`176` dòng trên `119` khóa học mới ẩn hoàn toàn khỏi train).
- `unica_kg_triples.csv`: Đồ thị tri thức Unica gồm **18.746 bộ ba** và **4.921 thực thể** với 5 loại quan hệ (`taught_by`, `belongs_to`, `has_keyword` lọc stopwords chuẩn + `ViPosTagger` + `max_df=0.15`, `has_price_tier`, `has_duration_tier`).
- `cleaning_funnel.csv`, `split_summary.csv`, `dataset_stats.json`: Bảng thống kê và tóm tắt dùng trực tiếp cho báo cáo ACL.
