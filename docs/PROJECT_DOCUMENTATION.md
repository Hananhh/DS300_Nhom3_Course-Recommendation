# Tài liệu Mô tả Dự án – Hệ thống Khuyến nghị Khóa học Trực tuyến Unica (DS300 – Nhóm 3)

> **Môn học:** DS300 – Hệ khuyến nghị (Recommender Systems)  
> **Nền tảng dữ liệu:** [Unica.vn](https://unica.vn) (khóa học trực tuyến tiếng Việt, tự thu thập thực tế)  
> **Kho mã nguồn:** `DS300_Nhom3_Course-Recommendation`

---

## 1. Tổng quan Dự án & Đặt vấn đề

Các nền tảng học trực tuyến (MOOCs) tại Việt Nam như Unica cung cấp hàng nghìn khóa học thuộc nhiều lĩnh vực khác nhau, nhưng người học thường gặp tình trạng quá tải thông tin và khó tìm đúng lộ trình học phù hợp. So với các bộ dữ liệu thương mại điện tử hay phim ảnh kinh điển (như MovieLens), bài toán khuyến nghị khóa học trên Unica mang 4 đặc thù khó:

1. **Dữ liệu tương tác siêu thưa (`99,93%`):** Trung bình mỗi người học trong tập huấn luyện chỉ có ~`1,21` khóa học, nên các mô hình lọc cộng tác thuần ID dễ rơi vào quá khớp hoặc mất tín hiệu.
2. **Thiên lệch điểm đánh giá mạnh:** `89,6%` lượt đánh giá đạt 5 sao (`96,0%` nằm ở 4–5 sao), khiến bài toán dự đoán điểm tường minh (`MAE/RMSE`) kém ý nghĩa và dễ suy biến khi trừ trung bình (*mean-centering*).
3. **Khởi đầu lạnh hai chiều (Dual Cold-Start):** Tỷ lệ lớn người học mới chỉ có 1 khóa lịch sử (`User Cold-Start`) và liên tục có khóa học mới chưa có bất kỳ tương tác nào (`Item Cold-Start`).
4. **Giàu ngữ nghĩa tiếng Việt:** Mô tả ngắn, mô tả chi tiết, mục lục bài giảng và nhận xét người học đều là tiếng Việt tự nhiên, đòi hỏi tách từ và nhúng ngữ nghĩa phù hợp thay vì chỉ dựa trên thẻ cấu trúc rời rạc.

**Mục tiêu dự án:** Xây dựng trọn vẹn một hệ thống khuyến nghị khóa học tiếng Việt từ khâu thu thập dữ liệu, tiền xử lý kiểm toán chặt chẽ, kế thừa và cải tiến có căn cứ từ 2 công trình quốc tế Q1/Q2 (**KGCN-UP**, *Scientific Reports* 2025 và **Ebbinghaus Dynamic Hybrid CF**, *Applied Sciences* 2023), đánh giá công bằng **14 mô hình** trên **3 kịch bản** kèm kiểm định thống kê, đến đóng gói **ứng dụng minh họa Streamlit** chạy trực tiếp tại máy local.

---

## 2. Kiến trúc & Lộ trình Thực hiện Tổng thể

Sơ đồ kiến trúc đầy đủ được thiết kế bằng **Draw.io** tại file [`docs/architecture_pipeline.drawio`](architecture_pipeline.drawio) gồm **2 trang chỉnh sửa trực tiếp** (mở trên [app.diagrams.net](https://app.diagrams.net) hoặc extension *Draw.io Integration* trên VS Code để xem và xuất PNG/SVG chèn thẳng vào báo cáo ACL):

- **Trang 1 – `1. End-to-End Pipeline`:** Luồng tổng thể 6 giai đoạn từ cào dữ liệu Unica.vn (`Selenium + BS4 + SVG Rating`), tiền xử lý 5 bước & dựng KG (`Notebook 01`), phân tích quyết định & tune `val_warm` (`Notebook 02`), huấn luyện 14 mô hình & đánh giá Full-Ranking (`Notebook 03`), đến ứng dụng `Streamlit Demo` 3 tab.
- **Trang 2 – `2. S-KGCN-UP+ & Hybrid Architecture`:** Kiến trúc chi tiết hai nhánh của hệ thống đề xuất — nhánh đồ thị tri thức ngữ nghĩa **`S-KGCN-UP+`** (Module 1 User Preference Propagation + Module 2 Item Neighbor Enhancement + `BGE-M3` Projection + Semantic KG `P99,83` + Weighted Loss) kết hợp nhánh **`BGE-M3-CBF`** qua tầng **`Bilateral Adaptive-Hybrid`** ($\alpha(u, i)$).

---

## 3. Kế hoạch Thực hiện Chi tiết từng Giai đoạn

### Giai đoạn 1 – Thu thập Dữ liệu Thực tế từ Unica.vn
- **Mã nguồn:** `src/data/scrape_listing.py`, `src/data/scrape_details_reviews.py`, `src/data/eda_audit.py`.
- **Thách thức kỹ thuật & Giải pháp:**
  - Unica không cung cấp API công khai và chặn các IP máy chủ đám mây (Colab), nên triển khai thu thập bằng **Selenium (Chrome headless/local)** kết hợp **BeautifulSoup4** với đa luồng an toàn (`--workers 3`) và cơ chế lưu điểm dừng (*checkpoint/resume*).
  - Bóc tách đúng `href` thật từ cấu trúc DOM `<article><h3>`, thu thập đủ **14 danh mục** (`2.085` khóa học duy nhất, tỷ lệ lấy chi tiết thành công `2.084 / 2.085 = 99,95%`).
  - Xử lý hai lỗi dễ gặp ở trang review Unica: (i) điểm sao không ghi số trực tiếp mà nằm ở thuộc tính chiều rộng lớp phủ SVG (`parentStyle width`), nên viết bộ giải mã quy đổi chính xác về thang 1–5 sao; (ii) tách sạch review có chữ (`8.436` dòng) và lượt chỉ chấm sao không viết chữ (`3.639` dòng) để tránh lệch hàng (*row misalignment*).
- **Đầu ra (`data/raw/`):** `unica_courses.csv`, `unica_courses_detail.csv`, `unica_courses_full.csv`, `unica_reviews.csv` (`12.075` đánh giá, mốc thời gian `2016–2026`).

### Giai đoạn 2 – EDA, Tiền xử lý Chuyên sâu, Chia tập & Xây dựng Đồ thị Tri thức
- **Notebook:** `notebooks/01_eda_and_preprocessing.ipynb`.
- **Quy trình làm sạch dữ liệu 5 bước (`data/processed/cleaning_funnel.csv`):**
  1. Loại bỏ bản ghi thiếu điểm đánh giá (`NaN review_rating`) — không tự gán cứng 5 sao.
  2. Loại tài khoản hệ thống/seeding bất thường (ví dụ tài khoản `thanh bình` đăng `1.184` review chỉ trong 8 ngày, tài khoản `unica`, các mẫu tin nhắn chúc mừng lặp hàng loạt).
  3. Loại tên người đánh giá 1 từ quá mơ hồ (tránh gộp nhầm nhiều người trùng tên).
  4. Lọc người dùng spam dồn dập theo ngưỡng thống kê động **`> P99,5 = 7,0` review/ngày** (loại 29 tài khoản bất thường).
  5. Giữ lại bộ dữ liệu sạch gồm **`2.084` khóa học** (`14` danh mục, `970` giảng viên), **`9.022` tương tác sạch** của **`5.910` người dùng** (độ nhất quán cùng danh mục đạt **`22,99%`** so với ngẫu nhiên `9,92%`, tức gấp **`2,32×`**; độ thưa `99,9267%`).
- **Xử lý văn bản tiếng Việt & Kỹ thuật trích xuất đặc trưng:**
  - Làm sạch HTML/URL/emoji, giữ nguyên dấu ngăn cách mục lục (`keep_pipe=True`) để không dính từ giữa các chương.
  - Tạo 3 cột văn bản phục vụ từng dòng mô hình: `text_title_short`, `text_full` (văn bản tự nhiên sạch cho `BGE-M3`) và `text_segmented` (tách từ bằng `pyvi.ViTokenizer` cho `TF-IDF` và `vietnamese-bi-encoder`).
  - Rời rạc hóa `price_tier` và `duration_tier` bằng phân vị đều `pd.qcut(q=3)` thay vì chọn ngưỡng tay.
- **Xây dựng Đồ thị Tri thức (`data/processed/unica_kg_triples.csv`):**
  - Trích xuất từ khóa khóa học chuẩn bằng **`pyvi.ViPosTagger`** (chỉ giữ danh từ `N/Np/Ny`), lọc bằng bộ **`1.942` stopwords tiếng Việt chuẩn** (`data/external/vietnamese-stopwords-dash.txt`) và `max_df = 0,15`.
  - Tạo **`18.746` bộ ba** trên **`4.921` thực thể** với 5 quan hệ: `taught_by`, `belongs_to`, `has_price_tier`, `has_duration_tier`, `has_keyword`.
- **Chiến lược chia tập chống rò rỉ dữ liệu (Zero-Leakage):**
  - Chuyển sang phản hồi ẩn tích cực (`review_rating >= 4`), áp dụng **Temporal Leave-One-Out (LOO)** với phá hòa ngẫu nhiên cố định seed (`seed=42`) cho các tương tác cùng ngày (báo cáo minh bạch `58/516 = 11,2%` user trùng ngày giữa `test_warm` và `train_main`):
    - `train_main.csv`: `6.889` dòng | `5.690` users | `1.485` khóa học.
    - `val_warm.csv`: `516` dòng (`516` users $\ge 3$ khóa, khóa kế cuối — dùng **duy nhất** để tinh chỉnh siêu tham số và Early Stopping).
    - `test_warm.csv`: `516` dòng (`516` users $\ge 3$ khóa, khóa cuối cùng).
    - `test_user_cold.csv`: `739` dòng (`739` users mới, chỉ có đúng `1` khóa trong `train_main`).
    - `train_for_item_cold.csv` (`6.289` dòng, `1.368` khóa) & `test_item_cold.csv` (`176` dòng trên **`119` khóa học hoàn toàn chưa xuất hiện trong train**).
  - Kiểm toán toàn vẹn 12 điểm: `0` cặp trùng train/val/test, `0` khóa lạnh lọt vào `train_for_item_cold`, `0` nghịch đảo thời gian, `0` văn bản rỗng.

### Giai đoạn 3 – Phân tích Trực quan & Quyết định Kế thừa từ 2 Bài báo Tham khảo Chính
- **Notebook:** `notebooks/02_design_decisions_and_tuning.ipynb` (xuất 5 biểu đồ `reports/figures/decision1..5_*.png` và cấu hình `experiments/configs/tuned_hparams.json`).
- **Đối chiếu 2 bài báo tham khảo chính với dữ liệu Unica:**

| Tiêu chí | Bài báo 1 (`MOOCCube` – KGCN-UP, 2025) | Bài báo 2 (`Coursera` – Ebbinghaus CF, 2023) | Unica (Nhóm 3) | Quyết định thiết kế |
| :--- | :---: | :---: | :---: | :--- |
| Lọc user tối thiểu | $\ge 10$ khóa (`2.396` user) | $\ge 10$ khóa (`1.849` user) | Giữ toàn bộ (`5.910` user) | Không lọc $\ge 10$ vì sẽ mất **`99,2%`** user (chỉ còn 47 user). |
| Trung bình khóa/user | `13,4` | `23,0` | **`1,21`** | Cần mô hình mạnh về nội dung + lan truyền KG. |
| Mục tiêu đánh giá | CTR `1:1` (`AUC`, `F1`) | Dự đoán điểm `MAE` | **Top-K Full-Ranking** (`2.084` khóa) | Do `89,6%` là 5 sao, `MAE` & mean-centering suy biến. |
| Đặc trưng khóa học | KG học thuật có sẵn | 11 thuộc tính (gồm `clicks/views`) + MIRT | Thuộc tính tĩnh + `BGE-M3` + KG Unica | **Loại bỏ** `students`/`rating_count` để tránh rò rỉ Item Cold-Start. |

- **Các kiểm chứng định lượng thực hiện hoàn toàn trên `train_main` và `val_warm`:**
  1. **Kiểm định KMO & Bartlett + PCA** (quy trình Table 6–7 Bài báo 2): `PCA = 5` giữ tới **`~97,5%`** phương sai tích lũy.
  2. **Đường cong lãng quên Ebbinghaus** ($c = 1,25, k = 1,84$, Eq. 1 Bài báo 2): suy giảm mượt trong `[0,30 ; 1,0]` trên khung thời gian `2016–2026` của Unica (mốc `ref_date` chỉ lấy từ tập Train).
  3. **Elbow & Silhouette + Sensitivity $(\alpha, k)$** (quy trình Fig. 2 Bài báo 2, đặt đối xứng $\beta = \gamma = (1-\alpha)/2$): `Ebbinghaus-Cluster-CF` đạt đỉnh trên `val_warm` tại **`K = 10, k = 30, α = 0,8, β = γ = 0,1`** (`Val NDCG@10 = 0,0445`) — **trùng khớp đúng tỷ trọng $\alpha = 0,8$ của Bài báo 2**.
  4. **Tinh chỉnh công bằng `User-KNN` và `Item-KNN` trên `val_warm`:** `User-KNN` (`k = 50, use_idf = True`), `Item-KNN` (`k = 50, shrink = 0,0`).
  5. **Căn cứ thống kê cho Semantic KG:** Phân tích 2,17 triệu cặp khóa `BGE-M3` chứng minh ngưỡng **`min_sim = 0,75`** nằm đúng phân vị **`P99,83`** (top `0,17%` cặp gần nghĩa nhất), kết nối `1.531 / 2.084 = 73,5%` khóa học (+`4.808` cạnh `similar_to`) mà không làm nhiễu đồ thị.
  6. **Phân tích `PhoBERT-Sentiment` trên `train_main`:** Chỉ `4,4%` review có chữ bị phạt mềm dưới `0,95` (khoảng bảo thủ `[0,6 ; 1,2]` tránh lật dấu mẫu dương).

### Giai đoạn 4 – Xây dựng Kiến trúc 14 Mô hình & Bộ Kiểm thử Tự động
- **Mã nguồn chuẩn PEP-8 (`src/`):** Toàn bộ 14 mô hình kế thừa giao diện trừu tượng `BaseRecommender` (`src/models/base.py`):
  1. **Nhóm Baseline (1):** `Popularity` (`src/models/baselines.py`).
  2. **Nhóm Lọc cộng tác – CF (6):** `User-KNN`, `Item-KNN` (`knn.py`), `BPR-MF` (`matrix_factorization.py`), `NCF/NeuMF` (`ncf.py`), `LightGCN` (`lightgcn.py`), và **`Ebbinghaus-Cluster-CF`** (Bài báo 2 – `ebbinghaus_cf.py`).
  3. **Nhóm Lọc dựa trên nội dung – CBF (3):** `TF-IDF-CBF`, `VN-BiEncoder-CBF`, `BGE-M3-CBF` (`src/models/content_based/cbf.py`, tích hợp trọng số thời gian Ebbinghaus + cảm xúc Train-only và hàm `score_query_embedding` cho Demo).
  4. **Nhóm Đồ thị Tri thức – Graph (2):**
     - **`KGCN-UP`** (Bài báo 1 đầy đủ – `src/models/graph_based/kgcn_up.py`): cài đủ **Module 1 (User Preference Propagation, Eqs. 1–11)**, **Module 2 (Item Neighbor Enhancement, Eqs. 12–16)** và **KGE Loss (Eq. 19)**; tối ưu suy luận đồng bộ toàn đồ thị tương đương toán học `< 1e-5` với lan truyền cây.
     - **`S-KGCN-UP+`** *(đề xuất cải tiến của nhóm)*: mở rộng `KGCN-UP` bằng (i) chiếu ngữ nghĩa `BGE-M3` vào nút khóa học giúp cả Module 1 & Module 2 tổng quát hóa tốt trên dữ liệu thưa và Item Cold-Start, (ii) mở rộng cạnh ngữ nghĩa `similar_to` (`P99,83`), và (iii) trọng số hóa BCE loss bằng `Ebbinghaus × PhoBERT-Sentiment` (chỉ trên Train).
  5. **Nhóm Lai ghép – Hybrid (2):**
     - **`Adaptive-Hybrid` (2 chiều)** (`src/models/hybrid.py`): kết hợp `S-KGCN-UP+` và `BGE-M3-CBF` theo trọng số đối xứng phụ thuộc đồng thời độ dài lịch sử user $|I_u|$ và số lượt học của khóa $|U_i|$ trong Train:
       $$\alpha(u, i) = \alpha_{\max} \cdot \frac{|I_u|}{|I_u| + \lambda_u} \cdot \frac{|U_i|}{|U_i| + \lambda_i}$$
     - **`Two-Stage-Hybrid`**: Tầng 1 truy xuất Top-$M$ ứng viên bằng `BGE-M3-CBF`, Tầng 2 tái xếp hạng kết hợp `S-KGCN-UP+`.
- **Đánh giá & Kiểm thử (`src/evaluation/metrics.py`, `tests/test_pipeline.py`):**
  - Đánh giá **Full-Ranking** trên toàn bộ `2.084` khóa học (không lấy mẫu negative theo khuyến nghị của Krichene & Rendle, KDD 2020), phá hòa công bằng bằng khóa ngẫu nhiên cố định seed theo từng user (`tie_seed=42`).
  - Bộ độ đo đầy đủ: Accuracy (`HR@K`, `Recall@K`, `Precision@K`, `NDCG@K`, `MRR@10`, exact ROC-`AUC`), Beyond-Accuracy (`Coverage@10`, `ILD@10`, `Novelty@10`) và kiểm định ý nghĩa thống kê ghép cặp **Wilcoxon signed-rank** (two-sided).
  - `tests/test_pipeline.py` kiểm chứng cú pháp/UTF-8 toàn bộ 24 file `src/`, tính đơn điệu Ebbinghaus, tính đúng đắn công thức độ đo, che lịch sử, luật $\alpha = 0$ cho khóa lạnh và tương đương toán học `< 1e-5` của `KGCN-UP` / `S-KGCN-UP+`.

### Giai đoạn 5 – Thực nghiệm Toàn diện trên Kaggle GPU & Kết quả Chính
- **Notebook:** `notebooks/03_kaggle_experiments.ipynb` (chạy trên Kaggle Tesla T4 GPU).
- **Quy trình công bằng:** Toàn bộ 5 mô hình Neural/Graph (`BPR-MF`, `NCF`, `LightGCN`, `KGCN-UP`, `S-KGCN-UP+`) đều được grid-search `(emb_dim ∈ {16, 32, 64}, reg ∈ {1e-4, 1e-3})` trên `val_warm` (`experiments/results/neural_tuning_val.csv`), lưu đúng `best_epoch_` để huấn luyện lại từ đầu cho kịch bản `Item Cold-Start` (không chọn tay epoch, không rò rỉ tập test).
- **Tổng hợp kết quả nổi bật (`reports/tables/table1..4_*.csv`):**

| Mô hình | Warm HR@10 | Warm NDCG@10 | Warm AUC | User-Cold HR@10 | User-Cold NDCG@10 | Item-Cold HR@10 | Item-Cold NDCG@10 | Item-Cold AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Popularity` | 0.0000 | 0.0000 | 0.6221 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1718 |
| `Item-KNN` | 0.0426 | 0.0267 | 0.5311 | 0.0528 | 0.0330 | 0.0114 | 0.0041 | 0.4966 |
| `LightGCN` | 0.0329 | 0.0150 | 0.5532 | 0.0419 | 0.0267 | 0.0000 | 0.0000 | 0.5110 |
| `Ebbinghaus-Cluster-CF` *(P2)* | 0.0601 | 0.0296 | 0.5319 | 0.0893 | 0.0424 | 0.0000 | 0.0000 | 0.4960 |
| `KGCN-UP` *(Bài báo 1)* | 0.0388 | 0.0228 | 0.6287 | 0.0595 | 0.0267 | 0.0000 | 0.0000 | 0.6082 |
| `TF-IDF-CBF` | 0.0833 | 0.0532 | 0.6662 | 0.1475 | 0.0947 | 0.1023 | 0.0765 | 0.6593 |
| `BGE-M3-CBF` | 0.0833 | 0.0494 | 0.6628 | 0.1461 | 0.0932 | **0.1307** | **0.0910** | 0.6648 |
| **`S-KGCN-UP+`** *(Đề xuất Graph)* | **0.0911** | 0.0488 | **0.6875** | 0.1245 | 0.0749 | 0.0795 | 0.0377 | **0.6664** |
| **`Adaptive-Hybrid`** *(Đề xuất)* | **0.1066** | 0.0582 | **0.7093** | 0.1597 | **0.0995** | 0.1136 | 0.0560 | 0.5641 |
| **`Two-Stage-Hybrid`** *(Đề xuất)* | 0.1047 | **0.0585** | 0.6631 | **0.1610** | 0.0991 | **0.1307** | 0.0793 | 0.6650 |

- **Các phát hiện chính từ kiểm định & 4 Ablation Study:**
  1. **Wilcoxon ($p < 0,05$):** `Adaptive-Hybrid` vượt có ý nghĩa thống kê toàn bộ mô hình CF/Graph và cả `BGE-M3-CBF` trên Warm ($p = 0,0404$) lẫn User Cold-Start ($p = 0,0336$). `S-KGCN-UP+` vượt có ý nghĩa `KGCN-UP` gốc ($p = 0,0052$ Warm; $p = 3,6 \times 10^{-9}$ User-Cold).
  2. **Tái lập chính xác Bài báo 1:** `KGCN-UP` đạt đỉnh tại `emb_dim = 32` và `H = 2` hops (giảm mạnh ở `H = 3` do *over-smoothing*); trong thí nghiệm Ablation `KGCN-UP1` (lược bỏ Module 1 theo Fig. 5 Bài báo 1), `NDCG@10` giảm từ `0,0233` xuống `0,0018`, chứng minh vai trò cốt lõi (gấp **12,9×**) của cơ chế lan truyền sở thích người học.
  3. **Điểm cân bằng Chính xác–Đa dạng:** `S-KGCN-UP+` là mô hình đơn lẻ đạt #1 `Warm HR@10` (`0,0911`) và #1 `Item-Cold AUC` (`0,6664`), đồng thời tăng **`+34,6%` độ đa dạng `ILD@10`** so với `BGE-M3-CBF` (`0,422 vs 0,314`).
  4. **Giá trị dữ liệu mô tả đầy đủ:** `BGE-M3 (Full)` vượt `BGE-M3 (Title+Short)` **`+28,7%`** `NDCG@10` ở Warm và **`+18,9%`** so với `TF-IDF` trên Item Cold-Start.

### Giai đoạn 6 – Ứng dụng Minh họa Tương tác (Streamlit Demo)
- **Mã nguồn:** `src/recommendation/demo_engine.py`, `app/streamlit_app.py`, `.streamlit/config.toml`.
- **Chức năng 3 tab gọn, mật độ thông tin rõ ràng:**
  1. **Gợi ý cá nhân hóa:** Chọn tài khoản thật (`Warm` / `User Cold-Start`) hoặc giả lập người học mới chọn 1–5 khóa; hiển thị rõ độ phù hợp, tỷ trọng thích ứng `Đồ thị % / BGE-M3 %` và lý do gợi ý tường minh từ KG (cùng giảng viên, danh mục, từ khóa KG chung) + tương đồng ngữ nghĩa `BGE-M3`.
  2. **Tìm kiếm theo nhu cầu tiếng Việt tự do:** Kết hợp `pyvi` + `TF-IDF` với mở rộng ngữ nghĩa `BGE-M3` (Pseudo-Relevance Feedback từ Top-3 hạt giống, phản hồi `~100 ms` trên CPU) kèm bộ lọc danh mục, học phí, thời lượng.
  3. **So sánh mô hình trực tiếp:** Đặt 2–3 mô hình bất kỳ trong `14/14` mô hình cạnh nhau trên cùng một người học (tùy chọn đối chiếu khóa thật trong tập Test ẩn).

---

## 4. Danh mục Kỹ thuật, Mô hình Pretrained & Công cụ Sử dụng

| Nhóm | Kỹ thuật / Công cụ / Thư viện | Vai trò cụ thể trong dự án |
| :--- | :--- | :--- |
| **Thu thập dữ liệu** | `Selenium 4`, `BeautifulSoup4`, `ChromeDriver`, đa luồng `ThreadPoolExecutor` | Cào dữ liệu thực tế từ 14 danh mục Unica, bóc tách sao từ SVG overlay, tách sạch review/rate-only. |
| **Xử lý dữ liệu & Thống kê** | `Python 3.10–3.13`, `pandas`, `numpy`, `scipy`, `scikit-learn` | Làm sạch 5 bước, `pd.qcut`, KMO/Bartlett, `PCA`, `TruncatedSVD`, `KMeans`, `TfidfVectorizer`, kiểm định `Wilcoxon`. |
| **NLP tiếng Việt** | `pyvi` (`ViTokenizer`, `ViPosTagger`), `vietnamese-stopwords-dash.txt` (1.942 từ) | Tách từ ghép tiếng Việt, gán nhãn từ loại lấy danh từ dựng KG, lọc từ dừng chuẩn. |
| **Pretrained Transformers** | `BAAI/bge-m3`, `bkai-foundation-models/vietnamese-bi-encoder`, `wonrax/phobert-base-vietnamese-sentiment`, `sentence-transformers`, `transformers` | Nhúng ngữ nghĩa ngữ cảnh dài (1.024d) & chuyên tiếng Việt (768d), chấm cảm xúc review trên Train. |
| **Học sâu & Đồ thị (GNN)** | `PyTorch` (CUDA FP16/FP32, sparse `torch.sparse.mm`, Adam, Early Stopping) | Cài đặt từ đầu `BPR-MF`, `NCF`, `LightGCN`, `KGCN-UP` (2 Module + KGE Loss) và `S-KGCN-UP+`. |
| **Trực quan hóa** | `matplotlib`, `seaborn` (xuất 300 DPI) | Vẽ 12 biểu đồ chuẩn báo cáo (`eda_*`, `decision1..5_*`, `exp_*`). |
| **Hạ tầng tính toán & Demo** | **Kaggle Free GPU (Tesla T4)**, `Jupyter / nbconvert`, `Streamlit`, `Git / GitHub` | Huấn luyện & tinh chỉnh 14 mô hình trên GPU miễn phí; quản lý nhánh (`main`, `exp/modeling`, `feat/demo-app`); giao diện Demo local. |

---

## 5. Tài liệu Tham khảo & Trích dẫn (References)

### Công trình nền tảng trực tiếp (Kế thừa & Cải tiến)
1. **Hua, Z., Yang, J., & Ji, W. (2025).** Knowledge graph convolutional networks with user preferences for course recommendation. *Scientific Reports*, 15, 30256. https://doi.org/10.1038/s41598-025-14150-5
2. **Wu, B., & Liu, L. (2023).** Personalized Hybrid Recommendation Algorithm for MOOCs Based on Learners' Dynamic Preferences and Multidimensional Capabilities. *Applied Sciences*, 13(9), 5548. https://doi.org/10.3390/app13095548

### Các mô hình khuyến nghị cơ sở & Giao thức đánh giá
3. **Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009).** BPR: Bayesian Personalized Ranking from Implicit Feedback. *Proceedings of the 25th Conference on Uncertainty in Artificial Intelligence (UAI '09)*, 452–461.
4. **He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017).** Neural Collaborative Filtering. *Proceedings of the 26th International Conference on World Wide Web (WWW '17)*, 173–182. https://doi.org/10.1145/3038912.3052569
5. **Wang, H., Zhao, M., Xie, X., Li, W., & Guo, M. (2019).** Knowledge Graph Convolutional Networks for Recommender Systems. *The World Wide Web Conference (WWW '19)*, 3307–3313. https://doi.org/10.1145/3308558.3313417
6. **He, X., Deng, K., Wang, X., Li, Y., Zhang, Y., & Wang, M. (2020).** LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. *Proceedings of the 43rd International ACM SIGIR Conference (SIGIR '20)*, 639–648. https://doi.org/10.1145/3397271.3401063
7. **Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019).** Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches. *Proceedings of the 13th ACM Conference on Recommender Systems (RecSys '19)*, 101–109. https://doi.org/10.1145/3298689.3347058
8. **Krichene, W., & Rendle, S. (2020).** On Sampled Metrics for Item Recommendation. *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD '20)*, 1748–1757. https://doi.org/10.1145/3394486.3403226
9. **Wilcoxon, F. (1945).** Individual Comparisons by Ranking Methods. *Biometrics Bulletin*, 1(6), 80–83. https://doi.org/10.2307/3001968

### Mô hình ngôn ngữ tiền huấn luyện & Tài nguyên xử lý tiếng Việt
10. **Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024).** BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. *arXiv preprint arXiv:2402.03216*. (`BAAI/bge-m3`)
11. **Nguyen, D. Q., & Nguyen, A. T. (2020).** PhoBERT: Pre-trained language models for Vietnamese. *Findings of the Association for Computational Linguistics: EMNLP 2020*, 1037–1042. https://doi.org/10.18653/v1/2020.findings-emnlp.92 (ứng dụng qua checkpoint `wonrax/phobert-base-vietnamese-sentiment` và `bkai-foundation-models/vietnamese-bi-encoder`)
12. **Tran, V. T.** *PyVi – Python Vietnamese Toolkit* (Vietnamese Tokenizer & POS Tagger). https://github.com/trungtv/pyvi
13. **Vietnamese Stopwords Repository.** *Standard Vietnamese Stopwords List (1,942 entries)*. https://github.com/stopwords/vietnamese-stopwords

### Công trình liên quan mở rộng (Thảo luận & Hướng phát triển)
14. **Hou, Y., Mu, S., Zhao, W. X., Li, Y., Ding, B., & Wen, J.-R. (2022).** Towards Universal Sequence Representation Learning for Recommender Systems (*UniSRec*). *Proceedings of the 28th ACM SIGKDD Conference (KDD '22)*, 585–593. https://doi.org/10.1145/3534678.3539381
15. **Yang, Y., Huang, C., Xia, L., & Li, C. (2022).** Knowledge Graph Contrastive Learning for Recommendation (*KGCL*). *Proceedings of the 45th International ACM SIGIR Conference (SIGIR '22)*, 1434–1443. https://doi.org/10.1145/3477495.3532009
16. **Yuan, Z., Yuan, F., Song, Y., Li, Y., Fu, J., Yang, F., Pan, Y., & Ni, Y. (2023).** Where to Go Next for Recommender Systems? ID- vs. Modality-based Recommenders Revisited (*MoRec*). *Proceedings of the 46th International ACM SIGIR Conference (SIGIR '23)*, 2639–2649. https://doi.org/10.1145/3539618.3591932
17. **Ren, X., Wei, W., Xia, L., Su, L., Cheng, S., Wang, J., Yin, D., & Huang, C. (2024).** Representation Learning with Large Language Models for Recommendation (*RLMRec*). *Proceedings of the ACM Web Conference 2024 (WWW '24)*, 3464–3475. https://doi.org/10.1145/3589334.3645458
