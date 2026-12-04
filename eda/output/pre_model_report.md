# Báo Cáo Kiểm Tra Dữ Liệu Trước Khi Xây Model Linear Regression

- **File dữ liệu đầu vào:** `dataset/processed/vietnam_real_estates_clean.parquet` (đọc trực tiếp bằng `pd.read_parquet`)
- **Quy mô:** **111,494** dòng × **13** cột gốc (tạo thêm cột `has_project` từ `project_name`)
- **Chia tập chuẩn (80/20, `seed=42`):** Train = **89,195** dòng | Test = **22,299** dòng
- **Khoảng thời gian `published_at`:** `2025-06-01 00:09:45` → `2026-03-30 23:51:15.097000`
- **Chống Data Leakage:** Mục 1 kiểm toán toàn bộ dữ liệu; các biểu đồ & chỉ số quyết định ở Mục 2–4 chỉ chạy trên **tập Train (89,195 dòng)**.

---
## 1. Kiểm toán dữ liệu, Missing, Trùng lặp & Outlier

- **Phạm vi & tính nhất quán:** 100% là `Căn hộ chung cư` tại `Hà Nội`; `price_billion == price / 1e9` khớp tuyệt đối (sai lệch `0.0e+00`); **0** giá trị âm/0 ở `price_billion`, `area`, `bedroom_count`, `bathroom_count`.
- **Missing trên 8 cột kiểm tra:** `area`, `district_name`, `house_direction`, `has_project`, `published_at`, `price_billion` đủ **100%**. Chỉ thiếu `bedroom_count` (**9.97%** trên Train) và `bathroom_count` (**15.52%** trên Train).
  - Kiểm định Mann–Whitney trên Train cho thấy chênh lệch median giá giữa nhóm thiếu và có không lớn (`bedroom_count`: `6.60` vs `6.50` tỷ, $p = 0.839$; `bathroom_count`: `6.50` vs `6.55` tỷ, $p = 0.001$) → **giữ lại và điền bằng median fit trên Train**, không xóa dòng.
- **Trùng lặp & Trần lý thuyết $R^2_{\max}$ (Pure Error):**
  - Trùng y đúc cả dòng: **0** dòng; trùng bỏ qua hoa/thường `(project_name, ward_name, district_name, area, price_billion)`: **16,050** dòng.
  - Trên Train, **73.49%** dòng nằm trong nhóm trùng 6 feature đầu vào (70.50% nhóm có giá khác nhau) → trần lý thuyết **$R^2_{\max} = 0.9718$** (raw) và **$R^2_{\max} = 0.9270$** (`log(y)`).
- **Cảnh báo Outlier cực đoan:**
  - `area < 20 m²`: **81** | `area > 500 m²`: **92** (`p99 = 303.0 m²`, `max = 12,446.0 m²`).
  - `price_billion > 100 tỷ`: **113** (`p99 = 37.0 tỷ`, `max = 1,120.14 tỷ`).
  - `bedroom_count > 10`: **14** (`max = 42`) | `bathroom_count > 10`: **14** (`max = 30`).

---
## 2. Phân phối Target & Cảnh báo sớm Phương sai thay đổi (Train)

![Phân phối giá nhà và độ phân tán theo 10 phân vị diện tích](figures/pre_model/01_target_distribution_and_heteroscedasticity.png)

- **Thang gốc `price_billion`:** lệch phải rất mạnh (`mean = 8.27` > `median = 6.50`, `skew = 30.71`, `kurtosis = 3011.8`). Độ phân tán `std(price)` phình **15.64x** (hình phễu rõ rệt) từ nhóm diện tích nhỏ lên lớn → **OLS trên thang gốc vi phạm giả định phương sai đồng nhất (homoscedasticity)**.
- **Thang log `log(price_billion)`:** phân phối gần đối xứng hơn nhiều (`mean = 1.92` ≈ `median = 1.87`, `skew = 0.717`, `excess kurtosis = 2.06`), và `std(log price)` ổn định chỉ **1.19x** trên 90% dữ liệu (D1–D9; toàn dải **1.95x**).

---
## 3. Quan hệ Tuyến tính, Biến phân loại, Tương tác & Thời gian (Train)

### 3.1 Diện tích (`area`) vs Giá nhà — Thang gốc vs Log–Log

![Quan hệ tuyến tính giữa diện tích và giá trên thang gốc và log-log](figures/pre_model/02_area_linearity_raw_vs_loglog.png)

- `area` là biến giải thích mạnh nhất, nhưng thang gốc chịu ảnh hưởng của outlier và có độ cong nhẹ: **Pearson thô `r = 0.7746`** < **Pearson trimmed (`≤500m², ≤100tỷ`) `r = 0.7722`** < **Spearman `ρ = 0.8046`** < **Log–Log `r(log area, log price) = 0.8097`**.
- Đường LOWESS trên đồ thị **log–log** bám sát đường thẳng chuẩn tốt hơn hẳn thang gốc.

### 3.2 Số phòng ngủ (`bedroom_count`) & Số phòng tắm (`bathroom_count`)

![Boxplot giá nhà theo số phòng ngủ và số phòng tắm](figures/pre_model/03_rooms_boxplots.png)

- Cả hai biến đều tương quan dương tốt với `log(price_billion)` (`r = 0.6117` cho phòng ngủ và `r = 0.5936` cho phòng tắm; cao hơn Pearson thang gốc `0.4116` và `0.4385`).
- Trên boxplot, mức tăng trung vị giá ở thang gốc tăng nhanh theo cấp số nhân từ 1→5 phòng, trong khi trên thang `log` bước nhảy giữa các bậc ổn định hơn.

### 3.3 Biến phân loại (`district_name`, `has_project`, `house_direction`)

![Boxplot giá nhà theo quận, dự án và hướng nhà](figures/pre_model/04_categorical_boxplots.png)

- **`district_name` (26 quận/huyện):** Phân tách giá rất rõ giữa quận trung tâm và vùng ven (**$\eta^2(\log y) = 0.2220$**, giải thích **18.4%** phương sai đơn giá/m²). Có **6 quận/huyện quá hiếm (<50 dòng):** `Mê Linh` (`n=41`), `Quốc Oai` (`n=29`), `Thường Tín` (`n=4`), `Sóc Sơn` (`n=3`), `Sơn Tây` (`n=2`), `Ba Vì` (`n=1`).
- **`has_project`:** Nhóm có tên dự án (81.5% dữ liệu) có median giá cao hơn nhóm không tên dự án (`6.85 tỷ` vs `5.50 tỷ`), tín hiệu nhẹ và gọn (**$\eta^2(\log y) = 0.0223$**, chỉ tốn 1 cột nhị phân).
- **`house_direction` (9 nhãn):** Trên boxplot tất cả các hướng có phân bố giá gần như trùng nhau, **44.2%** là `Không rõ`, sức giải thích thực tế gần bằng 0 (**$\eta^2(\log y) = 0.0057$**, < 1% phương sai).

### 3.4 Kiểm tra tương tác (`area × district_name`) & Xu hướng thời gian (`published_at`)

![Tương tác độ dốc theo quận và xu hướng giá theo thời gian](figures/pre_model/05_interaction_and_time_trend.png)

- **Tương tác theo quận:** Đường LOWESS giữa Top 8 quận **không song song** — độ dốc chênh nhau hơn 2 lần (từ **60.1 tr/m²** ở Hà Đông lên **136.3 tr/m²** ở Bắc Từ Liêm). Đây là bằng chứng cho cơ chế nhân `giá ≈ diện tích × đơn giá(quận)`, ủng hộ mô hình **`log(y)`** hoặc thêm tương tác **`area × district_name`**.
- **Xu hướng thời gian (`published_at`):** Từ `2025-06` đến `2026-03`, đơn giá trung vị tăng từ **69.5** lên **86.8 tr/m²** (**+24.8%**). `published_at` mang tín hiệu xu hướng giá rõ rệt.

---
## 4. Kiểm tra Đa cộng tuyến & Cấu trúc Ma trận `X` (Train)

![Ma trận tương quan biến đầu vào và so sánh chỉ số VIF](figures/pre_model/06_multicollinearity_and_vif.png)

- **VIF biến số:** Các biến số đều có VIF < 5 (`VIF_trimmed`: `area=2.573`, `bedroom_count=2.431`, `bathroom_count=2.179`, `has_project=1.022`) → ổn định cho OLS bậc 1, nhưng nên dùng **Ridge** khi mở rộng đa thức/tương tác.
- **Bẫy One-Hot Encoding với `drop_first=True`:** Vì xếp theo bảng chữ cái, `drop_first=True` chọn **`Ba Vì`** (`n = 1`) làm nhóm tham chiếu → khiến **max VIF biến giả = 12,165.0** và **Condition Number = 2189.4**.
  - **Cách khắc phục:** Đổi nhóm tham chiếu sang nhãn phổ biến nhất (**`Nam Từ Liêm`**), **max VIF toàn ma trận giảm xuống còn 1.81** (< 5, Condition Number = 419.3). Nên gộp thêm 6 huyện `< 50` dòng vào `Khác`.

---
## 5. Kết luận: Lựa chọn biến & Cấu hình để Train Linear Regression

- **Biến mục tiêu:** Ưu tiên **`log(price_billion)`** (giảm `skew: 30.71 → 0.717`, ổn định `std` từ `15.64x → 1.19x` trên D1–D9); chỉ giữ `price_billion` gốc làm baseline **M1**.
- **Biến đầu vào nên dùng:** `area` (`log(area)` cho M2 hoặc bậc 2 / tương tác `area × district_name` cho M3), `district_name` (chọn `Nam Từ Liêm` làm gốc + gộp 6 huyện `< 50` dòng), `bedroom_count` & `bathroom_count` (median-impute trên Train), `has_project` (`VIF = 1.009`), và cân nhắc thêm `published_at` → `days_since_start` (**+24.8%** drift).
- **Biến nên loại hoặc kiểm chứng bỏ qua Lasso (M5):** `house_direction` (`44.2%` `Không rõ`, $\eta^2_{\log} = 0.0057$).
- **Kiểm soát outlier trước/khi train:** rà soát các căn cực trị bất thường (`area > 500 m²`, `bedroom_count > 10`, `bathroom_count > 10`, `price_billion > 100 tỷ`).
