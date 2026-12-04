# Báo Cáo Kiểm Tra Dữ Liệu Trước Khi Xây Model Linear Regression

- **File dữ liệu đầu vào:** `data/processed/vietnam_real_estates_clean.csv` (đọc trực tiếp bằng `pd.read_csv`)
- **Quy mô:** **243,458** dòng × **24** cột CSV gốc (tạo thêm cột `has_project` từ `project_name`)
- **Chia tập chuẩn (80/20, `seed=42`):** Train = **194,766** dòng | Test = **48,692** dòng
- **Khoảng thời gian `published_at`:** `2025-06-01 00:09:45` → `2026-03-30 23:51:15.097000`
- **Chống Data Leakage:** Mục 1 kiểm toán toàn bộ CSV; các biểu đồ & chỉ số quyết định ở Mục 2–4 chỉ chạy trên **tập Train (194,766 dòng)**.

---
## 1. Kiểm toán file CSV, Missing, Trùng lặp & Outlier

- **Phạm vi & tính nhất quán:** 100% là `Căn hộ chung cư` tại `Hà Nội`; `price_billion == price / 1e9` khớp tuyệt đối (sai lệch `0.0e+00`); **0** giá trị âm/0 ở `price`, `area`, `bedroom_count`, `bathroom_count`; **0** ngày lỗi.
- **Cột quá thưa trong CSV gốc (>50% missing):** `floor_count` (99.84%), `frontage_width` (99.77%), `house_depth` (99.93%), `road_width` (99.93%) → không thể dùng cho model.
- **Missing trên 9 cột kiểm tra:** `price_billion`, `area`, `district_name`, `house_direction`, `balcony_direction`, `has_project`, `published_at` đều đủ **100%**. Chỉ thiếu `bedroom_count` (**6.51%**) và `bathroom_count` (**10.02%**).
  - Kiểm định Mann–Whitney trên Train cho thấy giá giữa nhóm thiếu và nhóm có **không khác biệt có ý nghĩa thống kê** ($p = 0.781$ và $p = 0.686$) → **giữ lại và điền bằng median fit trên Train**, không xóa dòng.
- **Trùng lặp & Trần lý thuyết $R^2_{\max}$ (Pure Error):**
  - Trùng y đúc cả dòng: **0** dòng; trùng bỏ qua viết hoa/thường `(name, district, area, price)`: **61,606** dòng.
  - Trên Train, **85.83%** dòng nằm trong các nhóm trùng 7 feature đầu vào (65.65% nhóm có giá khác nhau do thiếu thông tin dự án/tầng/nội thất) → trần lý thuyết **$R^2_{\max} = 0.9573$** (raw) và **$R^2_{\max} = 0.9238$** (`log(y)`).
- **Cảnh báo Outlier cực đoan còn sót trong CSV:**
  - `area < 20 m²`: **99** | `area > 500 m²`: **111** (max **12,446 m²** — lỗi gõ `124,46m2` thành `12446`, bán sỉ 60 căn `5.500 m²`, sàn thương mại `3.952 m²`).
  - `price_billion > 100 tỷ`: **147** (max **1,120.14 tỷ**, trong khi p99 chỉ `30.0 tỷ`).
  - `bedroom_count > 10`: **14** (max **42**, gồm lỗi gõ `4PN` và tòa chung cư mini 18–30 phòng); `bathroom_count > 10`: **14** (max **30**).

---
## 2. Phân phối Target & Cảnh báo sớm Phương sai thay đổi (Train)

![Phân phối giá nhà và độ phân tán theo 10 phân vị diện tích](figures/pre_model/01_target_distribution_and_heteroscedasticity.png)

- **Thang gốc `price_billion`:** lệch phải cực mạnh (`mean = 7.76` > `median = 6.50`, `skew = 10.01`, `kurtosis = 228.5`). Độ phân tán `std(price)` phình **11.86x** (hình phễu rõ rệt) từ nhóm diện tích nhỏ lên lớn → **OLS trên thang gốc chắc chắn vi phạm giả định phương sai đồng nhất (homoscedasticity)**.
- **Thang log `log(price_billion)`:** phân phối gần đối xứng (`mean = 1.89` ≈ `median = 1.87`, `skew = 0.590`, `excess kurtosis = 1.75`), và `std(log price)` ổn định chỉ **1.18x** trên 90% dữ liệu (D1–D9 ≤ 129 m²; toàn dải **1.91x**).

---
## 3. Quan hệ Tuyến tính, Biến phân loại, Tương tác & Thời gian (Train)

### 3.1 Diện tích (`area`) vs Giá nhà — Thang gốc vs Log–Log

![Quan hệ tuyến tính giữa diện tích và giá trên thang gốc và log-log](figures/pre_model/02_area_linearity_raw_vs_loglog.png)

- `area` là biến giải thích mạnh nhất, nhưng thang gốc chịu ảnh hưởng nặng của outlier và có độ cong nhẹ: **Pearson thô `r = 0.727`** < **Pearson trimmed (`≤500m², ≤100tỷ`) `r = 0.771`** < **Spearman `ρ = 0.807`** < **Log–Log `r(log area, log price) = 0.810`**.
- Đường LOWESS trên đồ thị **log–log** bám sát đường thẳng chuẩn tốt hơn hẳn thang gốc.

### 3.2 Số phòng ngủ (`bedroom_count`) & Số phòng tắm (`bathroom_count`)

![Boxplot giá nhà theo số phòng ngủ và số phòng tắm](figures/pre_model/03_rooms_boxplots.png)

- Cả hai biến đều có tương quan dương rõ rệt với `log(price_billion)` (`r = 0.623` cho phòng ngủ và `r = 0.586` cho phòng tắm; cao hơn hẳn Pearson thang gốc `0.476` và `0.500`).
- Trên boxplot, mức tăng trung vị giá ở thang gốc **tăng vọt theo cấp số nhân** (`1→2: +1.9`, `2→3: +2.85`, `3→4: +5.35`, `4→5: +12.0 tỷ`), nhưng trên thang `log` bước nhảy gần như đều (`+0.44`, `+0.43`, `+0.51`). Cột `Missing` có trung vị gần giống nhóm chung (`6.5 tỷ`).

### 3.3 Biến phân loại (`district_name`, `has_project`, `house_direction`, `balcony_direction`)

![Boxplot giá nhà theo quận, dự án, hướng nhà và hướng ban công](figures/pre_model/04_categorical_boxplots.png)

- **`district_name` (26 quận/huyện):** Phân tách giá rất rõ giữa các quận trung tâm và vùng ven (**$\eta^2(\log y) = 0.278$**, giải thích **22.6%** phương sai đơn giá/m²). Lưu ý có **5 huyện quá hiếm (<50 dòng):** `Quốc Oai`, `Thường Tín`, `Sóc Sơn`, `Sơn Tây`, `Ba Vì` (riêng `Ba Vì` chỉ có 1 mẫu).
- **`has_project`:** Nhóm có tên dự án (85.0% dữ liệu) có trung vị giá cao hơn nhóm không tên dự án (`6.6 tỷ` vs `5.5 tỷ`), tín hiệu nhỏ nhưng gọn (**$\eta^2(\log y) = 0.0135$**, chỉ tốn 1 cột nhị phân).
- **`house_direction` & `balcony_direction`:** Nhìn trực tiếp vào 2 biểu đồ boxplot phía dưới, **tất cả các hướng đều có trung vị và phân bố giá gần như bằng nhau**; ngoài ra gần một nửa dữ liệu là nhãn **`Không rõ`** (`48.5%` và `48.5%`). Sức giải thích thực tế gần bằng 0 (**$\eta^2(\log y) = 0.0081$** và **$0.0097$**, tức < 1% phương sai).

### 3.4 Kiểm tra tương tác (`area × district_name`) & Xu hướng thời gian (`published_at`)

![Tương tác độ dốc theo quận và xu hướng giá theo thời gian](figures/pre_model/05_interaction_and_time_trend.png)

- **Tương tác theo quận:** Đường LOWESS giữa Top 8 quận **không song song** — độ dốc chênh nhau hơn 2 lần (từ **59.5 tr/m²** ở Hà Đông lên **133.4 tr/m²** ở Bắc Từ Liêm). Đây là bằng chứng trực tiếp cho cơ chế nhân `giá ≈ diện tích × đơn giá(quận)`, ủng hộ mô hình **`log(y)`** hoặc thêm tương tác **`area × district_name`**.
- **Xu hướng thời gian (`published_at`):** Từ `2025-06` đến `2026-03`, đơn giá trung vị tăng liên tục từ **69.2** lên **86.8 tr/m²** (**+25.5%**) trong khi diện tích trung vị không đổi (~80 m²). `published_at` mang tín hiệu xu hướng giá rõ rệt.

---
## 4. Kiểm tra Đa cộng tuyến & Cấu trúc Ma trận `X` (Train)

![Ma trận tương quan biến đầu vào và so sánh chỉ số VIF](figures/pre_model/06_multicollinearity_and_vif.png)

- **Tương quan giữa các input số:** `area` tương quan khá chặt với `bedroom_count` (Spearman `0.81`, Pearson `0.72`) và `bathroom_count` (Spearman `0.64`). Tuy nhiên ở bậc 1, **VIF các biến số đều < 5** (max `2.70` trên dữ liệu trimmed) → chấp nhận được cho OLS bậc 1, nhưng cần dùng **Ridge** nếu mở rộng đa thức/tương tác.
- **Bẫy One-Hot Encoding với `drop_first=True`:** Vì xếp theo bảng chữ cái, `drop_first=True` chọn **`Ba Vì`** (chỉ có **1 mẫu**) làm nhóm tham chiếu → khiến **max VIF biến giả vọt lên 28,057.9** và **Condition Number = 3549.5**!
  - **Cách khắc phục:** Đổi nhóm tham chiếu sang nhãn phổ biến nhất (**`Nam Từ Liêm`**), **max VIF toàn ma trận giảm ngay xuống còn 2.55** (< 5). Nên gộp thêm 5 huyện `< 50` dòng vào nhóm `Khác` để hệ số ổn định hoàn toàn.

---
## 5. Kết luận: Lựa chọn biến & Cấu hình để Train Linear Regression

### 5.1 Biến mục tiêu (Target)
- **Khuyến nghị chính:** Dùng **`log(price_billion)`** (mô hình log-linear / log-log) thay vì `price_billion` thô, vì giải quyết đồng thời 4 vấn đề đã chứng minh qua biểu đồ: độ lệch phải (`skew: 10.01 → 0.59`), phương sai hình phễu (`11.86x → 1.18x`), bước nhảy hàm mũ của số phòng, và cơ chế nhân theo quận.
- Chỉ dùng `price_billion` gốc làm **baseline đối chứng (M1)**.

### 5.2 Các biến ĐẦU VÀO SẼ DÙNG để train model
1. **`area`** *(Bắt buộc — mạnh nhất)*: Dùng `log(area)` cho mô hình log–log, hoặc giữ `area` kết hợp bậc 2 / tương tác `area × district_name` (M3).
2. **`district_name`** *(Bắt buộc — mạnh nhất nhóm phân loại, $\eta^2_{\log} = 0.278$)*: One-Hot Encoding nhưng **chọn `Nam Từ Liêm` làm gốc** (không dùng `drop_first` mặc định trúng `Ba Vì`) và gộp 5 huyện `< 50` dòng vào `Khác`.
3. **`bedroom_count`** & **`bathroom_count`** *(Nên dùng)*: Tương quan tốt với `log(price)` (`0.623` và `0.586`), điền thiếu bằng **median fit trên Train** (vì thiếu không làm lệch giá).
4. **`has_project`** *(Có thể giữ — chi phí thấp)*: Tạo từ `project_name.notna()`, tín hiệu nhẹ ($\eta^2_{\log} = 0.0135$) nhưng chỉ thêm đúng 1 cột nhị phân, không gây đa cộng tuyến (`VIF = 1.01`).
5. **`published_at` → `days_since_start` (hoặc tháng đăng)** *(Khuyến nghị bổ sung cho phiên bản cải tiến)*: Đơn giá tăng **+25.5%** trong 10 tháng; đưa vào sẽ loại bỏ hiện tượng phần dư trôi theo thời gian *(áp dụng khi thống nhất chung bộ feature của nhóm)*.

### 5.3 Các biến KHÔNG DÙNG để build Linear Regression
1. **`house_direction` và `balcony_direction` — LOẠI BỎ:** Như thể hiện rõ trên biểu đồ boxplot mục 3.3, **tất cả các hướng đều có trung vị giá gần bằng nhau**, gần 50% là `Không rõ`, và chỉ giải thích chưa tới 1% phương sai ($\eta^2_{\log} = 0.0081$ và $0.0097$). Với biến phân loại, điều này cho thấy các nhóm không tạo ra sự khác biệt ý nghĩa để dự báo giá — đưa vào chỉ tốn thêm **16 cột dummy** gây nhiễu và phình phương sai ước lượng *(chỉ giữ tạm trong thí nghiệm M5 Lasso nếu cần chứng minh thực nghiệm Lasso tự ép các hệ số này về ~0)*.
2. **`floor_count` (99.84%), `frontage_width` (99.77%), `house_depth` (99.93%), `road_width` (99.93%) — LOẠI BỎ:** Thiếu **>99.7%** dữ liệu trong CSV.
3. **`province_name`, `property_type_name` — LOẠI BỎ:** Cột hằng số (100% là `Hà Nội` và `Căn hộ chung cư`, phương sai = 0).
4. **`name`, `description`, `street_name` — KHÔNG DÙNG TRỰC TIẾP:** Dữ liệu văn bản tự do / quá thưa (`street_name` thiếu 41.4%), không phù hợp với Linear Regression cơ bản *(riêng `project_name` và `ward_name` có thể cân nhắc Target Encoding ở bước mở rộng nâng cao)*.
5. **`price` — CẤM ĐƯA VÀO:** Chính là biến mục tiêu dưới đơn vị VND (`price = price_billion × 1e9`), đưa vào sẽ gây rò rỉ mục tiêu tuyệt đối (target leakage).

### 5.4 Chốt bộ quy tắc tiền xử lý trước khi fit model
- **Tập biến cốt lõi tinh gọn đề xuất cho Linear Regression:** `area` + `bedroom_count` + `bathroom_count` + `district_name` (đã xử lý gốc/nhãn hiếm) + `has_project` *(+ `days_since_start` nếu mở rộng theo thời gian)*.
- **Xử lý outlier cực đoan trên Train (hoặc toàn tập trước khi chia nếu thống nhất nhóm):** Rà soát/lọc các tin sai bản chất 1 căn hộ lẻ (`area > 500 m²`, `bedroom_count > 10`, `bathroom_count > 10`, `price_billion > 100 tỷ`) để tránh 1–2 dòng lỗi nhập liệu bẻ gãy hoàn toàn đường hồi quy OLS.
- **Gợi ý lộ trình 5 mô hình:** **M1** OLS baseline → **M2** `log(price_billion)` + `log(area)` → **M3** đa thức & tương tác `area × district_name` → **M4** Ridge trên M3 (ổn định VIF khi mở rộng bậc 2/tương tác) → **M5** Lasso (kiểm chứng chọn lọc biến, xác nhận loại `house_direction` / `balcony_direction`).