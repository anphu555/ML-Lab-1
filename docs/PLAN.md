# Kế Hoạch Kiểm Tra Dataset Trước Khi Xây Model Linear Regression

## 1. Mục tiêu và Phạm vi

- **Mục tiêu:** Đánh giá hoàn toàn **trước khi xây dựng/fit bất kỳ mô hình nào** xem tập dữ liệu `data/processed/hanoi_apartments_clean.csv` có thỏa mãn các điều kiện tiền đề để làm **Linear Regression tốt** hay không.
- **Cấu trúc biến kiểm tra:**
  - **Label (biến mục tiêu):** `price_billion`
  - **Inputs (8 biến đầu vào):** `area`, `bedroom_count`, `bathroom_count`, `district_name`, `house_direction`, `balcony_direction`, `has_project`, `published_at`
- **Nguyên tắc:**
  - Không dùng lại code cũ; chỉ làm việc trực tiếp trên dữ liệu thô trong CSV.
  - Không fit mô hình dự đoán giá $y$ hay dùng phần dư $e_i$ — toàn bộ kiểm tra chỉ dựa trên thống kê mô tả, tương quan, phân nhóm, biểu đồ không tham số và cấu trúc ma trận $X$.
  - Nên tách sẵn tập Train (80%) để thực hiện các phép thăm dò quyết định phép biến đổi, giữ nguyên tập Test (20%) chưa chạm tới cho giai đoạn mô hình hóa sau này.

---

## 2. Bản đồ Kiểm tra Trước Khi Có Model

| Giai đoạn | Nội dung kiểm tra | Liên hệ quy luật (`PROMPT.md` & Lý thuyết) |
| :--- | :--- | :--- |
| **GĐ 1** | Toàn vẹn dữ liệu, trùng lặp `X`, Pure Error ($R^2_{\max}$), xu hướng `published_at` | Giả định #1 (`{x_i, y_i}` độc lập) & Giới hạn thông tin của dữ liệu |
| **GĐ 2** | Phân phối `price_billion` vs. `log(price_billion)` và độ phân tán theo từng khoảng `area` | Cảnh báo sớm cho Giả định #2 (Homoskedasticity) & #5 (Chuẩn) |
| **GĐ 3** | Pearson vs. Spearman, LOWESS, bậc thang phòng ngủ/tắm, độ dốc theo quận | Điều kiện tiên quyết: Quan hệ tuyến tính & Cộng tính / Tương tác |
| **GĐ 4** | Tần suất nhãn, tỷ lệ `"Không rõ"`, sức mạnh giải thích $\eta^2$ của biến phân loại | Chất lượng biến giả (One-Hot) & Nhiễu do danh mục hiếm |
| **GĐ 5** | Ma trận tương quan giữa các `X`, VIF, Condition Number | Điều kiện bổ sung: Không đa cộng tuyến hoàn hảo / nghiêm trọng |

---

## 3. Các bước thực hiện chi tiết

### Giai đoạn 1: Kiểm toán Dữ liệu, Tính độc lập & Trần nhiễu nội tại

1. **Bước 1.1 — Kiểm tra kiểu dữ liệu, giá trị khuyết và điểm dị biệt thô**
   - Đọc trực tiếp `data/processed/hanoi_apartments_clean.csv`.
   - Kiểm tra giá trị `NaN`/rỗng trên cả 9 cột.
   - Tính bảng phân vị (`min`, `p01`, `p25`, `median`, `mean`, `p75`, `p99`, `max`) cho `price_billion` và các biến số (`area`, `bedroom_count`, `bathroom_count`, `has_project`).
   - *Tiêu chí:* Không có giá trị thiếu hoặc phi lý (như `area <= 0`, `price_billion <= 0`); ghi nhận nếu đuôi `p99–max` nhảy vọt quá xa (nguy cơ outlier kéo lệch OLS).

2. **Bước 1.2 — Kiểm tra trùng lặp Input & Ước lượng trần $R^2_{\max}$ (Giả định #1)**
   - Kiểm tra số dòng trùng lặp hoàn toàn trên 7 biến tĩnh (`area`, `bedroom_count`, `bathroom_count`, `district_name`, `house_direction`, `balcony_direction`, `has_project`) và trên cả 8 biến (gồm `published_at`).
   - Nhóm các dòng có **cùng hệt bộ giá trị input `X`** và tính độ biến thiên giá `price_billion` ngay trong nội bộ từng nhóm giống nhau đó (**Pure Error**):
     $$R^2_{\max} = 1 - \frac{\sum_{g} \sum_{i \in g} (y_{gi} - \bar{y}_g)^2}{\sum_{i} (y_i - \bar{y})^2}$$
   - *Ý nghĩa:* $R^2_{\max}$ là giới hạn trên tuyệt đối mà **mọi mô hình** dùng bộ `X` này đều không vượt qua được. Nếu $R^2_{\max}$ thấp (vd. $< 0.70$), nguyên nhân là dữ liệu thiếu biến phân biệt (tên dự án, tầng, nội thất, phường), không phải lỗi của Linear Regression.

3. **Bước 1.3 — Kiểm tra tính dừng theo thời gian trên `published_at` (Giả định #1)**
   - Trích xuất tháng (`YYYY-MM`) từ `published_at`, thống kê số lượng tin đăng, trung vị `price_billion` và trung vị đơn giá/m² (`price_billion * 1000 / area`) theo từng tháng.
   - *Tiêu chí:* Nếu đơn giá trung vị thay đổi rõ qua các tháng (vd. lệch $> 5\%$–$10\%$), `published_at` không chỉ là nhãn thời gian mà chứa tín hiệu xu hướng giá; cần đưa biến thời gian (như `days_since_start` hoặc `month`) vào tập biến mô hình.

---

### Giai đoạn 2: Kiểm tra Phân phối Label & Dấu hiệu sớm của Phương sai thay đổi

1. **Bước 2.1 — Kiểm tra độ lệch của `price_billion`**
   - Tính `skewness` và `kurtosis`, vẽ Histogram + Boxplot cho `price_billion` và `np.log(price_billion)`.
   - *Tiêu chí:* Nếu `price_billion` lệch phải mạnh ($|\text{skew}| > 1$) còn `log(price_billion)` gần đối xứng ($|\text{skew}| < 0.5$) → cấu trúc giá phù hợp với thang logarit hơn là thang tuyến tính gốc.

2. **Bước 2.2 — Kiểm tra độ phân tán có điều kiện theo khoảng `area` (Cảnh báo sớm Heteroskedasticity)**
   - Chia `area` thành 6–8 khoảng (hoặc 10 phân vị deciles).
   - Trong từng khoảng, tính `std(price_billion)` và `IQR(price_billion)`, song song với `std(log(price_billion))`.
   - *Tiêu chí:* Nếu `std(price_billion)` tăng mạnh từ nhóm diện tích nhỏ lên lớn ($\max(\text{std}) / \min(\text{std}) \ge 2$, dạng hình phễu), trong khi `std(log(price_billion))` giữ ổn định qua các khoảng → dấu hiệu rất mạnh cho thấy OLS trên `price_billion` thô sẽ vi phạm Homoskedasticity, còn `log(price_billion)` sẽ ổn định hơn.

---

### Giai đoạn 3: Kiểm tra Quan hệ Tuyến tính & Tương tác (Model-free)

1. **Bước 3.1 — So sánh Pearson vs. Spearman & Thang Log–Log**
   - Chuyển `published_at` thành biến số liên tục `days_since_start` (số ngày kể từ mốc sớm nhất).
   - Với từng biến `area`, `bedroom_count`, `bathroom_count`, `has_project`, `days_since_start`, tính:
     - Pearson $r(x, y)$ (đo độ thẳng tuyến tính).
     - Spearman $\rho(x, y)$ (đo độ đơn điệu bất kỳ).
     - Pearson trên thang `log–log`: $r(\log x, \log y)$ (với `area`) và thang `lin–log`: $r(x, \log y)$.
   - *Tiêu chí:*
     - $|r|$ cao và gần bằng $|\rho|$ → quan hệ gần thẳng.
     - $|\rho|$ hoặc $r(\log x, \log y)$ vượt trội so với $r(x, y)$ → quan hệ có độ cong / tính nhân.

2. **Bước 3.2 — Đường làm mượt LOWESS & Kiểm tra bước nhảy rời rạc**
   - Lấy mẫu ngẫu nhiên khoảng `10,000` dòng để vẽ Scatter/Hexbin + đường **LOWESS** cho:
     - `area` vs. `price_billion` và `log(area)` vs. `log(price_billion)`.
     - `days_since_start` vs. `price_billion` (và vs. `price_billion * 1000 / area`).
   - Với `bedroom_count` (`1..5`) và `bathroom_count` (`1..5`), vẽ Boxplot và tính bảng chênh lệch trung bình/trung vị giữa các bậc liên tiếp (`1→2`, `2→3`, `3→4`, `4→5`).
   - *Tiêu chí:* Đường LOWESS thẳng và bước nhảy giữa các số phòng tương đối đều → quan hệ tuyến tính tốt. Nếu đường LOWESS gãy khúc hoặc cong rõ ở 2 đầu → cần biến đổi `log` hoặc đa thức bậc 2.

3. **Bước 3.3 — Kiểm tra tính cộng tính vs. Tương tác theo `district_name` và `has_project`**
   - Chọn 6–8 `district_name` nhiều mẫu nhất; trong từng quận, vẽ đường LOWESS `area` vs. `price_billion` và tính đơn giá trung vị (`price_billion * 1000 / area`).
   - Làm tương tự tách theo `has_project = 0` và `has_project = 1`.
   - *Tiêu chí:*
     - Nếu các đường giữa các quận **gần song song** → quan hệ cộng tính (`area + district_name`) đủ tốt.
     - Nếu **độ dốc (tỷ/m²) khác nhau rõ** giữa quận trung tâm và vùng ven → cần tương tác `area × district_name` hoặc chuyển sang mô hình nhân (`log(price_billion)`).

---

### Giai đoạn 4: Kiểm tra Biến Phân loại (`district_name`, `house_direction`, `balcony_direction`) & `has_project`

1. **Bước 4.1 — Thống kê tần suất, độ thưa và nhãn `"Không rõ"`**
   - Đếm số danh mục duy nhất, tỷ lệ `"Không rõ"` / `"Khác"`, và số danh mục hiếm (`< 1%` hoặc `< 50` dòng) của từng biến phân loại.
   - *Tiêu chí:* Nhãn quá hiếm (`< 30–50` dòng) dễ làm hệ số biến giả bị nhiễu; biến có tỷ lệ `"Không rõ"` quá lớn cần kiểm tra xem có mang thông tin giá hay không.

2. **Bước 4.2 — Đo sức mạnh giải thích đơn biến ($\eta^2$) không cần model**
   - Với mỗi biến phân loại (và `has_project`), tính **Correlation Ratio ($\eta^2$)** trên cả `price_billion` và `log(price_billion)`:
     $$\eta^2 = \frac{\text{SS}_{\text{between}}}{\text{SS}_{\text{total}}}$$
   - Kết hợp vẽ Boxplot giá theo từng danh mục và kiểm định Kruskal–Wallis.
   - *Tiêu chí:* Biến có $\eta^2$ đáng kể và các hộp Boxplot phân tách rõ → giữ lại. Biến có $\eta^2 \approx 0$ (giá gần như giống hệt nhau giữa mọi hướng) → có thể loại bỏ để giảm chiều mà không mất thông tin tuyến tính.

---

### Giai đoạn 5: Kiểm tra Đa cộng tuyến & Cấu trúc Ma trận `X`

1. **Bước 5.1 — Tương quan giữa các biến đầu vào**
   - Tính ma trận tương quan Pearson và Spearman giữa `area`, `bedroom_count`, `bathroom_count`, `has_project`, `days_since_start`.
   - Kiểm tra xem `area` có phân bố lệch mạnh theo `district_name` hay `has_project` không (so sánh `mean(area)` theo nhóm).

2. **Bước 5.2 — Tính VIF và Condition Number của `X`**
   - Tính **VIF** (`variance_inflation_factor`) cho nhóm biến số (`area`, `bedroom_count`, `bathroom_count`, `has_project`, `days_since_start`). *(Lưu ý: VIF chỉ hồi quy các biến $X$ với nhau, không đụng đến `price_billion`)*.
   - Kiểm tra hạng ma trận và **Condition Number** sau khi chuẩn hóa biến số và One-Hot Encoding các biến phân loại với `drop_first=True` (tránh bẫy biến giả).
   - *Tiêu chí:*
     - $\text{VIF} < 5$: ổn định.
     - $5 \le \text{VIF} < 10$: cảnh báo đa cộng tuyến trung bình.
     - $\text{VIF} \ge 10$ hoặc Condition Number $> 30$: đa cộng tuyến nặng, cần bỏ/gộp biến trùng hoặc dùng Regularization khi xây model sau này.

---

## 4. Bảng Quyết Định Trước Khi Xây Model (Pre-Modeling Checklist)

| Câu hỏi kiểm chứng | Điều kiện Đạt cho Linear thô | Điều kiện Đạt sau Biến đổi (vẫn là Linear) | Dấu hiệu Cảnh báo / Chưa đủ tốt |
| :--- | :--- | :--- | :--- |
| **1. Thông tin dữ liệu ($R^2_{\max}$)** | $R^2_{\max}$ cao ($\ge 0.85$) | $R^2_{\max}$ khá ($\ge 0.75$–$0.85$) | $R^2_{\max} < 0.70$ (thiếu feature quan trọng) |
| **2. Phân phối & Độ phình phương sai** | `skew(y)` nhỏ, `std(y)` đều theo `area` | `skew(log y)` nhỏ, `std(log y)` ổn định | Cả `y` và `log(y)` đều phình phương sai mạnh |
| **3. Độ thẳng (LOWESS & Pearson/Spearman)** | LOWESS thẳng trên `X -> y` | LOWESS thẳng trên `log–log` hoặc thêm `X²` | Đường cong phức tạp nhiều đỉnh/đáy |
| **4. Tính cộng tính theo nhóm** | Độ dốc `area -> y` giống nhau các quận | Khác độ dốc nhưng khắc phục bằng `area × district` / `log` | Biến động giá hỗn loạn theo từng cụm nhỏ |
| **5. Độ nhiễu & Đa cộng tuyến của `X`** | Các biến có tín hiệu ($\eta^2 > 0$), $\text{VIF} < 5$ | Loại biến hướng nhiễu, $\text{VIF} < 10$ | $\text{VIF} \ge 10$ diện rộng, phần lớn nhãn quá thưa |

**Kết luận hành động ngay sau khi chạy xong kế hoạch:**
- Nếu đạt ở cột **Điều kiện Đạt cho Linear thô** → Tiến hành xây OLS chuẩn trên biến gốc.
- Nếu đạt ở cột **Điều kiện Đạt sau Biến đổi** → Tiến hành xây Linear Regression với đúng các phép biến đổi đã chứng minh ở trên (ví dụ `log(price_billion)`, thêm tương tác `area × district_name`, đưa `published_at` vào, lọc biến phân loại nhiễu), sau đó mới kiểm tra lại phần dư theo [PROMPT.md](file:///d:/uni-2026/ML-Lab-1/PROMPT.md).
- Nếu rơi vào cột **Cảnh báo** ở mục (1) hoặc (3) → Cần bổ sung thêm dữ liệu/đặc trưng mới trước khi kỳ vọng mô hình tuyến tính đạt độ chính xác cao.
