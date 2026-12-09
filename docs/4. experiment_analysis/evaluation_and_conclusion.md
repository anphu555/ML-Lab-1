# Evaluation, Comparison of Results & Conclusion

Tài liệu này tổng hợp kết quả đánh giá, so sánh hiệu năng giữa 5 mô hình Linear Regression (`M1` – `M5`) dựa trên dữ liệu chuẩn từ `src/metrics.csv`, phân tích sai số và rút ra kết luận lựa chọn mô hình tối ưu cho bài toán dự đoán giá chung cư Hà Nội.

---

## 1. Tổng hợp cấu hình và kết quả đánh giá (M1 – M5)

### 1.1. Tóm tắt cấu hình 5 mô hình

| Mô hình | Thang biến mục tiêu | Thay đổi chính so với mô hình trước | Hệ số Duan's Smearing ($\hat{\phi}$) | Số hệ số | Thời gian fit (s) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **M1 Baseline** | Thang gốc (`tỷ VND`) | Mô hình tuyến tính cộng tính chuẩn (không biến đổi phi tuyến) | 1.0000 | 23 | 0.202 |
| **M2 Log-Log** | `log(price_billion)` | Lấy `log(price_billion)`, `log(area)`, `log1p(bedroom/bathroom)` | 1.0434 | 23 | 0.327 |
| **M3 Interaction** | `log(price_billion)` | Thêm tương tác `log(area) × district_k` | 1.0419 | 43 | 0.696 |
| **M4 Log-Log Polynomial** | `log(price_billion)` | Thêm bậc 2 `(log(area))²` | 1.0410 | 44 | 0.949 |
| **M5 Area-Room Interaction** | `log(price_billion)` | Mở rộng bậc 2 & tương tác chéo giữa `log(area)` và `log1p(rooms)` | 1.0406 | 49 | 0.722 |

### 1.2. Bảng so sánh chỉ số trên tập Train và Test

| Mô hình | Train MAE (tỷ) | Test MAE (tỷ) | Train RMSE (tỷ) | Test RMSE (tỷ) | Train $R^2$ | Test $R^2$ | Train MAPE (%) | Test MAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M1 Baseline** | 2.1439 | 2.2008 | 4.5399 | 5.0476 | 0.5978 | 0.5596 | 27.57% | 28.02% |
| **M2 Log-Log** | 1.9081 | 1.9464 | 4.4950 | 5.0246 | 0.6057 | 0.5636 | 22.98% | 23.13% |
| **M3 Interaction** | 1.8697 | **1.9014** | 4.2491 | 4.7657 | 0.6477 | 0.6074 | 22.65% | 22.76% |
| **M4 Log-Log Polynomial** | 1.8701 | 1.9093 | **4.2050** | **4.7508** | **0.6550** | **0.6098** | 22.51% | 22.67% |
| **M5 Area-Room Interaction** | **1.8692** | 1.9155 | 4.2203 | 4.8185 | 0.6525 | 0.5986 | **22.43%** | **22.61%** |

### 1.3. Mức độ chênh lệch Train – Test (Generalization Gap) và cải thiện so với Baseline (M1)

| Mô hình | $\Delta R^2$ (Train − Test) | $\Delta$ RMSE (Test − Train, tỷ) | $\Delta$ MAE (Test − Train, tỷ) | Cải thiện Test $R^2$ vs M1 | Giảm Test RMSE vs M1 | Giảm Test MAPE vs M1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **M1 Baseline** | +0.0383 | +0.5077 | +0.0569 | — | — | — |
| **M2 Log-Log** | +0.0422 | +0.5296 | +0.0383 | +0.0040 | -0.0229 tỷ (-0.45%) | -4.89 đpt |
| **M3 Interaction** | +0.0403 | +0.5166 | +0.0316 | +0.0478 | -0.2818 tỷ (-5.58%) | -5.26 đpt |
| **M4 Log-Log Polynomial** | +0.0451 | +0.5458 | +0.0392 | **+0.0503** | **-0.2968 tỷ (-5.88%)** | -5.35 đpt |
| **M5 Area-Room Interaction** | **+0.0538** | **+0.5982** | +0.0462 | +0.0391 | -0.2290 tỷ (-4.54%) | **-5.41 đpt** |

> **Ghi chú ký hiệu:** `đpt` = điểm phần trăm (percentage points). Các giá trị in đậm ở Bảng 1.2 đánh dấu mô hình tốt nhất theo từng chỉ số; ở Bảng 1.3 đánh dấu mức cải thiện cao nhất (hoặc mức gap lớn nhất ở cột chênh lệch Train − Test).

---

## 2. Evaluation and Comparison of Results (Đánh giá & So sánh kết quả)

Toàn bộ 5 mô hình được đánh giá công bằng trên cùng tập chia chuẩn 80/20 từ `data.loader.load_split()` (**89,121** mẫu Train và **22,281** mẫu Test, `seed=42`) theo đúng đơn vị gốc (`tỷ VND`). Các mô hình dùng thang mục tiêu log (`M2` – `M5`) đều được quy đổi ngược bằng hệ số hiệu chỉnh Duan's Smearing tính riêng trên tập Train để tránh rò rỉ dữ liệu.

### 2.1. So sánh tiến trình cải thiện từ M1 đến M5

![So sánh hiệu năng Train vs Test của 5 mô hình M1 – M5](images/fig1_metrics_comparison.png)

Quan sát Bảng 1.2, Bảng 1.3 và Biểu đồ 1 cho thấy hiệu năng phát triển rõ rệt theo từng giả thuyết mô hình hóa, nhưng bắt đầu **bão hòa và suy giảm tổng quát hóa ở M5**:

1. **M1 Baseline → M2 Log-Log (Bước nhảy lớn nhất về sai số tương đối):**
   - Giữ nguyên **23 hệ số** nhưng chuyển sang thang `log-log` giúp giảm mạnh `Test MAPE` từ **28.02% xuống 23.13%** (-4.89 đpt) và `Test MAE` từ **2.2008 xuống 1.9464 tỷ** (-11.6%).
   - Tuy nhiên, `Test R²` chỉ tăng nhẹ (**0.5596 → 0.5636**) và `Test RMSE` giảm ít (**5.0476 → 5.0246 tỷ**). Nguyên nhân là vì `M2` vẫn ép mọi quận dùng chung một độ dốc diện tích duy nhất, nên sai số ở các căn diện tích lớn thuộc quận trung tâm đắt đỏ vẫn còn cao và bị bình phương nặng trong `RMSE`.

2. **M2 Log-Log → M3 Interaction (Bước nhảy lớn nhất về $R^2$ và RMSE):**
   - Bổ sung tương tác `log(area) × district_k` (tăng từ 23 lên **43 hệ số**) tạo bước cải thiện mạnh nhất trong chuỗi thử nghiệm: `Test R²` nhảy vọt từ **0.5636 lên 0.6074** (+0.0438), `Test RMSE` giảm sâu từ **5.0246 xuống 4.7657 tỷ** (-0.2589 tỷ), đồng thời đạt **`Test MAE` thấp nhất toàn cục (1.9014 tỷ)** và `Gap` nhỏ nhất trong nhóm log-log ($\Delta R^2 = +0.0403$).
   - Điều này khẳng định phát hiện từ EDA: **đơn giá theo $\text{m}^2$ và tốc độ tăng giá theo diện tích khác biệt rất lớn giữa các quận Hà Nội**.

3. **M3 Interaction → M4 Log-Log Polynomial (Đạt đỉnh hiệu năng tổng thể trên tập Test):**
   - Chỉ thêm **1 hệ số duy nhất** $(\log(\text{area}))^2$ (tổng **44 hệ số**) nhưng tiếp tục cải thiện cả hai chỉ số giải thích phương sai và sai số lớn: **`Test R²` đạt cao nhất (0.6098)** và **`Test RMSE` thấp nhất (4.7508 tỷ)**, `Test MAPE` giảm thêm còn **22.67%**.
   - Số hạng bậc 2 giúp đường hồi quy uốn cong linh hoạt hơn ở hai đầu diện tích (căn hộ nhỏ và penthouse/căn diện tích lớn trên 350 $\text{m}^2$). Dù `Test MAE` nhích nhẹ (+0.0079 tỷ so với M3), mức cải thiện ở `RMSE` và `R²` cho thấy M4 xử lý tốt hơn các sai số lớn.

4. **M4 Log-Log Polynomial → M5 Area-Room Interaction (Dấu hiệu quá khớp nhẹ và giảm tổng quát hóa):**
   - Mở rộng thêm 5 số hạng bậc 2 và tương tác chéo giữa diện tích – số phòng ngủ – số phòng tắm (tổng **49 hệ số**) giúp `Test MAPE` nhích nhẹ xuống thấp nhất (**22.61%**) và `Train MAE` thấp nhất (**1.8692 tỷ**).
   - Tuy nhiên, trên tập Test thì **`Test R²` tụt từ 0.6098 xuống 0.5986** (thấp hơn cả M3) và **`Test RMSE` tăng mạnh từ 4.7508 lên 4.8185 tỷ** (+0.0677 tỷ). Đồng thời **Generalization Gap của M5 lớn nhất trong 5 mô hình** ($\Delta R^2 = +0.0538$, $\Delta\text{RMSE} = +0.5982$ tỷ).
   - **Giải thích:** Số phòng ngủ và số phòng tắm tương quan rất mạnh với diện tích (đa cộng tuyến bậc cao khi nhân chéo), lại có tỷ lệ khuyết dữ liệu đáng kể (9.88% và 15.47% phải impute bằng median). Khi quy đổi ngược bằng hàm mũ $\exp(\cdot)$ ở đuôi phải, nhiễu từ các tổ hợp diện tích–số phòng hiếm bị khuếch đại, làm xấu `RMSE` và `R²` trên tập Test.

---

### 2.2. Đối chiếu Giá thực tế vs Giá dự đoán & Độ chính xác thực tế trên tập Test

![Đối chiếu Giá thực tế vs Giá dự đoán của cả 5 mô hình M1 – M5](images/fig2_actual_vs_predicted.png)

Bảng bổ trợ dưới đây tổng hợp các chỉ số thực dụng trên tập Test (**22,281** căn hộ) cho cả 5 mô hình:

| Mô hình | Số mẫu dự đoán $\le 0$ | MedAE (tỷ) | Tỷ lệ sai số $\le \pm 10\%$ | Tỷ lệ sai số $\le \pm 20\%$ | Tỷ lệ sai số $\le \pm 30\%$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **M1 Baseline** | **47** | 1.307 | 27.1% | 49.7% | 67.6% |
| **M2 Log-Log** | 0 | 1.083 | 32.7% | 57.7% | 74.4% |
| **M3 Interaction** | 0 | 1.065 | 33.5% | 58.5% | 75.2% |
| **M4 Log-Log Polynomial** | 0 | 1.049 | **33.8%** | 58.6% | 75.4% |
| **M5 Area-Room Interaction** | 0 | **1.042** | **33.8%** | **58.9%** | **75.7%** |

Các nhận xét chính từ Biểu đồ 2 và bảng trên:
- **Khắc phục triệt để lỗi giá âm:** `M1 Baseline` dự đoán giá $\le 0$ cho **47 mẫu** thực tế trên tập Test (chủ yếu là căn hộ diện tích nhỏ ở ngoại thành, tương khớp với kịch bản minh họa `-2.45 tỷ` trong [app_report.md](../5.%20app/app_report.md)). Toàn bộ `M2` – `M5` đảm bảo đầu ra luôn dương (**0 mẫu** $\le 0$).
- **Mức độ chính xác thực tế tăng rõ rệt:** Từ `M1` sang `M4`, sai số trung vị (`MedAE`) giảm từ **1.307 tỷ xuống 1.049 tỷ** (-19.7%), và tỷ lệ căn hộ được dự đoán trong biên độ $\pm 20\%$ tăng từ **49.7% lên 58.6%** (+8.9 đpt), trong biên độ $\pm 30\%$ đạt **75.4%** (+7.8 đpt).
- **Hiệu chuẩn theo 10 phân vị giá (ô dưới bên phải của Biểu đồ 2):** Cả 5 mô hình đều bám rất sát đường lý tưởng $y = \hat{y}$ trong dải giá phổ thông từ **3 đến 12 tỷ**. Ở phân vị cao nhất (trung bình thực tế ~23 tỷ), mọi mô hình tuyến tính đều có xu hướng **dự đoán thấp hơn thực tế (under-predict)** do phần lớn giá trị của căn hộ siêu sang/penthouse nằm ở các yếu tố ngoài 4 biến đầu vào (dự án hạng sang, view hồ, nội thất). Tuy vậy, `M3`, `M4`, `M5` kéo đường dự đoán lên sát thực tế hơn rõ rệt so với `M2`.

---

### 2.3. Chẩn đoán phần dư (Residual Diagnostics)

![Chẩn đoán phần dư và độ phủ độ chính xác trên tập Test M1 – M5](images/fig3_residual_diagnostics.png)

- **Giảm độ tán xạ phần dư:** Độ lệch chuẩn phần dư `Std(res)` trên tập Test giảm dần từ **5.05 tỷ (M1)** → **5.02 tỷ (M2)** → **4.76 tỷ (M3)** → **4.75 tỷ (M4)**, sau đó tăng ngược lên **4.82 tỷ (M5)** — phản ánh trực tiếp nguyên nhân `RMSE` của M5 kém đi.
- **Hiện tượng phương sai thay đổi (Heteroscedasticity / hình phễu):** Ở thang gốc (`tỷ VND`), biên độ phần dư vẫn mở rộng khi giá dự đoán $\hat{y} > 15$ tỷ ở cả 5 mô hình, cho thấy phương sai sai số tỷ lệ thuận với mức giá (đặc trưng cố hữu của thị trường bất động sản). Tuy nhiên ở vùng giá phổ thông ($\hat{y} \le 12$ tỷ), đám mây phần dư của `M3` – `M5` cân đối quanh đường $0$ và thu gọn đáng kể so với `M1` (vốn bị lệch dương rõ ở vùng giá thấp gần 0).
- **Độ phủ độ chính xác (ô dưới bên phải Biểu đồ 3):** Đường cong của `M2` – `M5` nằm cao hơn hẳn `M1` trên toàn bộ dải ngưỡng sai số `5% – 60%`. Trong nhóm `M3` – `M5`, ba đường gần như chồng khít nhau, cho thấy ở phần lớn phân khúc phổ thông (80% thị trường) hiệu năng gần tương đương, và sự khác biệt quyết định nằm ở khả năng kiểm soát sai số lớn (RMSE / $R^2$) tại đuôi phải.

---

### 2.4. Phân tích sai số chi tiết (Error Slicing theo Phân khúc giá & Quận)

![Heatmap Error Slicing theo Phân khúc giá và Top 12 Quận cho M1 – M5](images/fig4_error_slicing.png)

#### A. Sai số theo 5 phân khúc giá (Test set)

| Phân khúc giá | Số mẫu (`n`) | M1 MAPE / MAE | M2 MAPE / MAE | M3 MAPE / MAE | M4 MAPE / MAE | M5 MAPE / MAE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **< 3 tỷ** | 1,120 | 62.5% / 1.38 tỷ | 51.1% / 1.09 tỷ | **50.3% / 1.07 tỷ** | 52.7% / 1.12 tỷ | 52.3% / 1.11 tỷ |
| **3–5 tỷ** | 5,337 | 34.8% / 1.41 tỷ | 27.3% / 1.11 tỷ | 26.5% / 1.08 tỷ | 25.6% / 1.04 tỷ | **25.3% / 1.02 tỷ** |
| **5–8 tỷ** | 7,951 | 23.8% / 1.49 tỷ | 18.8% / 1.18 tỷ | 18.4% / 1.15 tỷ | **17.7% / 1.11 tỷ** | 17.8% / 1.12 tỷ |
| **8–15 tỷ** | 6,145 | 21.4% / 2.21 tỷ | **18.4% / 1.92 tỷ** | 18.6% / 1.95 tỷ | 19.1% / 2.01 tỷ | 19.1% / 2.01 tỷ |
| **> 15 tỷ** | 1,728 | **28.1%** / 8.38 tỷ | 29.1% / 8.70 tỷ | 28.4% / **8.26 tỷ** | 29.8% / 8.43 tỷ | 30.0% / 8.54 tỷ |

- **Vùng hoạt động tốt nhất (`5–15 tỷ`, chiếm 63.3% tập Test):** `M3` và `M4` đạt độ chính xác rất tốt, đặc biệt phân khúc đông nhất **5–8 tỷ** (7,951 mẫu) có `MAPE` chỉ **17.7%** và `MAE = 1.11 tỷ` ở `M4` (giảm hơn 6 đpt so với M1).
- **Hai vùng khó dự đoán nhất:**
  - **Phân khúc `< 3 tỷ` (5.0% mẫu):** `MAE` thực tế chỉ khoảng **1.07 – 1.12 tỷ**, nhưng do mẫu số giá rất nhỏ nên `MAPE` bị đẩy lên **50.3% – 52.7%**. Đây cũng là nhóm bao gồm nhiều căn tập thể cũ, chung cư mini hoặc nhà ở xã hội có mặt bằng giá thấp hơn nhiều so với trung bình quận.
  - **Phân khúc `> 15 tỷ` (7.8% mẫu):** Dù `MAPE` ở mức ~28% – 30%, nhưng **`MAE` vọt lên 8.26 – 8.70 tỷ**. Chính nhóm căn hộ siêu sang/penthouse này là nguồn gốc chính tạo ra độ lệch lớn của `RMSE` toàn cục (4.75 tỷ so với `MAE` chỉ 1.91 tỷ). Ở nhóm này, `M5` có sai số xấu nhất (`MAPE = 30.0%`, `MAE = 8.54 tỷ`), củng cố kết luận rằng tương tác diện tích–số phòng dễ gây bất ổn ở đuôi phải.

#### B. Sai số theo Top 12 quận nhiều mẫu nhất (Test set)

- **Nhóm quận dự đoán chính xác nhất (`MAPE` của M4 < 20%):**
  - **Gia Lâm** (`n = 1,775`): `MAPE` giảm ấn tượng từ **21.6% (M1) → 12.9% (M4)** (`MAE` chỉ ~0.55 tỷ). Lý do: nguồn cung tại Gia Lâm tập trung chủ yếu ở các đại đô thị quy hoạch đồng bộ (như Vinhomes Ocean Park) nên đơn giá theo diện tích rất đồng nhất.
  - **Nam Từ Liêm** (`n = 3,589`, **18.4%**) và **Hà Đông** (`n = 2,326`, **19.0%**, giảm gần 10 đpt so với M1 **28.8%**): nguồn cung căn hộ thương mại mới dồi dào, mặt bằng giá có quy luật rõ theo diện tích.
- **Nhóm quận có sai số cao nhất (`MAPE` của M4 > 31%):**
  - **Hai Bà Trưng** (**33.2%**), **Tây Hồ** (**32.0%**, giảm mạnh từ **44.3%** ở M1 nhưng `MAE` vẫn cao ~4.61 tỷ), và **Đống Đa** (**31.5%**).
  - **Nguyên nhân thực tế:** Đây là các quận nội đô lâu đời có **độ phân hóa sản phẩm cực lớn trong cùng một quận** — tồn tại song song giữa chung cư/tập thể cũ giá 3–5 tỷ và dự án hạng sang/view hồ giá 15–50+ tỷ dù diện tích và số phòng tương đương. Khi mô hình chỉ có biến cấp quận (`district_name`) mà không có tên dự án hay độ tuổi tòa nhà, sai số nội quận tại các khu vực này khó giảm sâu hơn bằng hồi quy tuyến tính thuần túy.

---

## 3. Conclusion (Kết luận)

### 3.1. Lựa chọn mô hình tối ưu

Dựa trên toàn bộ kết quả đánh giá định lượng, chẩn đoán phần dư và phân tích sai số trên tập Test (**22,281** căn hộ), **M4 (Log-Log Polynomial)** được chọn làm mô hình tối ưu nhất cho bài toán dự đoán giá chung cư Hà Nội trong khuôn khổ 5 mô hình Linear Regression:

- **Hiệu năng tổng thể tốt nhất trên tập Test:** Đạt **`Test R²` cao nhất (0.6098)** và **`Test RMSE` thấp nhất (4.7508 tỷ, giảm 5.88% so với Baseline M1)**, đồng thời giữ `Test MAPE` (**22.67%**) và `MedAE` (**1.049 tỷ**) gần sát mức tốt nhất, với **58.6%** căn hộ được dự đoán trong biên độ $\pm 20\%$ và **75.4%** trong biên độ $\pm 30\%$.
- **An toàn và thực tế khi triển khai:** Loại bỏ hoàn toàn hiện tượng dự đoán giá âm (`0` mẫu $\le 0$ so với `47` mẫu ở M1), độ phức tạp vẫn gọn nhẹ (**44 hệ số**, chỉ nhiều hơn M3 đúng 1 hệ số bậc 2), thời gian huấn luyện nhanh (**0.949 giây**) và đã được tích hợp làm mô hình mặc định trên ứng dụng Streamlit ([app_report.md](../5.%20app/app_report.md)).
- **So với các ứng viên còn lại:**
  - **M3 (Interaction)** là phương án thay thế rất sát nút nếu ưu tiên sự tối giản, `Test MAE` thấp nhất (**1.9014 tỷ**) và mức chênh lệch Train–Test nhỏ nhất trong nhóm log-log ($\Delta R^2 = +0.0403$).
  - **M5 (Area-Room Interaction)** không được chọn vì việc thêm 5 số hạng tương tác diện tích–số phòng làm suy giảm khả năng tổng quát hóa (`Test R²` tụt còn **0.5986**, `Test RMSE` tăng lên **4.8185 tỷ**, Generalization Gap lớn nhất **+0.0538**) dù chỉ cải thiện không đáng kể ở `Test MAPE` (-0.06 đpt so với M4).

### 3.2. Các phát hiện chính (Key Takeaways)

1. **Biến đổi Log-Log kết hợp Duan's Smearing là nền tảng bắt buộc:** Xử lý hiệu quả phân phối lệch phải mạnh của giá bất động sản, loại bỏ hoàn toàn dự đoán âm và đóng góp mức giảm lớn nhất cho sai số tương đối (`Test MAPE`: **28.02% → 23.13%**).
2. **Tương tác `diện tích × quận` tạo bước đột phá lớn nhất về khả năng giải thích:** Nâng `Test R²` từ **0.5636 → 0.6074** (+0.0438), khẳng định mặt bằng đơn giá theo $\text{m}^2$ có sự phân hóa sâu sắc theo địa bàn quận/huyện.
3. **Tăng độ phức tạp cần có chọn lọc:** Thêm 1 số hạng bậc 2 cho diện tích (**M4**) mang lại giá trị thực tế, nhưng mở rộng tương tác chéo với các biến số phòng tương quan chặt và khuyết nhiều dữ liệu (**M5**) lại khuếch đại nhiễu ở đuôi phải khi quy đổi ngược bằng hàm mũ.
4. **Độ tin cậy cao nhất ở phân khúc đại chúng và đô thị đồng bộ:** Mô hình hoạt động ổn định nhất ở phân khúc **5–15 tỷ** (chiếm 63.3% tập Test, `MAPE` **17.7% – 19.1%**) và các quận có nguồn cung đại đô thị đồng nhất như **Gia Lâm** (**12.9%**), **Nam Từ Liêm** (**18.4%**) và **Hà Đông** (**19.0%**).

### 3.3. Hạn chế hiện tại (Limitations)

- **Giới hạn tập đặc trưng (chỉ 4 biến tĩnh):** $R^2 \approx 0.61$ cho thấy vẫn còn khoảng **39%** phương sai giá chưa được giải thích. Việc thiếu thông tin về **tên dự án, chủ đầu tư, phân khúc/độ tuổi tòa nhà (tập thể cũ vs chung cư cao cấp), nội thất, tầng/hướng và pháp lý** là nguyên nhân chính khiến sai số tại các quận nội đô phân hóa mạnh (**Hai Bà Trưng, Tây Hồ, Đống Đa**) vẫn ở mức `31% – 33%`.
- **Sai số tuyệt đối lớn ở phân khúc siêu sang (`> 15 tỷ`):** Nhóm penthouse/căn hộ hạng sang có `MAE` lên tới **8.43 tỷ** và có xu hướng bị dự đoán thấp hơn thực tế (under-predict), kéo `RMSE` toàn cục cao hơn nhiều so với `MAE`.
- **Gộp nhóm các huyện ít dữ liệu:** 6 huyện có dưới 50 tin trên tập Train (`Mê Linh`, `Quốc Oai`, `Thường Tín`, `Sóc Sơn`, `Sơn Tây`, `Ba Vì`) bị gộp chung vào nhóm `Other`, nên mô hình chưa phân biệt được mặt bằng giá riêng giữa từng huyện ngoại thành này.
- **Chưa phản ánh yếu tố thời gian (Time Drift):** Mô hình chưa đưa biến thời điểm giao dịch/đăng tin vào để bắt xu hướng biến động giá theo thời gian của thị trường Hà Nội.

### 3.4. Hướng phát triển tiếp theo (Future Work)

- **Bổ sung và làm giàu đặc trưng:** Thu thập hoặc khai thác thêm các đặc trưng có sức giải thích cao như tọa độ/khoảng cách tới trung tâm, loại hình căn hộ (thương mại, tập thể cũ, nhà ở xã hội, penthouse), phân hạng dự án, tình trạng nội thất và thời gian đăng tin.
- **Áp dụng điều chuẩn và mở rộng sang mô hình phi tuyến:** Sử dụng **Ridge / Lasso / ElasticNet** khi mở rộng nhiều biến tương tác để kiểm soát đa cộng tuyến; đồng thời thử nghiệm và so sánh với các mô hình phi tuyến dạng cây (**Random Forest, XGBoost, LightGBM, CatBoost**) vốn xử lý tốt hơn tương tác phức tạp và giá trị khuyết.
- **Nâng cấp trải nghiệm dự đoán trên ứng dụng:** Bổ sung **khoảng tin cậy dự đoán (Prediction Interval)** theo phân khúc giá/quận để người dùng biết rõ biên độ dao động thực tế thay vì chỉ nhận một con số dự đoán đơn lẻ.
