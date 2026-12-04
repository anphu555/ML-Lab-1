# Kế Hoạch Kiểm Tra Sau Khi Có Model Linear Regression (Post-Model Diagnostics)

> Tài liệu này bổ sung cho phần `# Sau khi có model` trong [NOTE.md](file:///d:/uni-2026/ML-Lab-1/docs/NOTE.md) và đi kèm script thực thi tự động [post_model_check.py](file:///d:/uni-2026/ML-Lab-1/src/post_model_check.py).

**Mục tiêu:** Kiểm định các giả định Gauss–Markov #2–#5 trên phần dư sau khi fit mô hình, đo lường mức độ ảnh hưởng của các điểm ngoại lai (Leverage / Cook's Distance), thực hiện suy diễn thống kê và đánh giá khả năng tổng quát hóa trên tập Test theo đúng thang đo **tỷ VND**.

---

## 1. Bản đồ Kiểm định Phần dư (Trên tập Train)

> **Lưu ý cho mô hình biến đổi mục tiêu (như M2 `log(price_billion)`):**
> Các kiểm định phần dư ở Mục 1–2 cần thực hiện trên **thang mà OLS tối ưu hóa** (thang `log(y)` cho M2; thang `y` gốc cho M1/M3/M4/M5). Sau đó, ở Mục 4, tất cả mô hình được quy về cùng đơn vị **tỷ VND** trên tập Test để so sánh công bằng.

| # | Giả định / Vấn đề | Biểu đồ & Chỉ số kiểm định | Tiêu chí đạt | Hành động khi vi phạm |
|---|---|---|---|---|
| 1 | **Tuyến tính** ($\mathbb{E}[\epsilon \mid X] = 0$) | **Residuals vs Fitted** kèm đường LOWESS | Đường LOWESS nằm phẳng sát trục $y = 0$, không cong chữ U / chữ S | Thêm biến bậc 2, `log(area)`, hoặc tương tác `area × district_name` (M3) |
| 2 | **Không tương quan $X$ với $\epsilon$** (GM #4) | **Residuals vs từng biến $x_j$** (`area`, `bedroom_count`, `bathroom_count`, `district_name`) | Trung bình phần dư xấp xỉ 0 trên mọi vùng của từng $x_j$ | Kiểm tra biến bị bỏ sót (vd. `published_at`, `project_name`), thêm phi tuyến cho $x_j$ đó |
| 3 | **Phương sai đồng nhất** (GM #2 — Homoscedasticity) | **Scale–Location** ($\sqrt{\|r_{\text{std}}\|}$ vs Fitted), **Breusch–Pagan**, tỷ lệ $\text{std}(e)$ giữa các phân vị Fitted | Dải điểm đều theo chiều ngang; đường LOWESS phẳng; $p_{\text{BP}} \ge 0.05$ (hoặc độ phình phương sai nhỏ trên mẫu lớn) | Chuyển sang `log(price_billion)` (M2), WLS, hoặc dùng sai số chuẩn vững **HC3** cho kiểm định $t$/$F$ |
| 4 | **Sai số độc lập** (GM #3 — No Autocorrelation) | **Durbin–Watson** sau khi sắp xếp theo `published_at`; trung bình phần dư theo từng tháng & từng quận | $\text{DW} \approx 2.0$ (khoảng $[1.5, 2.5]$); phần dư không trôi dần theo tháng | Bổ sung biến thời gian (`days_since_start` / tháng) hoặc hiệu ứng nhóm theo dự án/phường |
| 5 | **Phần dư chuẩn** (GM #5 — tùy chọn cho $t$/$F$) | **Q–Q plot**, Histogram phần dư chuẩn hóa, **Skewness**, **Excess Kurtosis**, **Jarque–Bera** | Điểm bám sát đường chéo Q–Q; $\|\text{skew}\| < 0.5$, kurtosis gần 0 | Với $N \approx 200\text{k}$, CLT giúp $\hat{\beta}$ tiệm cận chuẩn; nhưng đuôi quá nặng cho thấy còn outlier kéo lệch OLS → dùng `log(y)` hoặc lọc/robust regression |
| 6 | **Outlier & Điểm ảnh hưởng** (Influential Points) | **Studentized Residuals** ($\|r_i\| > 3$), **Leverage** ($h_{ii} > 2(p+1)/n$), **Cook's Distance** ($D_i > 4/n$ và $D_i > 1$) | Không có điểm có $D_i > 1$; số điểm vừa leverage cao vừa residual lớn rất ít | Kiểm tra trực tiếp top 10 điểm có $D_i$ cao nhất (lỗi nhập liệu? bán sỉ?), chạy kiểm định độ nhạy (so sánh $\hat{\beta}, R^2$ khi bỏ top influential points) |

> **Cảnh báo quan trọng với mẫu lớn ($N \approx 195\text{k}$):**
> Các kiểm định p-value (Breusch–Pagan, Jarque–Bera, Shapiro–Wilk) có công suất cực lớn nên sẽ bác bỏ $H_0$ ($p < 0.001$) ngay cả với sai lệch không đáng kể về mặt thực tiễn. Luôn đánh giá kết hợp **biểu đồ trực quan** (LOWESS, Q–Q plot) và **độ lớn hiệu ứng** (tỷ lệ phình `std`, skewness, kurtosis, Cook's D).

---

## 2. Suy diễn Thống kê & So sánh Cấu trúc Mô hình

Khi đánh giá các mô hình tuyến tính không chính quy hóa (OLS — M1, M2, M3), chạy thêm `statsmodels.OLS` trên ma trận thiết kế của tập Train để lấy:
- **Kiểm định $t$ và khoảng tin cậy** của từng hệ số (nên dùng `cov_type="HC3"` nếu có heteroscedasticity).
- **Kiểm định $F$ tổng thể** (mô hình có tốt hơn dự báo hằng số không).
- **$R^2$ vs Adjusted $R^2$**, **AIC**, **BIC** để so sánh đánh đổi độ phức tạp vs độ khớp (chỉ so sánh AIC/BIC giữa các mô hình có **cùng thang biến mục tiêu $y$** — không so trực tiếp AIC của mô hình $y$ với mô hình $\log y$ nếu chưa cộng Jacobian $\sum \log y_i$).

### Lưu ý khi chuyển ngược cho M2 (`log(price_billion)`)
- Dự báo ngây thơ $\hat{y}_{\text{naive}} = \exp(\widehat{\log y})$ ước lượng **trung vị** có điều kiện, có xu hướng thiên lệch thấp so với trung bình do bất đẳng thức Jensen ($\mathbb{E}[e^\epsilon] > 1$).
- Cần kiểm tra **Duan's Smearing Estimator**:
  $$\hat{y}_{\text{smear}} = \exp(\widehat{\log y}) \cdot \left(\frac{1}{n}\sum_{i=1}^{n} \exp(e_i)\right)$$
  và chọn phương án cho MAE/RMSE tốt hơn trên Cross-Validation của tập Train (trước khi chấm trên Test).

---

## 3. Đánh giá Tổng quát hóa trên Tập Validation / Test

Sử dụng dữ liệu đọc trực tiếp từ `dataset/processed/vietnam_real_estates_clean.parquet`, chia chuẩn Train/Test 80/20 (`seed=42`) và chấm 5 chỉ số hồi quy chuẩn (MAE, MSE, RMSE, $R^2$, MAPE %):

1. **Bảng chỉ số tổng thể (Train vs Test, đơn vị tỷ VND):**
   - **MAE** (tỷ VND) — ít nhạy outlier, dễ diễn giải trực tiếp.
   - **RMSE** (tỷ VND) — phạt nặng sai số lớn (phản ánh rõ tác động của phân khúc siêu sang / outlier).
   - **$R^2$** — tỷ lệ phương sai giải thích được (đối chiếu với trần lý thuyết $R^2_{\max}$ từ bước kiểm tra trước model).
   - **MAPE (%)** — sai số phần trăm trung bình.
   - *So sánh Train vs Test:*
     - `Train R² >> Test R²`: dấu hiệu Overfitting (đặc biệt cần chú ý ở M3 đa thức/tương tác).
     - `Train R² << Test R²` bất thường (như ở M1 baseline: `0.609` vs `0.732`): dấu hiệu có outlier cực nặng rơi vào tập Train làm phình $SS_{\text{res}}$ / bẻ gãy đường hồi quy!
2. **Phân tích sai số theo phân khúc (Error Slice Analysis trên Test):**
   - Theo khoảng giá thực tế (`<4 tỷ`, `4–7 tỷ`, `7–12 tỷ`, `12–25 tỷ`, `>25 tỷ`).
   - Theo từng quận (`district_name`) — phát hiện quận bị dự báo thiên lệch hệ thống.
   - Theo tháng đăng (`published_at`) — kiểm tra mô hình có bị tụt độ chính xác ở các tháng mới hơn không.

---

## 4. Cách chạy Script Kiểm định Sau Khi Có Model

Sau khi huấn luyện mô hình (vd. `python -m src.train_all`), chạy:

```bash
# Kiểm tra một mô hình cụ thể (đọc trực tiếp từ dataset/processed/vietnam_real_estates_clean.parquet)
python -m src.post_model_check --model m1_ols

# Hoặc truyền rõ đường dẫn dữ liệu / kiểm tra tất cả mô hình đã triển khai
python -m src.post_model_check --model all --data dataset/processed/vietnam_real_estates_clean.parquet
```

**Đầu ra cho mỗi mô hình `<module>`:**
- `eda/output/figures/post_model/<module>_diagnostics.png`: 4 biểu đồ chuẩn (Residuals vs Fitted, Scale–Location, Q–Q Plot, Residuals vs Leverage + Cook's D).
- `eda/output/figures/post_model/<module>_resid_vs_features.png`: Residuals vs `area`, `bedroom_count`, `bathroom_count`, `district_name`, `published_at`.
- `eda/output/post_model_<module>_report.md`: Báo cáo đầy đủ các chỉ số Gauss–Markov, top điểm Cook's D cao nhất, bảng Train/Test metrics và phân tích sai số theo phân khúc.
