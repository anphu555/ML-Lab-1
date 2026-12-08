# `src/models/` — Các mô hình Linear Regression (M1 - M5)

Tất cả mô hình trong thư mục này đều kế thừa lớp trừu tượng `BaseLinearRegressionModel` tại `src/models/abstract.py` để dùng chung giao diện huấn luyện, đánh giá và tải weight cho ứng dụng (`src/app.py`).

## Danh sách file

| File | Lớp | Mô tả |
| --- | --- | --- |
| `abstract.py` | `BaseLinearRegressionModel` | Lớp cơ sở cung cấp `fit`, `predict`, `predict_one`, `get_coefficients`, `evaluate`, `save`, `load` và hỗ trợ `use_log_target` (kèm Duan's Smearing). |
| `m1_baseline.py` | `M1BaselineModel` | M1 — Baseline OLS trên thang gốc (`price_billion`). |
| `m2_log_log.py` | `M2LogLogModel` | M2 — Log-Log OLS (`log(price_billion)`, `log(area)`, `log1p(rooms)`) kèm Duan's Smearing. |
| `m3_interaction.py` | `M3InteractionModel` | M3 — Log-Log OLS + tương tác `log(area) × district_name`, kèm Duan's Smearing. |
| `m4_polynomial.py` | `M4PolynomialModel` | M4 — Log-Log OLS kết hợp đa thức bậc 2 theo diện tích (`(log(area))^2`) và tương tác `log(area) * district_name` kèm Duan's Smearing. |
| `m5_room_interaction.py` | `M5RoomInteractionModel` | M5 — Log-Log OLS mở rộng từ M4 với đa thức bậc 2 và tương tác đầy đủ giữa `log(area)`, `log1p(bedroom_count)`, `log1p(bathroom_count)` cùng tương tác `log(area) * district_name`, kèm Duan's Smearing. |

## Hướng dẫn thêm model mới (M5)

1. Tạo file `src/models/<ten_model>.py` với class kế thừa `BaseLinearRegressionModel`, khai báo `name`, `description`, `use_log_target = True` và cài đặt `build_preprocessor()` (có thể override `build_regressor()` nếu dùng Ridge/Lasso).
2. Copy một notebook mẫu trong `src/training_notebook/` (ví dụ `m3_interaction.ipynb`), đổi import sang class mới và chạy toàn bộ notebook để kiểm tra, lưu weight ra `src/weights/<ten_model>.joblib` và cập nhật `src/metrics.csv`.
3. Chạy `python -m pytest` để xác nhận toàn bộ unit test đều pass.
