# Model 1 — Baseline OLS

## 1. Giải thích

Model 1 là mô hình hồi quy tuyến tính cơ bản nhất, sử dụng trực tiếp các biến ở thang gốc mà không áp dụng phép biến đổi phi tuyến nào. Mục tiêu của M1 là tạo một mốc chuẩn (baseline) để so sánh hiệu quả cải thiện của các mô hình sau (M2 - M5).

Cách xử lý các biến đầu vào:
- Các biến số area, bedroom_count và bathroom_count được giữ nguyên ở thang gốc (impute giá trị thiếu bằng median trên tập Train).
- Biến district_name được mã hóa One-Hot (bỏ quận tham chiếu Nam Từ Liêm, gộp nhóm các huyện dưới 50 tin trên tập Train).
- Biến mục tiêu price_billion giữ nguyên đơn vị tỷ đồng, giúp diễn giải hệ số trực tiếp theo tiền (tăng 1 m2 hoặc 1 phòng thì giá tăng thêm bao nhiêu tỷ), đồng thời làm cơ sở để quan sát hạn chế của thang gốc khi dữ liệu bị lệch phải và có hiện tượng hình phễu.

Từ đó có công thức:

$$
\text{price\_billion} = b_0 + b_1 \cdot \text{area} + b_2 \cdot \text{bedroom\_count} + b_3 \cdot \text{bathroom\_count} + \sum_{k} c_k \cdot \text{district}_k
$$

Vì đầu ra của mô hình đã ở sẵn đơn vị tỷ đồng nên có thể dùng trực tiếp để dự báo giá mà không cần bước quy đổi ngược.

## 2. Evaluation (Đánh giá model)

| Tập dữ liệu | MAE (tỷ) | RMSE (tỷ) | R² | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| Train | 2.1439 | 4.5399 | 0.5978 | 27.57% |
| Test | 2.2008 | 5.0476 | 0.5596 | 28.02% |
