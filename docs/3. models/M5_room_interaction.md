# Model 5 — Log-Log Area-Room Interaction

## 1. Giải thích

Từ kết quả EDA ta thấy cả ba biến area, bedroom_count và bathroom_count đều tương quan dương chặt với nhau và với price_billion.
Giá chung cư/ nhà ở không chỉ phụ thuộc vào diện tích hay số phòng riêng lẻ, mà còn vào cách chia phòng trên diện tích (100 mét vuông/ 1 phòng ngủ master + 1 phòng ngủ thường sẽ có giá khác 100 mét vuông/ 4 phòng ngủ nhỏ). Vì vậy, M5 mở rộng bậc 2 cho cả 3 biến số sau khi lấy log để bổ sung thêm các số hạng tương tác chéo giữa diện tích, số phòng ngủ và số phòng tắm (log(area) × log1p(bedroom_count), log(area) × log1p(bathroom_count), log1p(bedroom_count) × log1p(bathroom_count)) cùng bậc 2 của số phòng.

M5 giữ nguyên quy ước tiền xử lý từ M4 (`impute median` cho số phòng thiếu, chuẩn hóa StandardScaler, One-Hot `district_name` mốc Nam Từ Liêm với `min_frequency=50`, và tương tác `log(area) × district_k`).

Công thức:

$$
\begin{aligned}
\log(\text{price\_billion}) =\; & b_0 + b_1 \cdot \log(\text{area}) + b_2 \cdot \operatorname{log1p}(\text{bedroom\_count}) + b_3 \cdot \operatorname{log1p}(\text{bathroom\_count}) \\
& + b_4 \cdot (\log(\text{area}))^2 + b_5 \cdot (\operatorname{log1p}(\text{bedroom\_count}))^2 + b_6 \cdot (\operatorname{log1p}(\text{bathroom\_count}))^2 \\
& + b_7 \cdot \log(\text{area}) \cdot \operatorname{log1p}(\text{bedroom\_count}) + b_8 \cdot \log(\text{area}) \cdot \operatorname{log1p}(\text{bathroom\_count}) \\
& + b_9 \cdot \operatorname{log1p}(\text{bedroom\_count}) \cdot \operatorname{log1p}(\text{bathroom\_count}) \\
& + \sum_{k} c_k \cdot \text{district}_k + \sum_{k} d_k \cdot \big(\log(\text{area}) \times \text{district}_k\big)
\end{aligned}
$$

Đầu ra ở thang log được quy đổi ngược về tỷ đồng bằng hàm mũ kết hợp hệ số hiệu chỉnh Duan's Smearing (tính trên phần dư tập Train):

$$
\widehat{\text{price\_billion}} = \exp(\widehat{\log\_\text{price}}) \cdot \text{mean}\left(\exp(\text{residual}_{\text{train}})\right)
$$

## 2. Evaluation (Đánh giá model)

| Tập dữ liệu | MAE (tỷ) | RMSE (tỷ) | R² | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| Train | 1.8692 | 4.2203 | 0.6525 | 22.43% |
| Test | 1.9155 | 4.8185 | 0.5986 | 22.61% |
