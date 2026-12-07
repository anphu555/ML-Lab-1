# Model 4 — Log-Log Polynomial

## 1. Giải thích

M3 đã cho phép mỗi quận có độ dốc riêng theo diện tích, nhưng trong cùng một quận quan hệ giữa diện tích và giá trên thang log vẫn bị ép là một đường thẳng.

Thực tế từ EDA cho thấy diện tích trải rộng từ 15–500 m² (nhóm trên 350 m² đa số là penthouse/căn hộ siêu sang), nên tốc độ tăng giá ở các mức diện tích khác nhau có độ cong chứ không thẳng hoàn toàn. Do đó, M4 thêm số hạng bậc 2 $(\log(\text{area}))^2$ để đường hồi quy uốn theo độ cong này, bám sát hơn cả phân khúc căn nhỏ lẫn căn diện tích lớn.

M4 giữ nguyên quy ước tiền xử lý từ M3 (impute median, `log(area)`, `log1p(rooms)`, chuẩn hóa `StandardScaler` cho các biến số, One-Hot `district_name` với quận tham chiếu Nam Từ Liêm và `min_frequency=50`).

Công thức:

$$
\log(\text{price\_billion}) = b_0 + b_1 \cdot \log(\text{area}) + b_2 \cdot (\log(\text{area}))^2 + b_3 \cdot \operatorname{log1p}(\text{bedroom\_count}) + b_4 \cdot \operatorname{log1p}(\text{bathroom\_count}) + \sum_{k} c_k \cdot \text{district}_k + \sum_{k} d_k \cdot \big(\log(\text{area}) \times \text{district}_k\big)
$$

Đầu ra vẫn ở thang log nên cần quy đổi ngược về tỷ đồng bằng hàm mũ kết hợp hệ số hiệu chỉnh Duan's Smearing (tính trên phần dư tập Train):

$$
\widehat{\text{price\_billion}} = \exp(\widehat{\log\_\text{price}}) \cdot \text{mean}\left(\exp(\text{residual}_{\text{train}})\right)
$$

## 2. Evaluation (Đánh giá model)

| Tập dữ liệu | MAE (tỷ) | RMSE (tỷ) | R² | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| Train | 1.8701 | 4.2050 | 0.6550 | 22.51% |
| Test | 1.9093 | 4.7508 | 0.6098 | 22.67% |