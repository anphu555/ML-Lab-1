# Model 3 — Log-Log + Tương tác Area × District

## 1. Giải thích

EDA cho thấy quan hệ diện tích – giá khác nhau về độ dốc: khi diện tích tăng, tốc độ tăng giá giữa các quận không giống nhau.

Do đó, M3 thêm số hạng tương tác để độ dốc theo \(\log(A)\) đã chuẩn hóa là \(b1+d_k\) ở nhóm quận \(k\).

M3 giữ nguyên cách tiền xử lý của M2 (impute median, log(area), log1p(rooms), One-Hot `district_name` với tham chiếu Nam Từ Liêm, `min_frequency=50`).

Công thức:

$$
\log(\text{price\_billion}) = b_0 + b_1 z_A + b_2 z_B + b_3 z_C + \sum_{k} c_k \cdot \text{district}_k + \sum_{k} d_k \cdot \big(z_A \times \text{district}_k\big)
$$

Đầu ra vẫn ở thang log nên cần quy đổi ngược về tỷ đồng bằng hàm mũ kết hợp hệ số hiệu chỉnh Duan's Smearing (tính trên phần dư tập Train) như M2:

$$
\widehat{\text{price\_billion}} = \exp(\widehat{\log\_\text{price}}) \cdot \text{mean}\left(\exp(\text{residual}_{\text{train}})\right)
$$

## 2. Evaluation (Đánh giá model)

| Tập dữ liệu | MAE (tỷ) | RMSE (tỷ) | R² | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| Train | 1.8697 | 4.2491 | 0.6477 | 22.65% |
| Test | 1.9014 | 4.7657 | 0.6074 | 22.76% |