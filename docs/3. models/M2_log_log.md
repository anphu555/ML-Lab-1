# Model 2 — Log-Log

## 1. Giải thích

Nhận thấy từ EDA biến price bị lệch phải mạnh, khi lấy log(price_billion) thì phân phối có xu hướng gần giống phân phối chuẩn hơn (giảm độ lệch của dữ liệu).

Quan sát từ các biểu đồ scatter plot:
- Lấy log(area) giúp giảm hiện tượng hình phễu (độ xòe giữa log(area) và log(price_billion) thu hẹp rõ so với giữa area và price_billion).
- Lấy log cho bedroom_count và bathroom_count tạo được quan hệ tuyến tính rõ hơn so với không biến đổi. Tuy nhiên trên thực tế có thể gặp trường hợp giá trị bằng 0 (căn studio không có phòng ngủ riêng...), nên thay vì dùng log trực tiếp ta dùng log1p(x) = log(1 + x).
- Biến district_name được mã hóa One-Hot (bỏ quận tham chiếu Nam Từ Liêm, gộp nhóm các huyện dưới 50 tin trên tập Train).

Từ đó có công thức:

$$
\log(\text{price\_billion}) = b_0 + b_1 \cdot \log(\text{area}) + b_2 \cdot \operatorname{log1p}(\text{bedroom\_count}) + b_3 \cdot \operatorname{log1p}(\text{bathroom\_count}) + \sum_{k} c_k \cdot \text{district}_k
$$

Tuy nhiên, đầu ra log(price_billion) không dùng trực tiếp để suy luận giá tiền trên ứng dụng được, nên cần quy đổi ngược về đơn vị tỷ đồng bằng hàm mũ kết hợp hệ số hiệu chỉnh Duan's Smearing (tính trên phần dư tập Train để tránh sai số lệch dưới của hàm exp):

$$
\widehat{\text{price\_billion}} = \exp(\widehat{\log\_\text{price}}) \cdot \text{mean}\left(\exp(\text{residual}_{\text{train}})\right)
$$

## 2. Evaluation (Đánh giá model)

| Tập dữ liệu | MAE (tỷ) | RMSE (tỷ) | R² | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| Train | 1.9081 | 4.4950 | 0.6057 | 22.98% |
| Test | 1.9464 | 5.0246 | 0.5636 | 23.13% |
