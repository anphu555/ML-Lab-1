# Model 4 — Log-Log Interaction

## 1. Giải thích

Do biến giá nhà bị lệch phải mạnh, mô hình lấy log(price_billion) làm biến mục tiêu để giảm độ lệch và ổn định sai số. Bên cạnh đó, trên thực tế cùng tăng thêm diện tích nhưng mức tăng giá ở các quận trung tâm (như Hoàn Kiếm, Ba Đình, Tây Hồ...) và khu vực ngoại thành khác nhau khá rõ, nên mô hình bổ sung thêm biến tương tác giữa diện tích và quận/huyện.

Cách xử lý các biến đầu vào:
- Lấy log(area) để giảm hiện tượng hình phễu và đưa quan hệ giữa diện tích với giá về tuyến tính hơn.
- Dùng log1p(x) = log(1 + x) cho bedroom_count và bathroom_count để tránh lỗi khi gặp giá trị bằng 0 (như căn studio không có phòng ngủ riêng).
- Mã hóa One-Hot cho district_name (bỏ quận tham chiếu Nam Từ Liêm, gộp nhóm các huyện dưới 50 tin trên tập Train).
- Tạo biến tương tác log(area) * district_k để mỗi quận/huyện có một mức ảnh hưởng riêng của diện tích lên giá nhà, thay vì áp chung một tỷ lệ cho cả thành phố.

Từ đó có công thức:

$$
\log(\text{price\_billion}) = b_0 + b_1 \cdot \log(\text{area}) + b_2 \cdot \operatorname{log1p}(\text{bedroom\_count}) + b_3 \cdot \operatorname{log1p}(\text{bathroom\_count}) + \sum_{k} c_k \cdot \text{district}_k + \sum_{k} d_k \cdot \log(\text{area}) \cdot \text{district}_k
$$

Tuy nhiên, đầu ra log(price_billion) không dùng trực tiếp để suy luận giá tiền trên ứng dụng được, nên cần quy đổi ngược về đơn vị tỷ đồng bằng hàm mũ kết hợp hệ số hiệu chỉnh Duan's Smearing (tính trên phần dư tập Train để tránh sai số lệch dưới của hàm exp):

$$
\widehat{\text{price\_billion}} = \exp(\widehat{\log\_\text{price}}) \cdot \text{mean}\left(\exp(\text{residual}_{\text{train}})\right)
$$

## 2. Evaluation (Đánh giá model)

| Tập dữ liệu | MAE (tỷ) | RMSE (tỷ) | R² | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| Train | 1.8697 | 4.2491 | 0.6477 | 22.65% |
| Test | 1.9014 | 4.7657 | 0.6074 | 22.76% |
