# Đề xuất 5 mô hình Linear Regression (M1 - M5)

Tài liệu này trình bày chuỗi 5 mô hình Linear Regression được xây dựng tăng dần từ kết quả EDA. Mỗi mô hình chỉ bổ sung một thay đổi chính so với mô hình trước đó để dễ so sánh hiệu quả và dễ giải thích lý do lựa chọn từng phép biến đổi.

## 1. Quy ước tiền xử lý chung (fit trên tập Train)

Để so sánh công bằng và tránh Data Leakage, cả 5 mô hình dùng chung các bước tiền xử lý sau trên tập Train:

- Impute giá trị thiếu bằng median cho `bedroom_count` (thiếu 9.88%) và `bathroom_count` (thiếu 15.47%).
- Mã hóa One-Hot cho `district_name` với ngưỡng `min_frequency = 50` để tự động gom 5 huyện dưới 50 tin (Quốc Oai, Thường Tín, Sóc Sơn, Sơn Tây, Ba Vì) vào nhóm Other; chọn Nam Từ Liêm làm quận tham chiếu.
- Không cắt thêm đuôi phải của `area` và `price_billion` bằng IQR hay p99 vì 91.6% tin trên 350 $\text{m}^2$ là penthouse/căn hộ siêu sang có thật thuộc các dự án lớn.

Giải thích ký hiệu $\sum_{k} c_k \cdot \text{district}_k$ dùng trong các công thức bên dưới:
- Vì `district_name` là biến dạng chữ nên sau khi One-Hot Encoding (bỏ quận tham chiếu Nam Từ Liêm), mỗi quận $k$ còn lại trở thành một biến nhị phân $\text{district}_k \in \{0, 1\}$ (bằng 1 nếu căn hộ thuộc quận $k$, bằng 0 nếu không) đi kèm hệ số hồi quy $c_k$:
$$
\sum_{k} c_k \cdot \text{district}_k = c_{\text{Cầu Giấy}} \cdot \text{district}_{\text{Cầu Giấy}} + c_{\text{Hoàn Kiếm}} \cdot \text{district}_{\text{Hoàn Kiếm}} + c_{\text{Hà Đông}} \cdot \text{district}_{\text{Hà Đông}} + \dots
$$
- Với một căn hộ cụ thể, chỉ có tối đa 1 biến $\text{district}_k$ bằng 1 và tất cả các biến còn lại bằng 0: nếu căn hộ ở Hoàn Kiếm thì tổng thu gọn thành $+ c_{\text{Hoàn Kiếm}}$; nếu căn hộ ở quận tham chiếu Nam Từ Liêm thì mọi $\text{district}_k = 0$ nên tổng bằng 0 (mức giá nền của Nam Từ Liêm đã nằm trong $b_0$).
- Về mặt diễn giải: ở M1 (thang gốc), $c_k$ là mức chênh lệch tỷ đồng của quận $k$ so với Nam Từ Liêm; ở M2–M5 (thang log), giá ở quận $k$ gấp $e^{c_k}$ lần so với Nam Từ Liêm (khi giữ nguyên các yếu tố khác).

## 2. Chi tiết 5 mô hình và lý do lựa chọn biến đổi

### M1 - Baseline OLS (Thang gốc, cộng tính)

Công thức:
$$
\text{price\_billion} = b_0 + b_1 \cdot \text{area} + b_2 \cdot \text{bedroom\_count} + b_3 \cdot \text{bathroom\_count} + \sum_{k} c_k \cdot \text{district}_k
$$
(Trong đó $\text{district}_k$ là các biến giả One-Hot của `district_name` với quận tham chiếu Nam Từ Liêm; hàm mục tiêu tối thiểu hóa tổng bình phương sai số $\sum_{i} (y_i - \hat{y}_i)^2$.)

Lý do sử dụng và giải thích:
- Đóng vai trò là mốc chuẩn (baseline) đơn giản nhất, không áp dụng bất kỳ phép biến đổi phi tuyến nào.
- Hệ số hồi quy có thể diễn giải trực tiếp bằng đơn vị tiền (ví dụ: tăng thêm 1 $\text{m}^2$ diện tích thì giá tăng thêm bao nhiêu tỷ đồng).
- Giúp kiểm chứng và phơi bày trực tiếp hạn chế của mô hình tuyến tính thô trên dữ liệu bất động sản: biến mục tiêu bị lệch phải rất mạnh ($\text{skewness} = 7.60$) và phương sai phần dư phình to theo diện tích (hiện tượng hình phễu), khiến các căn siêu sang ở đuôi phải kéo lệch đường hồi quy.

### M2 - Log-Log (Biến đổi Log cho biến mục tiêu và biến số)

Xem ở [M2 log_log](M2_log_log.md)

### M3 - Log-Log + tương tác diện tích × quận

Xem ở [M3 interaction](M3_interaction.md)

Công thức:
$$
\log(\text{price\_billion}) = b_0 + b_1 \log(\text{area}) + b_2 \operatorname{log1p}(\text{bedroom\_count}) + b_3 \operatorname{log1p}(\text{bathroom\_count}) + \sum_{k} c_k \cdot \text{district}_k + \sum_{k} d_k \cdot \big(\log(\text{area}) \times \text{district}_k\big)
$$

Lý do sử dụng và giải thích:
- EDA cho thấy quan hệ diện tích - giá có độ dốc khác nhau giữa các quận: khi cùng tăng diện tích, mức tăng giá ở các quận trung tâm không giống các quận ven.
- M2 chỉ có một hệ số $b_1$ chung cho toàn Hà Nội, nên ép mọi quận có cùng độ co giãn theo diện tích. M3 thêm số hạng tương tác để mỗi quận $k$ có độ dốc riêng $b_1 + d_k$ trên thang log.
- Hệ số $d_k$ cho biết mức chênh lệch độ co giãn giá theo diện tích của quận $k$ so với quận tham chiếu Nam Từ Liêm, khi giữ cố định các yếu tố khác.
- Vẫn giữ log target và Duan's Smearing để dự đoán đúng đơn vị tỷ VND; chỉ thêm tương tác giữa $\log(\text{area})$ (đã chuẩn hóa) và các biến giả quận.

## 3. Tóm tắt mạch phát triển từ M1 đến M5

| Mô hình | Thay đổi chính so với mô hình trước | Vấn đề từ EDA được giải quyết |
| :--- | :--- | :--- |
| M1 Baseline | Không biến đổi | Tạo mốc so sánh ban đầu bằng đơn vị tiền trực tiếp |
| M2 Log-Log | Lấy $\log(\text{price\_billion})$, $\log(\text{area})$, $\operatorname{log1p}(\text{bedroom\_count})$, $\operatorname{log1p}(\text{bathroom\_count})$ | Giảm độ lệch price, thể hiện tuyến tính rõ hơn ở các input |
| M3 Interaction | Thêm tương tác $\log(\text{area}) \times \text{district}_k$ | Cho phép độ dốc diện tích - giá khác nhau theo quận |
