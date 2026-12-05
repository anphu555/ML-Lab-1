# Đề xuất 5 mô hình Linear Regression (M1 - M5)

Tài liệu này trình bày chuỗi 5 mô hình Linear Regression được xây dựng tăng dần từ kết quả EDA. Mỗi mô hình chỉ bổ sung một thay đổi chính so với mô hình trước đó để dễ so sánh hiệu quả và dễ giải thích lý do lựa chọn từng phép biến đổi.

## 1. Quy ước tiền xử lý chung (fit trên tập Train)

Để so sánh công bằng và tránh Data Leakage, cả 5 mô hình dùng chung các bước tiền xử lý sau trên tập Train:

- Impute giá trị thiếu bằng median cho `bedroom_count` (thiếu 9.88%) và `bathroom_count` (thiếu 15.47%).
- Mã hóa One-Hot cho `district_name` với ngưỡng `min_frequency = 50` để tự động gom 5 huyện dưới 50 tin (Quốc Oai, Thường Tín, Sóc Sơn, Sơn Tây, Ba Vì) vào nhóm Other; chọn Nam Từ Liêm làm quận tham chiếu.
- Giữ biến nhị phân `has_project` (1 nếu có tên dự án, 0 nếu thiếu) vì EDA cho thấy nhóm có tên dự án có giá trung vị cao hơn rõ rệt (6.84 tỷ so với 5.50 tỷ).
- Không cắt thêm đuôi phải của `area` và `price_billion` bằng IQR hay p99 vì 91.6% tin trên 350 $\text{m}^2$ là penthouse/căn hộ siêu sang có thật thuộc các dự án lớn.

## 2. Chi tiết 5 mô hình và lý do lựa chọn biến đổi

### M1 - Baseline OLS (Thang gốc, cộng tính)

Công thức:
$$
\text{price\_billion} = b_0 + b_1 \cdot \text{area} + b_2 \cdot \text{bedroom\_count} + b_3 \cdot \text{bathroom\_count} + b_4 \cdot \text{has\_project} + \sum_{k} c_k \cdot \text{district}_k
$$
(Trong đó $\text{district}_k$ là các biến giả One-Hot của `district_name` với quận tham chiếu Nam Từ Liêm; hàm mục tiêu tối thiểu hóa tổng bình phương sai số $\sum_{i} (y_i - \hat{y}_i)^2$.)

Lý do sử dụng và giải thích:
- Đóng vai trò là mốc chuẩn (baseline) đơn giản nhất, không áp dụng bất kỳ phép biến đổi phi tuyến nào.
- Hệ số hồi quy có thể diễn giải trực tiếp bằng đơn vị tiền (ví dụ: tăng thêm 1 $\text{m}^2$ diện tích thì giá tăng thêm bao nhiêu tỷ đồng).
- Giúp kiểm chứng và phơi bày trực tiếp hạn chế của mô hình tuyến tính thô trên dữ liệu bất động sản: biến mục tiêu bị lệch phải rất mạnh ($\text{skewness} = 7.60$) và phương sai phần dư phình to theo diện tích (hiện tượng hình phễu), khiến các căn siêu sang ở đuôi phải kéo lệch đường hồi quy.

### M2 - Log-Log OLS (Biến đổi Log cho biến mục tiêu và biến số)

Công thức:
$$
\log(\text{price\_billion}) = b_0 + b_1 \cdot \log(\text{area}) + b_2 \cdot \operatorname{log1p}(\text{bedroom\_count}) + b_3 \cdot \operatorname{log1p}(\text{bathroom\_count}) + b_4 \cdot \text{has\_project} + \sum_{k} c_k \cdot \text{district}_k
$$
Quy đổi ngược khi dự báo về tỷ đồng bằng Duan's Smearing:
$$
\widehat{\text{price\_billion}} = \exp(\widehat{\log\_\text{price}}) \cdot \text{mean}\left(\exp(\text{residual}_{\text{train}})\right)
$$
(Hàm mục tiêu tối thiểu hóa tổng bình phương sai số trên thang log: $\sum_{i} \left(\log(y_i) - \widehat{\log\_\text{price}}_i\right)^2$.)

Lý do sử dụng và giải thích:
- Xử lý lệch phân phối và phương sai không đồng nhất: kết quả EDA cho thấy lấy $\log(\text{price\_billion})$ làm giảm độ lệch skewness từ $7.60$ xuống còn $0.66$, đồng thời thu hẹp hiện tượng hình phễu, giúp phần dư tiến gần hơn tới giả định của hồi quy tuyến tính.
- Phù hợp với bản chất kinh tế của bất động sản: khi lấy log biến mục tiêu, mô hình chuyển từ quan hệ cộng tính sang quan hệ nhân tính. Điều này hợp lý hơn thực tế vì yếu tố vị trí (quận) hay việc thuộc dự án thường nhân một tỷ lệ phần trăm lên giá trị căn hộ, chứ không chỉ cộng một khoản tiền cố định như nhau cho cả căn nhỏ lẫn căn lớn.
- Dễ diễn giải theo độ co giãn: biểu đồ scatter ở thang log-log thẳng hơn rõ rệt so với thang gốc. Hệ số của $\log(\text{area})$ mang ý nghĩa kinh tế trực quan là độ co giãn của giá theo diện tích (khi diện tích tăng 1% thì giá căn hộ tăng trung bình bao nhiêu phần trăm). Với số phòng ngủ và phòng tắm, dùng $\operatorname{log1p}$ để giữ cùng thang tỷ lệ và giảm tác động của các căn có rất nhiều phòng.

### M3 - Log-Log OLS kết hợp biến tương tác ($\log(\text{area}) \times \text{district\_name}$)

Công thức:
$$
\log(\text{price\_billion}) = b_0 + b_1 \cdot \log(\text{area}) + b_2 \cdot \operatorname{log1p}(\text{bedroom\_count}) + b_3 \cdot \operatorname{log1p}(\text{bathroom\_count}) + b_4 \cdot \text{has\_project} + \sum_{k} c_k \cdot \text{district}_k + \sum_{k} d_k \cdot \log(\text{area}) \cdot \text{district}_k
$$
Quy đổi ngược khi dự báo về tỷ đồng bằng Duan's Smearing:
$$
\widehat{\text{price\_billion}} = \exp(\widehat{\log\_\text{price}}) \cdot \text{mean}\left(\exp(\text{residual}_{\text{train}})\right)
$$
(Trong đó $\sum_{k} d_k \cdot \log(\text{area}) \cdot \text{district}_k$ là các biến tương tác cho phép độ dốc của $\log(\text{area})$ thay đổi theo từng quận; hàm mục tiêu vẫn tối thiểu hóa tổng bình phương sai số trên thang log.)

Lý do sử dụng và giải thích:
- Giải quyết sự khác biệt về độ dốc diện tích giữa các khu vực: EDA ở tầng Business Lens chỉ ra độ dốc quan hệ `area` $\rightarrow$ `price` khác nhau rất rõ giữa các quận (tăng thêm diện tích ở quận trung tâm làm tăng giá khác hẳn so với khu vực ngoại thành).
- Ở mô hình M2, mọi quận đều bị ép dùng chung một hệ số độ dốc của $\log(\text{area})$, chỉ khác nhau ở hệ số chặn (mức giá nền). Việc thêm biến tương tác cho phép mỗi quận có một độ dốc diện tích (độ co giãn) riêng, bám sát thực tế thị trường hơn mà vẫn giữ cấu trúc tuyến tính dễ đọc.

### M4 - Ridge Regression (Phạt $L_2$ trên bộ đặc trưng của M3)

Công thức:
Chuẩn hóa toàn bộ đặc trưng đầu vào bằng `StandardScaler` trên tập Train (ký hiệu $z(\cdot)$):
$$
\log(\text{price\_billion}) = b_0 + b_1 \cdot z(\log(\text{area})) + b_2 \cdot z(\operatorname{log1p}(\text{bedroom\_count})) + b_3 \cdot z(\operatorname{log1p}(\text{bathroom\_count})) + b_4 \cdot z(\text{has\_project}) + \sum_{k} c_k \cdot z(\text{district}_k) + \sum_{k} d_k \cdot z(\log(\text{area}) \cdot \text{district}_k)
$$
Hàm mục tiêu tối ưu (phạt $L_2$):
$$
\min \sum_{i} \left(\log(y_i) - \widehat{\log\_\text{price}}_i\right)^2 + \alpha \sum_{j} w_j^2
$$
Quy đổi ngược khi dự báo về tỷ đồng bằng Duan's Smearing:
$$
\widehat{\text{price\_billion}} = \exp(\widehat{\log\_\text{price}}) \cdot \text{mean}\left(\exp(\text{residual}_{\text{train}})\right)
$$

Lý do sử dụng và giải thích:
- Kiểm soát đa cộng tuyến: EDA đã cảnh báo mối tương quan chặt giữa `area`, `bedroom_count` và `bathroom_count` (nhà càng rộng thì số phòng ngủ và phòng tắm càng nhiều). Khi các biến đầu vào tương quan mạnh với nhau, ước lượng OLS thường bị phương sai lớn và hệ số dễ dao động bất thường.
- Ổn định mô hình khi số chiều tăng: sau khi thêm nhóm biến tương tác $\log(\text{area}) \times \text{district\_name}$ ở M3, số lượng đặc trưng tăng lên đáng kể, làm tăng nguy cơ overfitting (đặc biệt ở các quận có số lượng tin vừa phải). Ridge co đều các hệ số tương quan cao lại gần nhau hơn, giúp mô hình ổn định và tổng quát tốt hơn trên tập kiểm tra mà không loại bỏ hoàn toàn biến nào.

### M5 - Lasso Regression (Phạt $L_1$ trên bộ đặc trưng của M3)

Công thức:
Chuẩn hóa toàn bộ đặc trưng đầu vào bằng `StandardScaler` trên tập Train (ký hiệu $z(\cdot)$):
$$
\log(\text{price\_billion}) = b_0 + b_1 \cdot z(\log(\text{area})) + b_2 \cdot z(\operatorname{log1p}(\text{bedroom\_count})) + b_3 \cdot z(\operatorname{log1p}(\text{bathroom\_count})) + b_4 \cdot z(\text{has\_project}) + \sum_{k} c_k \cdot z(\text{district}_k) + \sum_{k} d_k \cdot z(\log(\text{area}) \cdot \text{district}_k)
$$
Hàm mục tiêu tối ưu (phạt $L_1$):
$$
\min \frac{1}{2n} \sum_{i} \left(\log(y_i) - \widehat{\log\_\text{price}}_i\right)^2 + \alpha \sum_{j} |w_j|
$$
Quy đổi ngược khi dự báo về tỷ đồng bằng Duan's Smearing:
$$
\widehat{\text{price\_billion}} = \exp(\widehat{\log\_\text{price}}) \cdot \text{mean}\left(\exp(\text{residual}_{\text{train}})\right)
$$

Lý do sử dụng và giải thích:
- Tự động chọn đặc trưng (feature selection): tương tự Ridge, Lasso giúp kiểm soát đa cộng tuyến và overfitting trên bộ biến mở rộng của M3. Tuy nhiên, đặc tính của phạt $L_1$ là có thể đưa hệ số của các biến ít quan trọng về đúng $0$.
- Tăng tính gọn nhẹ và khả năng diễn giải: giúp nhận diện trực tiếp quận nào thực sự cần độ dốc diện tích riêng (hệ số tương tác khác $0$) và quận nào chỉ cần dùng chung độ dốc nền, cũng như kiểm tra xem biến số phòng ngủ hoặc phòng tắm nào trở nên dư thừa khi mô hình đã biết diện tích.

## 3. Tóm tắt mạch phát triển từ M1 đến M5

| Mô hình | Thay đổi chính so với mô hình trước | Vấn đề từ EDA được giải quyết |
| :--- | :--- | :--- |
| M1 (Baseline OLS) | Không biến đổi | Tạo mốc so sánh ban đầu bằng đơn vị tiền trực tiếp |
| M2 (Log-Log OLS) | Lấy $\log(\text{price\_billion})$, $\log(\text{area})$, $\operatorname{log1p}(\text{số phòng})$ | Giảm skew từ $7.60$ xuống $0.66$, giảm hình phễu, chuyển sang mô hình nhân tính |
| M3 (Interaction OLS) | Thêm tương tác $\log(\text{area}) \times \text{district\_name}$ | Phản ánh đúng việc độ dốc diện tích - giá khác nhau giữa các quận |
| M4 (Ridge - $L_2$) | Thêm phạt $L_2$ trên tập đặc trưng của M3 | Xử lý đa cộng tuyến (`area`, phòng ngủ, phòng tắm) và ổn định hệ số tương tác |
| M5 (Lasso - $L_1$) | Thay phạt $L_2$ bằng phạt $L_1$ | Tự động đưa các biến và tương tác dư thừa về $0$, giúp mô hình gọn và dễ giải thích hơn |