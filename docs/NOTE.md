# Trước khi có model

**Mục tiêu: xác định dữ liệu có đủ chất lượng và có những đặc điểm phù hợp để xây dựng mô hình linear không, quyết định cách tiền xử lý dữ liệu trước khi train.**

- Target: price
- Numeric: area, bedroom_count, bathroom_count
- Categorical: district_name, house_direction, balcony_direction, has_project
- Date: published_at

1. Kiểm tra trùng lặp data (Preprocess): 
    - dòng giống nhau y đúc -> xóa bớt (chỉ giữ 1 dòng)
    - kiểm tra trùng lặp dựa trên tổ hợp thuộc tính thực tế (district_name, area, bedroom_count, bathroom_count,...... price_billion): kiểu nếu những cái input giống mà giá khác thì sao ??????
        - Khác published_time: có thể median hoặc lấy cái mới hơn
    - Giá trị bất thường, thiếu dữ liệu và sai kiểu dữ liệu.
        - Thiếu price, loại bỏ dòng đó
        - Trong dataset, nếu thiếu Area ít dòng thì gặp cái nào ko có area xóa luôn dòng đó.
        - Trên 1 dòng, thiếu dữ liệu nhiều ô thì bỏ luôn dòng đó
        - Kiểm tra Giá trị âm (kiểu area âm thì data không hợp lí)

    - *Thiếu dữ liệu nhiều dòng hay ít dòng (ít thì bỏ luôn dòng đó hay giữ) ???*

2. Kiểm tra tính tuyến tính giữa các biến + phát hiện Outlier:
    - Vẽ (plot) Scatter, pearson, spearman với biến numeric
    - Ko vẽ scatter với biến categorical như hướng nhà, mà vẽ Boxplot (ko xét tuyến tính, chỉ xem sự khác biệt giữ từng phân loại). Có thể cân nhắc one-hot encoding (cho mấy cái categorical)

    Phương pháp | Kiểm tra | Ý nghĩa
    ---|---|---
    Pearson | Quan hệ tuyến tính | Gần \(+1\): tương quan tuyến tính dương mạnh; gần \(-1\): âm mạnh
    Spearman|  Quan hệ đơn điệu (monotonic) | Một biến tăng thì biến kia có xu hướng tăng hoặc giảm, không nhất thiết theo đường thẳng

    Input | Cách kiểm tra với price_billion
    ---|---
    area | Scatter plot, Pearson, Spearman
    bedroom_count | Scatter plot hoặc boxplot theo số phòng, Pearson, Spearman
    bathroom_count | Scatter plot hoặc boxplot theo số phòng, Pearson, Spearman
    district_name | Boxplot giá theo từng quận
    house_direction | Boxplot giá theo từng hướng
    balcony_direction | Boxplot giá theo từng hướng
    has_project | Boxplot giá giữa nhóm có và không có dự án
    published_at | Kiểm tra xu hướng giá theo thời gian

    Lưu ý: Không nên tính Pearson hoặc Spearman trực tiếp trên district_name, house_direction, balcony_direction bằng cách mã hóa chúng thành các số tùy ý. (categorical thì không có ý nghĩa khi vẽ mấy plot này)

3. Vẽ histogram price: xem độ lệch, phát hiện outlier, quyết định có log(price) không. (Bản thân độ lệch không vi phạm giả định OLS (y không cần chuẩn), nhưng lệch mạnh thường đi kèm outlier + heteroscedasticity + quan hệ cong — những thứ này mới ảnh hưởng model.)
    - Xem giá nhà có bị lệch phải hoặc lệch trái không.
    - Phát hiện những căn nhà có giá bất thường.
    - Xem giá trị có tập trung ở một khoảng hẹp hay trải rộng.

    - *Thường thì giá nhà sẽ gần giống phân phối chuẩn (do giá trung bình nhiều hơn nhà giá cao và giá thấp)??? Nghĩ thế chứ không biết đúng hay sai???*

    - Nếu lệch phải mạnh, thì kiểm tra thêm:
        - Có outlier giá nhà ảnh hưởng mạnh đến mô hình không?
        - Residual có phương sai thay đổi theo giá dự đoán không?
        - Quan hệ giữa các features và target có dấu hiệu phi tuyến không?
        => Có thể cân nhắc log(price_billion) lúc này

4. Kiểm tra Multicollinearity (đa cộng tuyến)
    - Kiểm tra xem nhà diện tích lớn thường có nhiều phòng ngủ, nhiều phòng ngủ thường nhiều nhà tắm
    - vẽ correlation matrix
    - dùng VIF (Variance Inflation Factor) để kiểm tra đa cộng tuyến trong ma trận input đã mã hóa.
    Lưu ý: Tương quan cao giữa các input không tự động có nghĩa là phải loại bỏ một biến. Nó đặc biệt ảnh hưởng đến việc diễn giải hệ số; khả năng dự đoán cũng cần được kiểm tra thực nghiệm.


# Sau khi có model

Check lại Gauss-markov 2-5, residual diagnostics.

Linearity: Residual vs Fitted plot 
Homoscedasticity: Residual vs Fitted plot, Breusch-Pagan
Normality of residuals: Q-Q plot
Oulier, Influential observations: Leverage, Cook's Distance

Evaluation bằng MAE, RMSE, \(R^2\)... trên tập validation/test.