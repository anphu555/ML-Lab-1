# Tóm tắt quy trình và kết quả EDA

## 1. Quy trình và thứ tự thực hiện

EDA được thực hiện theo 2 vòng khép kín, mỗi vòng đi đúng 4 tầng cố định:

1. Schema: kích thước bảng, kiểu dữ liệu, tỷ lệ thiếu, trùng lặp.
2. Univariate: phân phối biến số (summary, histogram, boxplot, zoom) và tần suất biến phân loại.
3. Bivariate: tương quan Pearson/Spearman, scatter thang gốc vs log-log, quan hệ biến phân loại và thời gian với giá.
4. Business Lens: phân khúc quy mô tin đăng, đơn giá triệu/m2 và độ dốc diện tích - giá theo từng quận.

Trình tự 2 vòng:
- Vòng 1 (eda/eda_raw.ipynb): khám phá tập raw (303,589 dòng x 19 cột) để lập bộ quy tắc tiền xử lý.
- Tiền xử lý lần 1 (data/preprocess.py): lọc cột rỗng/hằng số/text quảng cáo, lọc outlier theo ngưỡng nghiệp vụ, chuẩn hóa hướng nhà, khử trùng lặp 8 thuộc tính (giữ tin mới nhất), tạo price_billion.
- Vòng 2 (eda/eda_preprocessed.ipynb): kiểm chứng tập sạch (111,402 dòng x 11 cột), tinh chỉnh bước preprocess cuối và chốt biến cho 5 mô hình Linear Regression (M1-M5).

## 2. Insight rút ra từ EDA tập raw (303,589 dòng x 19 cột)

- Schema:
  - 2 cột hằng số (property_type_name, province_name) và 4 cột rỗng trên 99.8% (floor_count, frontage_width, house_depth, road_width) cần loại bỏ.
  - name, description là văn bản quảng cáo tự do; bedroom_count và bathroom_count mang kiểu float64 do còn NaN.
  - price thiếu 11.4% (34,488 dòng); house_direction và balcony_direction thiếu khoảng 49%.
  - Chỉ có 3 dòng trùng tuyệt đối, nhưng cần lọc trùng theo tổ hợp thuộc tính căn hộ vì môi giới đăng lặp cùng một căn ở nhiều thời điểm.
- Univariate:
  - Outlier cực đoan phá vỡ phân phối: price từ 0 đến 16,800 tỷ; area từ 3 m2 đến 82,000,000 m2; bedroom_count tối đa 42; bathroom_count tối đa 30.
  - house_direction và balcony_direction có 15 biến thể không đồng nhất (ví dụ Tây Nam và Tây - Nam).
  - ward_name (212), street_name (695), project_name (984) có số nhãn quá lớn để One-Hot trực tiếp.
- Bivariate và Business Lens:
  - Outlier trên tập raw làm hỏng Pearson; ngược lại Spearman và scatter thang log cho thấy quan hệ dương chặt giữa giá với area, bedroom_count, bathroom_count, đồng thời cảnh báo đa cộng tuyến giữa 3 biến này.
  - Phân bố tin theo quận rất lệch; nhiều huyện ngoại thành dưới 50 tin.
  - Độ dốc area -> price khác nhau rõ giữa các quận, ủng hộ mô hình nhân (log-target) hoặc tương tác area x district_name.
  - published_at cho thấy xu hướng tăng giá theo tháng (time drift).

## 3. Insight rút ra từ EDA tập preprocessed (111,402 dòng x 11 cột)

- Xác nhận sau làm sạch lần 1:
  - 0 dòng trùng lặp; district_name, area, price, price_billion, house_direction, published_at đủ 100%.
  - bedroom_count (thiếu 9.88%) và bathroom_count (thiếu 15.47%) cố tình giữ NaN để impute trên tập Train, tránh Data Leakage.
  - Miền giá trị hợp lý: area 15-500 m2 (median 80.8 m2), số phòng 1-10 (median 2), price_billion 0.40-266 tỷ (median 6.51 tỷ; 98.61% nằm trong 0-30 tỷ).
- Phân phối mục tiêu và outlier đuôi phải:
  - price_billion vẫn lệch phải mạnh (skew 7.60) và phình phương sai theo area (hình phễu).
  - Đuôi phải chủ yếu là penthouse/căn hộ siêu sang có thật (91.6% tin trên 350 m2 thuộc dự án lớn), nên không cắt thêm bằng IQR hay p99 để tránh làm lệch thị trường.
  - Lấy log(price_billion) giảm skew từ 7.60 xuống 0.66; scatter thang log-log thẳng hơn và ổn định phương sai hơn.
- Đánh giá biến phân loại:
  - district_name (26 quận/huyện) phân tách đơn giá/m2 và độ dốc area -> price rất mạnh; 5 huyện dưới 50 tin (Quốc Oai 34, Thường Tín 8, Sóc Sơn 5, Sơn Tây 2, Ba Vì 1) chỉ chiếm 50 dòng (0.045%).
  - ward_name (209), street_name (674), project_name (966) quá nhiều nhãn hiếm cho 5 model cơ bản; riêng project_name tách giá rõ giữa nhóm có tên dự án và nhóm thiếu (median 6.84 vs 5.50 tỷ).
  - house_direction đã chuẩn hóa còn 9 nhãn nhưng 44.15% là Không rõ và chênh lệch giá giữa các hướng gần như bằng 0.

## 4. Quy luật tiền xử lý tổng hợp sau 2 lần EDA (theo đúng thứ tự thực hiện)

1. [EDA 1] Chọn 10 cột nguồn khi đọc raw CSV: bỏ 4 cột rỗng trên 99.8% (floor_count, frontage_width, house_depth, road_width), 2 cột hằng số (property_type_name, province_name), 2 cột văn bản quảng cáo (name, description) và balcony_direction.
2. [EDA 1] Chuẩn hóa text trên district_name, ward_name, street_name, project_name: Unicode NFC, bỏ ký tự ẩn zero-width/BOM, gộp khoảng trắng thừa, chuỗi rỗng đổi về NULL.
3. [EDA 1] Làm sạch biến mục tiêu price: ép kiểu số, loại toàn bộ dòng NULL, lỗi định dạng hoặc price <= 0.
4. [EDA 1] Lọc outlier theo ngưỡng vật lý: giữ area trong [15, 500] m2, bedroom_count và bathroom_count trong [1, 10]; giữ nguyên NULL ở số phòng để impute trên Train.
5. [EDA 1] Lọc đơn giá hợp lý: giữ price / area / 1e6 trong [5, 1000] triệu/m2 (chạy trước dedup để loại tin mới nhập sai giá và bảo toàn tin cũ đúng giá).
6. [EDA 1] Chuẩn hóa house_direction về 10 nhãn chuẩn (8 hướng chính, Không rõ, Khác; thiếu hoặc mâu thuẫn gán Không rõ), chạy trước dedup để gom các biến thể cùng hướng về chung một khóa.
7. [EDA 1] Khử trùng lặp theo 8 thuộc tính (district_name, ward_name, street_name, project_name, area, bedroom_count, bathroom_count, house_direction; không phân biệt hoa/thường trên text), giữ tin mới nhất theo published_at (hòa thì lấy giá cao hơn).
8. [EDA 1] Kiểm tra tính nguyên, ép kiểu nullable Int64 cho bedroom_count và bathroom_count; tạo biến mục tiêu price_billion = price / 1e9.
9. [EDA 2] Tạo biến nhị phân has_project (1 nếu project_name không rỗng, 0 nếu thiếu) sau bước khử trùng lặp.
10. [EDA 2] Loại bỏ cột không dùng khỏi CSV đầu ra: bỏ ward_name, street_name, project_name, house_direction, published_at và cột trùng price; giữ đúng 6 cột cuối cùng: district_name, has_project, area, bedroom_count, bathroom_count, price_billion.
11. [EDA 2] Quy tắc không làm ở CSV (chuyển vào pipeline fit trên Train để tránh Data Leakage): không cắt thêm đuôi phải thật của area và price_billion bằng IQR/p99, không impute số phòng và không gộp cứng 5 huyện dưới 50 tin trong CSV.

## 5. Kết luận chốt cho Linear Regression (M1-M5)

- Target: price_billion (M1 dùng thang gốc làm baseline; M2 trở đi dùng log(price_billion) kèm Duan's Smearing).
- Input (5 biến): area (log(area) ở M2; đa thức/tương tác area x district_name ở M3), bedroom_count và bathroom_count (impute median trên Train, log1p ở M2, kiểm soát đa cộng tuyến qua Ridge M4 và Lasso M5), district_name (One-Hot trên Train với min_frequency=50, mốc tham chiếu Nam Từ Liêm), has_project.
- published_at không đưa vào bộ feature tĩnh, ghi nhận là giới hạn time drift và hướng mở rộng sau.
