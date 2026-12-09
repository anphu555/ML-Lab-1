# Báo cáo EDA — Giá chào bán căn hộ tại Hà Nội

## 1. Câu hỏi và phạm vi phân tích

Phân tích khám phá dữ liệu (EDA) trả lời ba câu hỏi: **Các quy tắc làm sạch đã xử lý vấn đề gì? Diện tích, số phòng và quận/huyện liên hệ với giá như thế nào? Phép chia hiện tại cho phép đánh giá mô hình đến đâu?** Đơn vị phân tích là tin đăng; giá chào bán là biến liên tục, tính bằng tỷ đồng.

Hai vòng EDA đi từ kiểm tra cấu trúc, phân tích từng biến, phân tích quan hệ giữa các biến đến so sánh phân khúc theo địa bàn. [Bản tóm tắt EDA](eda_summary.md) ghi lại các quyết định ban đầu. Báo cáo này đối chiếu chúng với ba mốc dữ liệu sau:

| Mốc | Bằng chứng | Mục đích |
| --- | --- | --- |
| Thô: 303.589 × 19 | [Notebook dữ liệu thô](../../eda/eda_raw.ipynb) | Tìm giá và diện tích bất thường, cột thiếu nhiều, biến thể cách ghi và dấu hiệu đăng lặp. |
| Trung gian: 111.402 × 11 | [Notebook sau làm sạch](../../eda/eda_preprocessed.ipynb), theo kết quả đã lưu | Khảo sát hướng nhà, thông tin dự án và ngày đăng trước khi bỏ các cột này. Ô đọc hiện trỏ đến CSV cuối; muốn chạy lại đúng phân tích lịch sử phải cung cấp bản 11 cột. |
| Bảng mô hình: 111.402 × 5 | [Notebook EDA cuối](../../eda/eda_preprocessed_2.ipynb) và [metadata của CSV benchmark](tables/snapshot.csv) | Mô tả giá và bốn đầu vào được giữ lại, kiểm tra độ phủ theo quận và mức trùng sau khi rút cột. |

Hình 1–4 và các bảng mô tả dùng toàn bộ CSV chuẩn. Hình 5, bảng độ dốc theo quận và VIF chỉ dùng **89.121 dòng huấn luyện** từ `load_split()` (`seed=42`); điểm kiểm tra không được dùng để soạn các chẩn đoán này. [Báo cáo dữ liệu](../1.%20data_preparation/bao_cao_du_lieu.md) ghi nguồn, số dòng bị loại và SHA-256 của tệp.

## 2. Dữ liệu thay đổi ra sao qua hai vòng EDA?

**Vòng 1 — tìm lỗi trước khi đọc quan hệ thống kê.** Khoảng 11,4% tin thô thiếu giá. Notebook ghi nhận diện tích tối đa 82 triệu m², số phòng ngủ tối đa 42 và cách ghi hướng không thống nhất, chẳng hạn `Tây Nam` và `Tây - Nam`. Các giá trị cực đoan có thể chi phối Pearson, còn ba dòng lặp chính xác trên 19 cột không phản ánh hết trường hợp đăng lại với giá hoặc ngày khác. Những quan sát này dẫn đến các bộ lọc diện tích, số phòng và đơn giá, cùng quy tắc chuẩn hóa hướng trước khi so trùng.

**Vòng 2 — chọn biến sau khi làm sạch.** Bảng trung gian có 209 tên phường, 674 tên đường và 966 tên dự án; các trường này có nhiều nhãn hiếm và lần lượt thiếu 20,14%, 42,65% và 18,42%. Hướng nhà có 44,15% giá trị `Không rõ`; các biểu đồ theo hướng không cho thấy chênh lệch trung vị rõ. Với bộ biến gọn của Lab, chỉ giữ quận/huyện trong nhóm dữ liệu vị trí. Ngày đăng có tác dụng để kiểm tra biến động theo thời gian và không được giữ trong bảng mô hình hiện tại.

## 3. Giá, diện tích và số phòng trong bảng cuối

*Bảng 1. Thống kê trên các giá trị quan sát; ĐLC là độ lệch chuẩn mẫu. Nguồn: [bảng mô tả](tables/descriptive.csv).*

| Biến | Số quan sát | Thiếu | Trung bình | ĐLC | Min | Q1 | Trung vị | Q3 | Max | IQR | Độ lệch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Diện tích (m²) | 111.402 | 0% | 90,82 | 45,76 | 15 | 65 | 80,80 | 105 | 500 | 40 | 3,05 |
| Phòng ngủ | 100.393 | 9,88% | 2,49 | 0,77 | 1 | 2 | 2 | 3 | 10 | 1 | 0,41 |
| Phòng tắm | 94.172 | 15,47% | 1,94 | 0,59 | 1 | 2 | 2 | 2 | 10 | 0 | 1,07 |
| Giá (tỷ đồng) | 111.402 | 0% | 8,19 | 7,25 | 0,40 | 4,70 | 6,51 | 9,20 | 266 | 4,50 | 7,60 |

**Giá tập trung ở vùng thấp nhưng có đuôi phải dài.** Một nửa số tin nằm trong khoảng **4,70–9,20 tỷ đồng**. Có **1.550 tin trên 30 tỷ** (1,39%); phân vị 99 là 36 tỷ và giá cao nhất là 266 tỷ. Log tự nhiên giảm độ lệch từ **7,60 xuống 0,66**, tạo cơ sở thử mô hình log giá. 

![Hình 1: Histogram giá và log giá](figures/01_price_distribution.png)

*Hình 1. Cả hai histogram dùng toàn bộ mẫu.*

**Số phòng ngủ và phòng tắm tập trung quanh 2 và thường thiếu cùng nhau.** Có **10.593 tin** thiếu cả hai trường. Để giữ lại các tin này, số phòng được điền bằng Median ở mỗi cột trong train.

![Hình 2: Phân bố diện tích và số phòng](figures/02_feature_distributions.png)

*Hình 2. Biểu đồ số phòng đếm các giá trị có quan sát; tỷ lệ thiếu được ghi riêng.*

## 4. Khác biệt giữa quận/huyện

Sáu địa bàn có nhiều tin nhất chiếm **66,30%** số dòng. Đơn giá được tính cho từng tin bằng `1.000 × price_billion / area`, sau đó lấy trung vị theo địa bàn. Ví dụ, Tây Hồ đạt **114,94 triệu đồng/m²**, so với **84,00** ở Nam Từ Liêm và **67,66** ở Hà Đông. Xem [bảng theo đủ 26 quận/huyện](tables/districts.csv) để đối chiếu số tin cùng hai loại trung vị.

![Hình 3: Số tin và đơn giá trung vị theo quận](figures/03_district_summary.png)

*Hình 3. Số tin dùng trục log để nhìn được cả các địa bàn có rất ít quan sát.*

Trên toàn bộ CSV, Quốc Oai, Thường Tín, Sóc Sơn, Sơn Tây và Ba Vì có tổng cộng 50 tin, mỗi địa bàn dưới 50 tin. Khi áp dụng `min_frequency=50` **trên train**, Mê Linh cũng vào nhóm hiếm vì chỉ có 40 trong tổng số 52 tin của địa bàn này ở train. [Bảng độ dốc](tables/district_slopes_train.csv) ghi nhóm hiếm có **78 dòng train**. Gộp như vậy tránh ước lượng riêng cho từng địa bàn có ít mẫu, nhưng không cho phép diễn giải riêng từng địa bàn trong nhóm.

## 5. Các biến liên hệ với giá như thế nào?

### 5.1. Tương quan và đa cộng tuyến

Pearson đo liên hệ tuyến tính; Spearman đo liên hệ đơn điệu theo thứ hạng. Hai chỉ số được tính trên thang gốc và chỉ dùng các dòng có đủ dữ liệu cho từng cặp.

| Cặp biến | Số dòng | Pearson | Spearman |
| --- | ---: | ---: | ---: |
| Diện tích – giá | 111.402 | 0,724 | 0,804 |
| Phòng ngủ – giá | 100.393 | 0,483 | 0,611 |
| Phòng tắm – giá | 94.172 | 0,528 | 0,574 |
| Diện tích – phòng ngủ | 100.393 | 0,729 | 0,798 |
| Diện tích – phòng tắm | 94.172 | 0,701 | 0,663 |
| Phòng ngủ – phòng tắm | 93.756 | 0,672 | 0,614 |

![Hình 4: Ma trận tương quan Pearson và Spearman](figures/04_correlations.png)

*Hình 4. Nguồn: [Pearson](tables/pearson.csv), [Spearman](tables/spearman.csv) và [số quan sát theo cặp](tables/correlation_n.csv).*

Diện tích có liên hệ đơn biến với giá mạnh nhất trong ba đầu vào số, nhưng căn lớn cũng thường có nhiều phòng hơn. Vì vậy không thể đọc tương quan của số phòng với giá như tác động riêng của việc thêm phòng. Sau khi điền median trên train và biến đổi `log(area)` cùng `log1p` cho hai biến số phòng, [VIF](tables/vif_train.csv) lần lượt là **2,37; 2,27; 1,80**. Kết quả cho thấy có thông tin chồng lấp nhưng chưa cho thấy đa cộng tuyến nghiêm trọng trong ba biến số này.

### 5.2. Độ dốc diện tích – giá trên tập huấn luyện

![Hình 5: Diện tích và giá theo quận trên train](figures/05_area_price_by_district_train.png)

*Hình 5. Sáu quận có nhiều tin nhất trên train; tối đa 350 điểm được lấy mẫu cố định mỗi quận. Đường log–log được fit trên toàn bộ tin train của từng quận trong hình.*

Trên thang gốc, giá trải rộng hơn ở diện tích lớn. Trên thang log–log, đuôi được nén và xu hướng thẳng hơn, nhưng các đường theo quận không song song hoàn toàn. Độ dốc hai biến trong train là **0,900** ở Hà Đông (9.179 tin), **0,933** ở Nam Từ Liêm (14.545 tin) và **1,030** ở Hoàng Mai (10.137 tin).

## 6. Hàm ý mô hình và giới hạn đánh giá

| Mô hình | Giả thuyết cần kiểm tra |
| --- | --- |
| [M1](../../src/models/m1_baseline.py) | Làm mốc OLS trên thang tỷ đồng với quan hệ cộng tính. |
| [M2](../../src/models/m2_log_log.py) | Biến đổi log cho giá và diện tích, `log1p` cho số phòng, rồi đánh giá lại sai số trên thang tỷ đồng. |
| [M3](../../src/models/m3_interaction.py) | Giữ cấu trúc M2 và thêm tương tác giữa `log(area)` đã chuẩn hóa và biến giả quận; chưa thêm tương tác với số phòng. |
| [M4](../../src/models/m4_polynomial.py) | Thêm hạng bậc hai của log diện tích để kiểm tra độ cong; mã hiện tại vẫn là OLS. |
| M5 (đề xuất) | Nếu thử điều chuẩn, chọn thiết lập bằng validation hoặc kiểm định chéo trong tập huấn luyện. |

Các mô hình dùng cùng phép chia và [bảng benchmark](../../src/metrics.csv) báo cáo MAE, RMSE, R², MAPE trên thang giá gốc. M2–M4 dùng hiệu chỉnh Duan's smearing từ phần dư train để quy đổi dự đoán.

| Giới hạn | Bằng chứng và cách đọc kết quả |
| --- | --- |
| Trùng sau khi rút gọn cột | Bảng cuối có **40.064 dòng lặp dư** khi so cả năm cột. Trong phép chia hiện tại, **11.694/22.281 dòng test (52,48%)** có ít nhất một dòng khớp cả bốn đầu vào và giá trong train, với ô thiếu được coi là khớp ô thiếu. Điều này không xác nhận đó là cùng căn hộ, nhưng điểm test ngẫu nhiên chưa chứng minh khả năng dự đoán cho căn hộ hoặc dự án độc lập. Nếu có định danh đáng tin cậy, nên đánh giá thêm theo nhóm. |
| Đuôi giá và diện tích | Notebook 11 cột cho thấy một số tin diện tích lớn thuộc dự án cao cấp. Không thể xác minh từng tin từ bảng cuối; không nên loại chỉ vì vượt IQR hay p99. Nên báo cáo số mẫu và sai số riêng ở phân khúc giá hoặc diện tích lớn. |
| Biến động theo thời gian | Notebook thô và trung gian có đồ thị trung vị giá theo tháng đăng. Thay đổi trung vị có thể đến từ thay đổi cơ cấu tin, không nhất thiết là thay đổi giá của cùng loại căn hộ. Vì bảng cuối không còn ngày, benchmark chưa đo khả năng dự đoán cho giai đoạn mới. |

**Kết luận.** Bảng năm cột đủ để xây dựng benchmark hồi quy trong phạm vi Lab. Phân bố giá và khác biệt độ dốc giữa các quận cho cơ sở thử log và tương tác. Ưu tiên kiểm chứng tiếp khả năng tổng quát theo nhóm căn hộ/dự án hoặc theo thời gian, đồng thời đọc sai số riêng ở các phân khúc ít mẫu.

Để tái tạo bảng và hình từ CSV chuẩn, chạy `python -m scripts.generate_eda_report_assets` từ thư mục gốc. [Script](../../scripts/generate_eda_report_assets.py) kiểm tra SHA-256 trước khi xuất kết quả.
