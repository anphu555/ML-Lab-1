# Báo cáo phần Ứng dụng — Dự đoán giá chung cư Hà Nội

Tài liệu này mô tả thiết kế kiến trúc, cách tích hợp lớp trừu tượng `BaseLinearRegressionModel` cùng 5 bộ trọng số (`.joblib`), các chức năng giao diện và kết quả kiểm thử của ứng dụng dự đoán giá chung cư Hà Nội.

---

## 1. Mục tiêu và công nghệ sử dụng

Mục tiêu của ứng dụng là cung cấp một giao diện trực quan, dễ thao tác cho phép người dùng nhập thông tin căn hộ theo đúng 4 biến đầu vào đã dùng khi huấn luyện (`area`, `bedroom_count`, `bathroom_count`, `district_name`), chọn bất kỳ mô hình nào trong 5 mô hình Linear Regression (`M1` – `M5`) để dự đoán giá bán (`tỷ VND`) và so sánh hành vi giữa các mô hình.

Các thư viện và thành phần chính:

| Thành phần | Công nghệ / File | Vai trò |
| :--- | :--- | :--- |
| Giao diện web | `Streamlit` (`src/app.py`) | Xây dựng form nhập liệu, thanh chọn mô hình, KPI và bố cục tab trực quan |
| Biểu đồ tương tác | `Plotly` (`plotly.graph_objects`, `plotly.express`) | Vẽ biểu đồ so sánh 5 mô hình, đường cong độ nhạy diện tích, phân bố thị trường và hệ số hồi quy |
| Tầng dịch vụ & nạp weight | `src/predictor.py` + `joblib` | Nạp 5 file `.joblib` qua `BaseLinearRegressionModel.load()`, chuẩn hóa dữ liệu dự đoán và format tên đặc trưng |
| Lớp trừu tượng mô hình | `BaseLinearRegressionModel` (`src/models/abstract.py`) | Giao diện thống nhất (`predict_one`, `predict`, `get_coefficients`, `load`) cho cả 5 mô hình |
| Dữ liệu đánh giá | `src/metrics.csv`, `src/segment_residuals.csv` | Cung cấp chỉ số Train/Test (`MAE`, `RMSE`, `R²`, `MAPE%`) và thống kê phần dư thực nghiệm theo 5 phân khúc giá trên tập Test để tính dải bất định |
| Dữ liệu thị trường (tùy chọn) | `dataset/processed/vietnam_real_estates_clean.csv` | Vẽ thêm điểm tin rao thực tế và thống kê trung vị theo quận (ứng dụng vẫn chạy bình thường nếu chưa tải CSV) |

---

## 2. Kiến trúc hệ thống và tính đa hình với Abstract Class

Thay vì viết logic tiền xử lý hay công thức riêng cho từng mô hình trong giao diện, ứng dụng tách rõ 2 lớp:

- **Tầng giao diện (`src/app.py`)**: chỉ lo phần nhập liệu, hiển thị kết quả và biểu đồ, kèm cache tài nguyên bằng `@st.cache_resource` (cache 5 model đã nạp) và `@st.cache_data` (cache `metrics.csv` và dữ liệu thị trường).
- **Tầng dự đoán (`src/predictor.py`)**: toàn bộ tương tác với mô hình đều đi qua lớp trừu tượng `BaseLinearRegressionModel`.

### Luồng xử lý dự đoán

```mermaid
flowchart LR
    U["Người dùng nhập 4 biến\n(district, area, bedroom, bathroom)"] --> P["src/predictor.py"]
    W["5 file weight (.joblib)\ntrong src/weights/"] --> L["BaseLinearRegressionModel.load()"]
    L --> P
    P --> M["Pipeline nội bộ của từng model\n(Impute → Log/Poly/Interaction/One-Hot → OLS)"]
    M --> S{"use_log_target?"}
    S -- "Không (M1)" --> O["Giá dự đoán (tỷ VND)"]
    S -- "Có (M2–M5)" --> D["exp(ŷ_log) × smearing_factor_"] --> O
    O --> UI["Hiển thị KPI, so sánh 5 model\nvà biểu đồ tương tác (src/app.py)"]
```

Nhờ thiết kế kế thừa từ `BaseLinearRegressionModel`:
1. Khi nạp file `.joblib`, `load_model()` gọi trực tiếp `BaseLinearRegressionModel.load(weight_path)` và kiểm tra `isinstance(model, BaseLinearRegressionModel)`.
2. Mọi thao tác suy luận đều dùng chung `model.predict_one(...)` (dự đoán 1 căn hộ) và `model.predict(...)` (tạo đường cong độ nhạy theo diện tích). Phần quy đổi ngược từ thang log bằng hệ số Duan's Smearing đã được đóng gói sẵn bên trong lớp cha.
3. Biểu đồ giải thích mô hình gọi chung `model.get_coefficients()` mà không cần phân nhánh theo từng model.
4. Khi cần bổ sung mô hình mới (ví dụ M6 Ridge/Lasso), chỉ cần kế thừa `BaseLinearRegressionModel`, lưu file `.joblib` vào `src/weights/` và đăng ký thêm 1 mục trong `MODEL_SPECS`.

### Danh sách 5 mô hình và file weight được nạp

| Mô hình | File weight | Thang mục tiêu | Hệ số Duan's Smearing ($\hat{\phi}$) | Số hệ số | Test R² | Test RMSE (tỷ) | Test MAPE (%) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| M1 Baseline | `src/weights/m1_baseline.joblib` | Thang gốc (`tỷ VND`) | 1.0000 | 23 | 0.5596 | 5.0476 | 28.02% |
| M2 Log-Log | `src/weights/m2_log_log.joblib` | `log(price_billion)` | 1.0434 | 23 | 0.5636 | 5.0246 | 23.13% |
| M3 Interaction | `src/weights/m3_interaction.joblib` | `log(price_billion)` | 1.0419 | 43 | 0.6074 | 4.7657 | 22.76% |
| **M4 Log-Log Polynomial** | `src/weights/m4_polynomial.joblib` | `log(price_billion)` | 1.0410 | 44 | **0.6098** | **4.7508** | 22.67% |
| M5 Area-Room Interaction | `src/weights/m5_room_interaction.joblib` | `log(price_billion)` | 1.0406 | 49 | 0.5986 | 4.8185 | **22.61%** |

---

## 3. Thiết kế giao diện và các chức năng chính

Giao diện được bố trí theo cấu trúc 2 phần rõ ràng: **thanh bên (Sidebar)** để chọn mô hình và **vùng chính (Main)** để nhập thông tin căn hộ, xem kết quả tức thời và khai thác 3 tab phân tích.

### 3.1. Thanh bên — Chọn mô hình (M1 – M5)
- Cho phép chọn 1 trong 5 mô hình; mặc định chọn mô hình có `Test R²` cao nhất (`M4 Log-Log Polynomial`).
- Hiển thị tóm tắt công thức, mô tả mô hình, thang biến mục tiêu (kèm hệ số Duan's Smearing nếu có), số lượng hệ số hồi quy và bộ 4 chỉ số đánh giá trên tập Test (`Test R²`, `Test RMSE`, `Test MAE`, `Test MAPE`).
- Ghi chú rõ quận tham chiếu (`Nam Từ Liêm`) và 6 huyện dưới 50 tin trên tập Train được gộp vào nhóm `Other`.

### 3.2. Khu vực nhập liệu — 4 biến đầu vào
- **Quận / Huyện (`district_name`)**: hộp chọn đầy đủ **26 quận/huyện Hà Nội** lấy trực tiếp từ `OneHotEncoder.categories_` bên trong weight (có danh sách dự phòng `HANOI_DISTRICTS` trong mã nguồn). Khi người dùng chọn một trong 6 huyện ít dữ liệu (`Ba Vì`, `Mê Linh`, `Quốc Oai`, `Sóc Sơn`, `Sơn Tây`, `Thường Tín`), ứng dụng hiển thị ghi chú nhỏ giải thích việc gộp nhóm `Other`.
- **Diện tích (`area`)**: thanh trượt kết hợp ô nhập số trực tiếp đồng bộ 2 chiều (hỗ trợ cả dấu chấm `75.5` và dấu phẩy `75,5`) trong miền hợp lệ `15 – 500 m²` (khớp với ngưỡng tiền xử lý trong `data/preprocess.py`).
- **Số phòng ngủ (`bedroom_count`)** và **Số phòng tắm (`bathroom_count`)**: ô nhập số nguyên trong miền `1 – 10`, kèm tùy chọn **"Chưa rõ số phòng"** (truyền `None` để minh họa cơ chế `SimpleImputer(strategy="median")` đã fit trên tập Train).

### 3.3. Khu vực kết quả dự đoán, dải bất định và cảnh báo
- **Bộ chỉ số dự đoán và dải bất định theo phân khúc**: thay vì gắn nhãn `± Test MAE` toàn tập cho mọi căn hộ (gây sai lệch nghiêm trọng do hiện tượng phình phương sai — căn nhỏ < 3 tỷ bị dải âm, còn căn siêu sang > 20 tỷ bị đánh giá quá hẹp), ứng dụng tách rõ:
  - **Giá dự đoán (tỷ VND)** (kèm chênh lệch so với giá trung vị quận nếu có dữ liệu thị trường cục bộ) và **Đơn giá ước tính (triệu/m²)**.
  - **Dải tham khảo (±20%)** co giãn tỷ lệ theo giá dự đoán, đi kèm tỷ lệ thực tế các tin tập Test cùng phân khúc rơi vào dải ±20%.
  - **Khoảng phần dư 80% (P10 – P90)** theo 5 phân khúc giá (`< 3`, `3–6`, `6–10`, `10–20`, `> 20 tỷ`) trích từ `src/segment_residuals.csv` (dùng tỷ số nhân cho `M2–M5` và phần dư cộng cho `M1`).
  - **MAE phân khúc (tập Test)** đặt cạnh ghi chú rõ ràng về **Test MAE toàn tập** như một chỉ số tổng quan, không phải dải `±` cố định cho từng căn.
- **Cảnh báo miền dữ liệu và ngoại suy**:
  - **Cảnh báo ngoại suy diện tích (`A < 20 m²` hoặc `A > 300 m²`)**: cảnh báo nổi bật khi diện tích nằm ngoài miền dữ liệu dày đặc (`< 20 m²` chỉ chiếm 0.055%, dưới phân vị 0.1%; `> 300 m²` thuộc top 1% siêu sang nơi `M3–M5` ngoại suy mạnh).
  - **Cảnh báo quận thuộc nhóm `Other`**: cảnh báo rõ khi người dùng chọn 1 trong 6 huyện `< 50` tin tập Train (`Ba Vì`, `Mê Linh`, `Quốc Oai`, `Sóc Sơn`, `Sơn Tây`, `Thường Tín`) vì cả 6 huyện dùng chung một hệ số `Other`.
  - **Cảnh báo giá không dương**: kích hoạt khi `M1 Baseline` dự đoán giá $\le 0$ trên các căn nhỏ ở huyện ngoại thành.
- **Biểu đồ cột ngang so sánh 5 mô hình**: chạy dự đoán song song trên cả 5 mô hình cho chính căn hộ vừa nhập (tô xanh mô hình đang chọn), giúp người dùng quan sát ngay sự khác biệt giữa các giả định mô hình.

### 3.4. Ba tab trực quan hóa chuyên sâu
1. **Phân tích độ nhạy & Thị trường**:
   - **Đường cong độ nhạy theo diện tích**: thể hiện giá dự đoán theo diện tích (kèm tùy chọn dải tham khảo `±20%`, vùng tô nhạt đánh dấu biên ngoại suy `< 20 m²` và `> 300 m²`, ngôi sao đỏ đánh dấu căn hộ hiện tại và lớp tin rao thực tế).
   - **Widget Độ nhạy theo số phòng**: biểu đồ đường kép cho thấy giá dự đoán thay đổi ra sao khi tăng/giảm số phòng ngủ hoặc số phòng tắm tại đúng diện tích và quận đang chọn, kèm tác động biên `+1 PN` / `+1 WC`.
   - **Widget So sánh quận/huyện tại input hiện tại**: biểu đồ cột ngang xếp hạng giá dự đoán cho cùng tổ hợp `(area, bedroom, bathroom)` trên toàn bộ 20 quận chính và nhóm `Other`, tô nổi bật quận đang chọn.
2. **So sánh hiệu năng M1 – M5**: bảng tổng hợp các chỉ số từ `src/metrics.csv` đi kèm 2 biểu đồ cột so sánh `Test R²` và cặp sai số `Test RMSE / Test MAE`.
3. **Hệ số hồi quy (Giải thích mô hình)**: trực quan hóa Top $N$ hệ số có độ lớn lớn nhất lấy từ `model.get_coefficients()`, tự động định dạng tên đặc trưng nội bộ của scikit-learn sang nhãn tiếng Việt dễ đọc (ví dụ `area_x_district__district_name_Hoàn Kiếm` $\rightarrow$ `log(area) × Hoàn Kiếm`), phân biệt rõ chiều tăng/giảm giá và kèm hướng dẫn diễn giải theo thang gốc (M1) hoặc thang log (M2–M5).

---

## 4. Minh họa kết quả dự đoán thực tế giữa 5 mô hình

Bảng dưới đây ghi lại đầu ra thực tế từ 5 file weight trên 4 kịch bản đại diện để kiểm chứng hành vi mô hình trên ứng dụng:

| Kịch bản căn hộ | M1 Baseline | M2 Log-Log | M3 Interaction | M4 Polynomial | M5 Room Inter. | Nhận xét |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Nhỏ, ngoại thành (`20 m²`, 1 PN, 1 WC, Thanh Oai) | **-2.45 tỷ** | 0.88 tỷ | 1.38 tỷ | 1.63 tỷ | 1.57 tỷ | M1 bị giá âm; M2–M5 luôn dương nhờ thang log |
| Phổ thông nội đô (`80 m²`, 2 PN, 2 WC, Cầu Giấy) | 8.33 tỷ | 8.32 tỷ | 8.32 tỷ | 8.17 tỷ | 8.14 tỷ | Cả 5 mô hình hội tụ rất sát ở phân khúc trung bình |
| Căn lớn trung tâm (`300 m²`, 4 PN, 4 WC, Hoàn Kiếm) | 45.20 tỷ | 37.84 tỷ | 75.12 tỷ | 90.80 tỷ | 86.06 tỷ | M3–M5 bắt được độ dốc theo quận và độ cong phân khúc cao cấp |
| Thiếu thông tin phòng (`80 m²`, `None` PN/WC, Nam Từ Liêm) | 7.15 tỷ | 7.29 tỷ | 7.27 tỷ | 7.08 tỷ | 7.05 tỷ | Impute median trong pipeline hoạt động ổn định, không lỗi |

---

## 5. Hướng dẫn chạy và kiểm thử

### Khởi chạy ứng dụng

Từ thư mục gốc của dự án (sau khi kích hoạt môi trường ảo và cài đặt `requirements.txt`):

```bash
streamlit run src/app.py
```

Ứng dụng mặc định mở tại `http://localhost:8501`. Vì thư mục `src/weights/` và `src/metrics.csv` đã được lưu sẵn trong kho mã nguồn, ứng dụng có thể chạy ngay mà không bắt buộc phải tải lại tập dữ liệu raw.

### Kiểm thử tự động

Bộ kiểm thử tại `tests/test_app.py` xác minh toàn bộ tầng dự đoán và quy tắc dữ liệu của ứng dụng bằng `pytest`:

- Kiểm tra cả 5 file weight tải thành công và đều là lớp con của `BaseLinearRegressionModel`.
- Kiểm tra `src/metrics.csv` khớp đầy đủ 5 mô hình và đủ các cột chỉ số.
- Kiểm tra toàn bộ 26 quận/huyện đều cho ra dự đoán hữu hạn trên cả 5 mô hình (và luôn dương với `M2 – M5`).
- Kiểm tra cờ cảnh báo giá không dương (`is_non_positive`) ở `M1 Baseline` trên căn hộ nhỏ ngoại thành, chế độ thiếu số phòng (`None`), bộ phân tích diện tích hỗ trợ dấu `.` / `,` (`parse_area_input`), đường cong độ nhạy theo diện tích và bộ định dạng tên đặc trưng.

Chạy toàn bộ unit test:

```bash
python -m pytest
```

---

## 6. Hạn chế và hướng phát triển

- **Phạm vi đặc trưng**: Ứng dụng chỉ dùng 4 đặc trưng tĩnh (`area`, `bedroom_count`, `bathroom_count`, `district_name`), chưa phản ánh tên dự án, chất lượng nội thất, tầng/view hay biến động giá theo thời gian (`published_at` / time drift).
- **Nhóm huyện ngoại thành ít dữ liệu**: 6 huyện có dưới 50 tin trên tập Train dùng chung hệ số `Other`, nên độ phân tách giá giữa các huyện này còn hạn chế.
- **Hướng mở rộng**: cho phép người dùng nhập danh sách nhiều căn hộ qua file CSV để định giá hàng loạt, bổ sung kiểm định phân vị phần dư theo từng quận lớn và triển khai lên Streamlit Community Cloud để truy cập trực tuyến.
