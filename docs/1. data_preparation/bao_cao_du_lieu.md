# Báo cáo dữ liệu — Giá chào bán căn hộ tại Hà Nội

## 1. Bài toán và phạm vi

Bài toán của Lab là ước lượng **giá chào bán (tỷ đồng)** từ diện tích, số phòng ngủ, số phòng tắm và quận/huyện. Đơn vị quan sát là **tin đăng**. Hai tin có thể mô tả cùng một căn hộ, và giá ghi trong tin không phải giá giao dịch đã xác nhận. Vì vậy, kết quả chỉ đại diện cho các tin căn hộ Hà Nội mà nguồn dữ liệu và các quy tắc làm sạch giữ lại.

## 2. Nguồn dữ liệu và cách thu thập

Nhóm sử dụng bộ [Tinix Vietnam Real Estate Listings 2025–2026](https://huggingface.co/datasets/tinixai/vietnam-real-estates) trên Hugging Face. [`data/download_raw.py`](../../data/download_raw.py) dùng DuckDB và `httpfs` để đọc 10 tệp Parquet qua HTTPS, ghép cột theo tên rồi chỉ giữ `province_name = 'Hà Nội'` và `property_type_name = 'Căn hộ chung cư'`. Hai trường này được chuẩn hóa Unicode và khoảng trắng trước khi so sánh. Kết quả được ghi thẳng thành CSV có tiêu đề tại `dataset/raw/vietnam_real_estates_clean_raw.csv` và đọc lại để đếm dòng. Nếu tệp đã có, chương trình tái sử dụng tệp đó trừ khi chạy với `--force`.

Số liệu dưới đây lấy từ bản Parquet cục bộ `data/raw/vietnam_real_estates_clean_raw.parquet`: **303.589 dòng, 19 cột** sau khi lọc phạm vi. Ngày đăng quan sát được trải từ **01/06/2025 đến 30/03/2026**. Bản Parquet này là đầu vào dùng để tái tạo benchmark; trình tải hiện tại xuất CSV. [Notebook dữ liệu thô](../../eda/eda_raw.ipynb) lưu kết quả khảo sát bảng cùng kích thước.

| Nhóm cột gốc | Cột | Vai trò trong quy trình |
| --- | --- | --- |
| Phạm vi | `province_name`, `property_type_name` | Dùng để lọc ở bước tải; trong bảng đã lọc, mỗi cột chỉ còn một giá trị. |
| Giá và đặc trưng vật lý | `price`, `area`, `bedroom_count`, `bathroom_count` | Kiểm tra miền giá trị; đổi giá từ đồng sang tỷ đồng. |
| Vị trí | `district_name`, `ward_name`, `street_name`, `project_name` | Dùng để so trùng; giữ quận/huyện cho mô hình. |
| Hướng và thời điểm | `house_direction`, `published_at` | Dùng để so trùng và chọn tin đại diện. |
| Không nạp vào bước làm sạch | `name`, `description`, `balcony_direction`, `floor_count`, `frontage_width`, `house_depth`, `road_width` | Tiêu đề và mô tả nằm ngoài bộ biến của Lab; hướng nhà đã được chọn cho khóa so trùng; bốn thuộc tính cuối thiếu trên 99,8%. |

## 3. Quy trình làm sạch và đối soát số dòng

[Vòng EDA đầu](../../eda/eda_raw.ipynb) phát hiện giá bằng 0, diện tích và số phòng vượt xa phạm vi căn hộ, cách ghi hướng không đồng nhất và dấu hiệu đăng lặp. [`data/preprocess.py`](../../data/preprocess.py) xử lý các vấn đề này theo thứ tự dưới đây. Số dòng loại được tính trên phần dữ liệu còn lại ở mỗi bước, nên một dòng không bị đếm hai lần.

| Bước | Quy tắc | Số dòng loại | Số dòng còn |
| --- | --- | ---: | ---: |
| — | Bản thô đã lọc phạm vi | — | 303.589 |
| 1 | Đọc 10 cột cần dùng; chuẩn hóa tên quận, phường, đường và dự án (Unicode NFC, ký tự ẩn, khoảng trắng). | 0 | 303.589 |
| 2a | Chuyển `price` sang số và loại giá thiếu hoặc không đọc được. Trên bản này, cả 34.488 trường hợp đều là giá thiếu. | 34.488 | 269.101 |
| 2b | Loại giá không dương. | 11.462 | 257.639 |
| 3 | Giữ diện tích quan sát được trong khoảng 15–500 m² và số phòng trong khoảng 1–10; giữ ô thiếu ở số phòng. | 174 | 257.465 |
| 4 | Giữ đơn giá từ 5 đến 1.000 triệu đồng/m². Dòng thiếu diện tích cũng không qua bước này. | 354 | 257.111 |
| 5 | Chuẩn hóa hướng nhà về tám hướng chính, `Không rõ` hoặc `Khác`; dữ liệu thiếu hay mâu thuẫn được đưa về `Không rõ`. | 0 | 257.111 |
| 6 | Khử trùng theo khóa tám thuộc tính, giữ tin mới nhất; nếu cùng thời điểm, ưu tiên giá cao hơn. | 145.709 | 111.402 |
| 7 | Kiểm tra số phòng là số nguyên khi có giá trị, lưu kiểu nullable `Int64` và tạo `price_billion = price / 10⁹`. | 0 | 111.402 |
| 8 | Xuất năm cột; bỏ phường, đường, dự án, hướng nhà, ngày đăng và giá tính bằng đồng. | 0 | 111.402 |

Tổng cộng loại **192.187 dòng** và giữ **36,70%** số tin sau khi lọc phạm vi. Trong đó, khử trùng là bước làm thay đổi mẫu nhiều nhất: bảng thô chỉ có **3 dòng lặp dư khi so cả 19 cột**, nhưng sau khi lọc giá và chuẩn hóa hướng, có **44.875 nhóm** lặp theo khóa tám thuộc tính, trong đó **31.294 nhóm** có nhiều mức giá.

Khóa gồm quận, phường, đường, dự án, diện tích, số phòng ngủ, số phòng tắm và hướng nhà. Các tên địa danh và dự án được so không phân biệt hoa/thường. Giá và ngày đăng dùng để **chọn** tin đại diện, không dùng để xác định nhóm. Chương trình sắp chuỗi `published_at` giảm dần (ngày thiếu xếp cuối), dựa vào định dạng ngày của nguồn. Lọc đơn giá trước khi chọn đại diện giúp tránh trường hợp một tin mới sai giá thay thế một tin cũ hợp lệ. Khóa này chỉ là quy tắc suy đoán: có thể gộp hai căn có thuộc tính giống nhau hoặc tách hai bản đăng của cùng một căn khi thuộc tính bị đổi.

## 4. Dữ liệu bàn giao cho mô hình

[EDA trên bảng trung gian](../../eda/eda_preprocessed.ipynb) dùng thêm thông tin vị trí chi tiết, hướng nhà và thời điểm đăng để đánh giá vai trò của từng cột. Sau khi khử trùng, những trường này không được đưa vào bộ biến hồi quy của Lab. Bảng cuối có đúng năm cột theo thứ tự sau:

| Cột | Kiểu logic và ý nghĩa | Số dòng thiếu |
| --- | --- | ---: |
| `district_name` | Phân loại: 26 quận/huyện theo tên trong nguồn | 0 |
| `area` | Số thực: diện tích sàn (m²) | 0 |
| `bedroom_count` | Số đếm nguyên từ 1 đến 10 | 11.009 (9,88%) |
| `bathroom_count` | Số đếm nguyên từ 1 đến 10 | 17.230 (15,47%) |
| `price_billion` | Số thực: giá chào bán, từ 0,40 đến 266 tỷ đồng | 0 |

Ô trống số phòng được giữ khi xuất CSV; pandas có thể đọc hai cột này dưới dạng số thực có giá trị thiếu. [`load_split()`](../../data/loader.py) chia ngẫu nhiên theo dòng với tỷ lệ 80/20 và `seed=42`, cho **89.121 dòng huấn luyện và 22.281 dòng kiểm tra**. Median điền thiếu, tham số chuẩn hóa và nhóm quận hiếm được xác định trong pipeline khi fit trên tập huấn luyện.

## 5. Kiểm định và khả năng tái tạo

`validate_clean` đối soát số dòng, thứ tự cột, tính hợp lệ của tên quận, miền giá trị, tính nguyên của số phòng quan sát được và giới hạn đơn giá. [Các ca kiểm thử](../../tests/test_preprocess.py) bao gồm giá không hợp lệ, thiếu số phòng và lọc đơn giá trước khử trùng. Bản dựng lại từ Parquet cục bộ vượt qua `validate_clean` và trùng SHA-256 với CSV benchmark.

Để tải và làm sạch dữ liệu theo CLI hiện tại, cài thư viện trong [`requirements.txt`](../../requirements.txt), rồi chạy từ thư mục gốc:

```bash
python data/download_raw.py
python data/preprocess.py
```

Tệp benchmark là `dataset/processed/vietnam_real_estates_clean.csv`, SHA-256 **`5d6de2a9e59806ee7b04ae329aed300a650dc733ef3c3962c69764dfe423249f`**. URL tải chưa khóa vào một phiên bản nguồn cụ thể và DuckDB không giữ thứ tự gốc; chạy CLI có thể tạo tệp cùng cấu trúc nhưng khác benchmark. Bản `data/processed/vietnam_real_estates_clean.csv` (111.494 dòng, 13 cột) là bản cũ và không được dùng trong báo cáo.

Nếu có Parquet cục bộ, đoạn dưới tái tạo tệp benchmark bằng cách kiểm tra cả nội dung và thứ tự dòng trước khi ghi:

```python
from hashlib import sha256

import pandas as pd

from data.loader import CLEAN
from data.preprocess import RAW_USECOLS, clean_dataframe, validate_clean

raw = pd.read_parquet("data/raw/vietnam_real_estates_clean_raw.parquet", columns=RAW_USECOLS)
clean, report = clean_dataframe(raw)
validate_clean(clean, report["raw_rows"], report["removed"])
content = clean.to_csv(index=False, lineterminator="\r\n").encode("utf-8")
digest = sha256(content).hexdigest()
if digest != "5d6de2a9e59806ee7b04ae329aed300a650dc733ef3c3962c69764dfe423249f":
    raise ValueError(f"Snapshot không khớp: {digest}")
CLEAN.parent.mkdir(parents=True, exist_ok=True)
CLEAN.write_bytes(content)
CLEAN.with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
```

[Báo cáo EDA](../2.%20eda/bao_cao_eda.md) trình bày phân bố, liên hệ giữa các biến và những giới hạn của tập đánh giá hiện tại.
