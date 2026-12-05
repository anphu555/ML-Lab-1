# `data/` — Dataset Fetching, Preprocessing & Loading

Thư mục này được tối giản còn đúng **4 file code** với vai trò tách bạch:

- **DuckDB** chỉ dùng duy nhất ở `download_raw.py` để truy vấn remote Parquet shards từ Hugging Face và xuất thẳng ra file RAW CSV.
- **Thuần `pandas` + `CSV`** cho toàn bộ bước làm sạch (`preprocess.py`) và tải dữ liệu huấn luyện (`loader.py`).

## Contents

| Path | Role |
| --- | --- |
| `utils.py` | Hằng số dùng chung (`NUMERIC_BOUNDS`, `PRICE_PER_M2_BOUNDS`, `DUP_KEY`, `FINAL_COLUMNS`, ...) và hàm chuẩn hóa thuần Python `normalize_text()`, `normalize_direction()`, `self_test()`. |
| `download_raw.py` | Bước mạng (duy nhất dùng DuckDB `httpfs`): lọc phạm vi `Hà Nội` + `Căn hộ chung cư` từ 10 shard Parquet trên Hugging Face và xuất thẳng ra `dataset/raw/<name>_raw.csv`. |
| `preprocess.py` | Bước làm sạch offline (thuần `pandas`, không DuckDB): đọc 10 cột cần thiết từ `dataset/raw/<name>_raw.csv`, chạy 7 bước làm sạch [EDA 1] + 1 bước rút gọn [EDA 2] (tạo `has_project`, bỏ `ward_name`/`street_name`/`project_name`/`house_direction`/`published_at`/`price`), xuất `dataset/processed/<name>.csv` (6 cột gọn gồm `has_project` và `price_billion`). |
| `loader.py` | Đọc trực tiếp `dataset/processed/vietnam_real_estates_clean.csv` (6 cột, hỗ trợ tương thích ngược nếu CSV còn `project_name`), chia cố định 80/20 (`seed=42`) trên 5 biến đầu vào (`area`, `bedroom_count`, `bathroom_count`, `district_name`, `has_project`) qua `load_clean()` và `load_split()`. |

## Quick Start

```bash
# 1. Tải dữ liệu thô từ Hugging Face -> dataset/raw/vietnam_real_estates_clean_raw.csv
python data/download_raw.py           # dùng --force để ghi đè file raw CSV có sẵn

# 2. Làm sạch offline bằng pandas -> dataset/processed/vietnam_real_estates_clean.csv
python data/preprocess.py

# 3. Kiểm tra bảng dữ liệu sạch và kích thước Train/Test
python -m data.loader

# 4. Chạy toàn bộ unit test
python -m pytest
```
