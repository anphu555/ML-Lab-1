"""Đọc dữ liệu sạch (CSV) và chia tập Train/Test dùng chung cho mọi mô hình.

Bước làm sạch nằm tại `data/preprocess.py` (chạy `python data/preprocess.py`).
Module này chỉ đọc trực tiếp file CSV đã làm sạch (`vietnam_real_estates_clean.csv`),
tạo thêm cờ nhị phân `has_project` và chia cố định 80/20 (`seed=42`).

MỌI mô hình bắt buộc gọi `load_split()` để so sánh công bằng trên đúng cùng 1 tập Test.
Giá trị thiếu (`bedroom_count`, `bathroom_count`) KHÔNG được điền ở đây: việc impute
nằm bên trong pipeline của từng model và chỉ fit trên tập Train (tránh Data Leakage).
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Thêm thư mục gốc project vào sys.path để chạy được cả `python data/loader.py` lẫn `python -m data.loader`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.utils import DEFAULT_NAME, DEFAULT_OUT_DIR  # noqa: E402

# Đường dẫn mặc định tới file CSV đã làm sạch.
CLEAN = DEFAULT_OUT_DIR / f"{DEFAULT_NAME}.csv"

# Tham số chia tập Train/Test cố định cho toàn bộ 5 mô hình (M1–M5).
SEED = 42
TEST_SIZE = 0.2
TARGET = "price_billion"  # Giá bán theo đơn vị tỷ VND (1e9 VND)

# Hợp đồng 6 biến đầu vào dùng chung cho các mô hình trong `src/models/` và `src/app.py`.
NUMERIC = ["area", "bedroom_count", "bathroom_count"]
CATEGORICAL = ["district_name", "house_direction"]
BINARY = ["has_project"]  # 1 nếu tin có tên dự án (`project_name` không rỗng), ngược lại 0
FEATURES = NUMERIC + CATEGORICAL + BINARY

# 8 hướng chính (ngoài ra còn 'Không rõ' và 'Khác' sau chuẩn hóa, dùng cho form chọn ở Streamlit app).
DIRECTIONS = ["Đông", "Tây", "Nam", "Bắc", "Đông Bắc", "Đông Nam", "Tây Bắc", "Tây Nam"]


def load_clean() -> pd.DataFrame:
    """Đọc bảng dữ liệu sạch CSV (`FINAL_COLUMNS` gồm `price_billion`) và tạo thêm cột `has_project`."""
    if not CLEAN.exists():
        raise FileNotFoundError(
            f"{CLEAN} not found. Run `python data/preprocess.py` first."
        )
    # Đọc trực tiếp CSV bằng pandas (không dùng Parquet/DuckDB) và dẫn xuất biến nhị phân has_project.
    return pd.read_csv(CLEAN, low_memory=False).assign(
        has_project=lambda d: d["project_name"].notna().astype(int)
    )


def load_split():
    """Trả về `(X_train, X_test, y_train, y_test)` cố định 80/20 (seed=42) cho mọi mô hình."""
    df = load_clean()
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


if __name__ == "__main__":
    # Cho phép chạy trực tiếp để kiểm tra nhanh kích thước bảng, thống kê mô tả và số dòng Train/Test.
    df = load_clean()
    print(df.shape)
    print(df[FEATURES + [TARGET]].describe(include="all").T)
    X_train, X_test, *_ = load_split()
    print(f"train={len(X_train):,} test={len(X_test):,}")
