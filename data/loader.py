"""Đọc dữ liệu sạch (CSV) và chia tập Train/Test dùng chung cho 5 mô hình (M1-M5).

File CSV sạch (`dataset/processed/vietnam_real_estates_clean.csv`) được tạo bởi
`data/preprocess.py` với đúng 5 cột sau 2 vòng EDA:
  - 4 biến đầu vào: `area`, `bedroom_count`, `bathroom_count`, `district_name`
  - 1 biến mục tiêu: `price_billion` (tỷ VND)

MỌI mô hình bắt buộc gọi `load_split()` để đánh giá công bằng trên cùng tập Train/Test 80/20 (`seed=42`).
Giá trị thiếu (`bedroom_count`, `bathroom_count`) và gom nhóm quận hiếm KHÔNG xử lý ở đây:
việc impute và One-Hot (`min_frequency=50`) nằm trong pipeline từng model và chỉ fit trên Train.
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.utils import DEFAULT_NAME, DEFAULT_OUT_DIR  # noqa: E402

CLEAN = DEFAULT_OUT_DIR / f"{DEFAULT_NAME}.csv"
SEED = 42
TEST_SIZE = 0.2
TARGET = "price_billion"

# Hợp đồng 4 biến đầu vào dùng chung sau EDA 2 (đã bỏ `house_direction`, `ward_name`, `street_name`, `project_name`).
NUMERIC = ["area", "bedroom_count", "bathroom_count"]
CATEGORICAL = ["district_name"]
FEATURES = NUMERIC + CATEGORICAL


def load_clean() -> pd.DataFrame:
    """Đọc bảng dữ liệu sạch CSV (`5` cột sau EDA 2)."""
    if not CLEAN.exists():
        raise FileNotFoundError(f"{CLEAN} not found. Run `python data/preprocess.py` first.")
    return pd.read_csv(CLEAN, low_memory=False)


def load_split():
    """Trả về `(X_train, X_test, y_train, y_test)` cố định 80/20 (`seed=42`) cho mọi mô hình."""
    df = load_clean()
    return train_test_split(df[FEATURES], df[TARGET], test_size=TEST_SIZE, random_state=SEED)


if __name__ == "__main__":
    df = load_clean()
    print(df.shape)
    print(df[FEATURES + [TARGET]].describe(include="all").T)
    X_train, X_test, *_ = load_split()
    print(f"train={len(X_train):,} test={len(X_test):,}")
