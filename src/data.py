"""Shared data loading and train/test split.

The cleaning itself lives in src/preprocess/ (run `python scripts/preprocess_full.py`).
This module only reads the processed table and makes the split.

EVERY model must use `load_split()` so all models are compared on the exact same
rows. Do not re-split inside your own model file. Missing values (bedroom_count,
bathroom_count, ...) are NOT filled here: imputation is part of each model's
pipeline and is fitted on the training split only.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "vietnam_real_estates_clean.parquet"

SEED = 42
TEST_SIZE = 0.2
TARGET = "price_billion"  # price in tỷ VND (1e9 VND)

NUMERIC = ["area", "bedroom_count", "bathroom_count"]
CATEGORICAL = ["district_name", "house_direction", "balcony_direction"]
BINARY = ["has_project"]  # 1 if the listing names a project, else 0 (derived from project_name)
FEATURES = NUMERIC + CATEGORICAL + BINARY
# Canonical compass directions (the "Không rõ" / "Khác" values are also valid categories).
DIRECTIONS = ["Đông", "Tây", "Nam", "Bắc", "Đông Bắc", "Đông Nam", "Tây Bắc", "Tây Nam"]


def load_clean() -> pd.DataFrame:
    """Return the processed table (FINAL_COLUMNS incl. price_billion) plus has_project."""
    if not CLEAN.exists():
        raise FileNotFoundError(
            f"{CLEAN} not found. Run `python scripts/preprocess_full.py` first."
        )
    return pd.read_parquet(CLEAN).assign(
        has_project=lambda d: d["project_name"].notna().astype(int)
    )


def load_split():
    """Return X_train, X_test, y_train, y_test: identical for every model."""
    df = load_clean()
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


if __name__ == "__main__":
    df = load_clean()
    print(df.shape)
    print(df[FEATURES + [TARGET]].describe(include="all").T)
    X_train, X_test, *_ = load_split()
    print(f"train={len(X_train):,} test={len(X_test):,}")
