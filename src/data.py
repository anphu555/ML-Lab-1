"""Shared data loading, cleaning and train/test split.

EVERY model must use `load_split()` so all five models are compared on the
exact same rows. Do not re-split inside your own model file.

Cleaning thresholds below are starting defaults: L1-lead should confirm them
with the EDA notebook and justify each one in the report.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "hanoi_apartments.csv"
CLEAN = ROOT / "data" / "processed" / "hanoi_apartments_clean.csv"

SEED = 42
TEST_SIZE = 0.2
TARGET = "price_billion"  # price in tỷ VND (1e9 VND)

NUMERIC = ["area", "bedroom_count", "bathroom_count"]
CATEGORICAL = ["district_name", "house_direction", "balcony_direction"]
BINARY = ["has_project"]
FEATURES = NUMERIC + CATEGORICAL + BINARY
DIRECTIONS = ["Đông", "Tây", "Nam", "Bắc", "Đông Bắc", "Đông Nam", "Tây Bắc", "Tây Nam"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw listings into a modelling table. Each step is logged with row counts."""
    steps = []

    def log(name, d):
        steps.append((name, len(d)))
        return d

    d = log("raw", df.copy())
    d = log("price & area present", d.dropna(subset=["price", "area"]))
    d["price_billion"] = d["price"] / 1e9
    # Rentals and typos: Hanoi apartments for sale are ~1-30 tỷ.
    d = log("0.5 <= price <= 50 tỷ", d[d["price_billion"].between(0.5, 50)])
    d = log("20 <= area <= 300 m²", d[d["area"].between(20, 300)])
    # Price per m² removes listings where price or area was mistyped.
    ppm2 = d["price"] / d["area"] / 1e6  # million VND per m²
    lo, hi = ppm2.quantile([0.01, 0.99])
    d = log("price/m² within 1st-99th pct", d[ppm2.between(lo, hi)])
    d["bedroom_count"] = d["bedroom_count"].fillna(d["bedroom_count"].median())
    d["bathroom_count"] = d["bathroom_count"].fillna(d["bathroom_count"].median())
    d = log("1-5 bedrooms, 1-5 bathrooms",
            d[d["bedroom_count"].between(1, 5) & d["bathroom_count"].between(1, 5)])
    for col in ["house_direction", "balcony_direction"]:
        # "Tây - Bắc" and "Tây Bắc" are the same direction; multi-direction strings -> "Khác".
        s = d[col].str.replace(r"\s*-\s*", " ", regex=True).str.strip()
        s = s.where(s.isin(DIRECTIONS) | s.isna(), "Khác")
        d[col] = s.fillna("Không rõ")
    d["has_project"] = d["project_name"].notna().astype(int)
    # The same apartment is often re-posted: drop exact duplicates.
    d = log("drop re-posted duplicates", d.drop_duplicates(
        subset=["district_name", "ward_name", "project_name", "area", "price", "bedroom_count"]))

    for name, n in steps:
        print(f"  {name:<32} {n:>9,}")
    return d[FEATURES + [TARGET, "published_at"]].reset_index(drop=True)


def load_clean(refresh: bool = False) -> pd.DataFrame:
    if refresh or not CLEAN.exists():
        df = clean(pd.read_csv(RAW))
        CLEAN.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEAN, index=False)
    return pd.read_csv(CLEAN)


def load_split():
    """Return X_train, X_test, y_train, y_test — identical for every model."""
    df = load_clean()
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)


if __name__ == "__main__":
    df = load_clean(refresh=True)
    print(df.describe(include="all").T)
    print("Districts:", df["district_name"].nunique())
    X_train, X_test, *_ = load_split()
    print(f"train={len(X_train):,} test={len(X_test):,}")
