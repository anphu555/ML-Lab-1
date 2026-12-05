"""Tiền xử lý dữ liệu chung cư Hà Nội bằng thuần pandas (RAW CSV -> CLEAN CSV).

Chỉ đọc 10 cột cần dùng từ `dataset/raw/<name>_raw.csv` và chạy tuần tự 8 bước làm sạch
theo quy luật rút ra sau 2 vòng EDA (`docs/2. eda/eda_summary.md`), rồi xuất ra
`dataset/processed/<name>.csv` (6 cột gọn gồm `has_project` và `price_billion`).

Thứ tự quy luật:
  [EDA 1] 1. Chọn 10 cột nguồn (`RAW_USECOLS`) & chuẩn hóa text (Unicode NFC, khoảng trắng, xóa ký tự ẩn).
  [EDA 1] 2. Làm sạch biến mục tiêu `price` (loại NULL / lỗi định dạng / `<= 0`).
  [EDA 1] 3. Lọc outlier theo ngưỡng vật lý `NUMERIC_BOUNDS` (`area` ∈ [15, 500], phòng ∈ [1, 10]; giữ NULL số phòng).
  [EDA 1] 4. Lọc đơn giá `price / area / 1e6` ∈ [5, 1000] triệu/m² (TRƯỚC dedup để tránh tin sai giá đè tin cũ hợp lệ).
  [EDA 1] 5. Chuẩn hóa `house_direction` về 10 nhãn chuẩn (TRƯỚC dedup để gom biến thể cùng hướng về 1 khóa).
  [EDA 1] 6. Khử trùng lặp theo 8 thuộc tính (`DUP_KEY`, không phân biệt hoa/thường), giữ tin mới nhất theo `published_at`.
  [EDA 1] 7. Kiểm tra tính nguyên, ép kiểu nullable `Int64` cho số phòng và tạo `price_billion = price / 1e9`.
  [EDA 2] 8. Tạo cờ nhị phân `has_project` từ `project_name`, rồi bỏ các cột không dùng cho 5 model cơ bản
             (`ward_name`, `street_name`, `project_name`, `house_direction`, `published_at`, `price`) ở CSV đầu ra.

Cách chạy:
  python data/preprocess.py
  python data/preprocess.py --raw-csv dataset/raw/vietnam_real_estates_clean_raw.csv
  python data/preprocess.py --name sample_clean --out-dir dataset/processed/_smoke
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.utils import (  # noqa: E402
    CANONICAL_DIRECTIONS,
    CONTROL_RE,
    DEFAULT_NAME,
    DEFAULT_OUT_DIR,
    DEFAULT_RAW_DIR,
    DUP_KEY,
    FINAL_COLUMNS,
    INTEGER_COUNT_COLUMNS,
    NUMERIC_BOUNDS,
    PRICE_PER_M2_BOUNDS,
    RAW_USECOLS,
    TEXT_FIELDS,
    UNKNOWN_DIRECTION,
    ZERO_WIDTH_RE,
    normalize_direction,
    normalize_text,
    raw_csv_path_for,
    self_test,
)


def _map_unique(series: pd.Series, fn) -> pd.Series:
    """Ánh xạ `fn` trên tập giá trị duy nhất rồi map ngược lại Series để tăng tốc trên 300k dòng."""
    uniques = series.dropna().unique()
    return series.map({v: fn(v) for v in uniques})


def _has_control_chars(series: pd.Series) -> bool:
    """Trả về True nếu Series text còn bất kỳ ký tự điều khiển ẩn nào."""
    return bool(series.map(lambda v: bool(CONTROL_RE.search(v)) if isinstance(v, str) else False).any())


def _dup_key_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo bảng khóa 8 thuộc tính với các cột text chuyển chữ thường để so trùng không phân biệt hoa/thường."""
    text_set = set(TEXT_FIELDS)
    return pd.DataFrame(
        {
            col: (
                df[col].astype("object").map(lambda v: v.lower() if isinstance(v, str) else None)
                if col in text_set
                else df[col]
            )
            for col in DUP_KEY
        },
        index=df.index,
    )


def clean_dataframe(raw_df: pd.DataFrame, log=print) -> tuple[pd.DataFrame, dict]:
    """Chạy tuần tự 8 bước làm sạch (EDA 1 + EDA 2) trên DataFrame thô và trả về `(clean_df, report)`."""
    raw_rows = len(raw_df)
    removed: dict[str, int] = {}
    info: dict[str, object] = {}

    # ── [EDA 1] Bước 1: Chọn 10 cột nguồn & chuẩn hóa text (không xóa dòng) ───
    df = raw_df[RAW_USECOLS].copy()
    zw_counts: dict[str, int] = {}
    for col in TEXT_FIELDS:
        s_str = df[col].astype("object")
        zw_counts[col] = int(s_str.map(lambda v: bool(ZERO_WIDTH_RE.search(v)) if isinstance(v, str) else False).sum())
        df[col] = _map_unique(s_str, normalize_text)
        if _has_control_chars(df[col]):
            raise AssertionError(f"[check failed] control characters remain in {col}")
    info["zero_width_removed"] = zw_counts

    # ── [EDA 1] Bước 2: Làm sạch biến mục tiêu `price` ────────────────────────
    price_raw = df["price"]
    price_num = pd.to_numeric(price_raw, errors="coerce")
    non_empty = price_raw.notna() & (price_raw.astype(str).str.strip() != "")
    info["price_non_empty_unparseable"] = int((non_empty & price_num.isna()).sum())
    removed["price NULL or unparseable"] = int(price_num.isna().sum())
    removed["price <= 0"] = int((price_num <= 0).sum())
    df["price"] = price_num
    df = df[df["price"] > 0].copy()

    # ── [EDA 1] Bước 3: Lọc outlier theo ngưỡng vật lý `NUMERIC_BOUNDS` ───────
    # Giữ nguyên NULL ở bedroom_count / bathroom_count để pipeline model tự impute trên Train.
    viol: dict[str, int] = {}
    keep_mask = pd.Series(True, index=df.index)
    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")
        bad = df[col].notna() & ((df[col] < lo) | ((df[col] > hi) if hi is not None else False))
        viol[col] = int(bad.sum())
        keep_mask &= ~bad
    info["numeric_violations"] = viol
    n_before = len(df)
    df = df[keep_mask].copy()
    removed["numeric bounds"] = n_before - len(df)

    # ── [EDA 1] Bước 4: Lọc đơn giá hợp lý [5, 1000] tr/m² (TRƯỚC dedup) ──────
    lo_ppm2, hi_ppm2 = PRICE_PER_M2_BOUNDS
    ppm2 = df["price"] / df["area"] / 1e6
    n_before = len(df)
    df = df[ppm2.between(lo_ppm2, hi_ppm2, inclusive="both")].copy()
    removed[f"price/m2 outside [{lo_ppm2}, {hi_ppm2}]"] = n_before - len(df)

    # ── [EDA 1] Bước 5: Chuẩn hóa `house_direction` về 10 nhãn (TRƯỚC dedup) ──
    df["house_direction"] = _map_unique(df["house_direction"], normalize_direction).fillna(UNKNOWN_DIRECTION)
    if not set(df["house_direction"].unique()).issubset(CANONICAL_DIRECTIONS):
        raise AssertionError("[check failed] house_direction contains values outside canonical set")

    # ── [EDA 1] Bước 6: Khử trùng lặp theo khóa 8 thuộc tính (giữ tin mới nhất)
    n_before = len(df)
    key_df = _dup_key_frame(df)
    grp_sizes = key_df.groupby(DUP_KEY, dropna=False, sort=False).size()
    price_nunique = key_df.assign(_p=df["price"]).groupby(DUP_KEY, dropna=False, sort=False)["_p"].nunique()
    info["key_duplicate_groups"] = int((grp_sizes > 1).sum())
    info["key_conflict_groups"] = int(((grp_sizes > 1) & (price_nunique > 1)).sum())

    df["_pub_sort"] = df["published_at"].astype("object").where(df["published_at"].notna(), None)
    df = df.sort_values(by=["_pub_sort", "price"], ascending=[False, False], na_position="last", kind="mergesort")
    df = df.loc[~_dup_key_frame(df).duplicated(keep="first")].drop(columns=["_pub_sort"]).copy()
    removed["duplicate key (keep newest)"] = n_before - len(df)
    if _dup_key_frame(df).duplicated().any():
        raise AssertionError("[check failed] duplicate groups remain on 8-attribute key")

    # ── [EDA 1] Bước 7: Ép kiểu nullable `Int64` cho số phòng & tạo `price_billion`
    for col in INTEGER_COUNT_COLUMNS:
        non_null = df[col].dropna()
        if (non_null != np.floor(non_null)).any():
            raise AssertionError(f"[check failed] {int((non_null != np.floor(non_null)).sum())} non-integer values in {col}")
        df[col] = df[col].astype("Int64")
    df["price_billion"] = df["price"] / 1e9

    # ── [EDA 2] Bước 8: Tạo `has_project` & rút gọn CSV đầu ra còn 6 cột ──────
    # Vẫn giữ đủ 8 thuộc tính đến hết bước 6 để dedup chính xác, sau đó mới loại
    # `ward_name`, `street_name`, `project_name`, `house_direction`, `published_at`, `price`.
    df["has_project"] = df["project_name"].notna().astype("int64")
    df = df[FINAL_COLUMNS].reset_index(drop=True)

    for stage, n_drop in removed.items():
        log(f"  removed {stage}: {n_drop:,}")

    report = {
        "raw_rows": raw_rows,
        "removed": removed,
        "final_rows": len(df),
        "ppm2_bounds": (float(lo_ppm2), float(hi_ppm2)),
        "info": info,
    }
    return df, report


def validate_clean(df: pd.DataFrame, raw_rows: int, removed: dict[str, int]) -> None:
    """Kiểm định nhất quán trên 6 cột đầu ra; nâng AssertionError ngay nếu có sai lệch."""
    expected_rows = raw_rows - sum(removed.values())
    if expected_rows != len(df):
        raise AssertionError(
            f"[check failed] row count mismatch: raw {raw_rows} - removed {sum(removed.values())} "
            f"= {expected_rows}, final {len(df)}"
        )
    if list(df.columns) != FINAL_COLUMNS:
        raise AssertionError(f"[check failed] columns differ: got {list(df.columns)}, expected {FINAL_COLUMNS}")

    if df["price_billion"].isna().any() or (df["price_billion"] <= 0).any():
        raise AssertionError("[check failed] price_billion contains NULL or <= 0")
    if df["has_project"].isna().any() or not set(df["has_project"].unique()).issubset({0, 1}):
        raise AssertionError("[check failed] has_project must contain only 0 or 1")
    if df["district_name"].isna().any() or _has_control_chars(df["district_name"]):
        raise AssertionError("[check failed] district_name contains NULL or control characters")

    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        s = df[col].dropna()
        bad = (s < lo) | ((s > hi) if hi is not None else False)
        if bad.any():
            raise AssertionError(f"[check failed] {int(bad.sum())} rows of {col} outside [{lo}, {hi}]")
    for col in INTEGER_COUNT_COLUMNS:
        s = df[col].dropna().astype(float)
        if (s != np.floor(s)).any():
            raise AssertionError(f"[check failed] non-integer values in {col}")

    lo_ppm2, hi_ppm2 = PRICE_PER_M2_BOUNDS
    if len(df) > 0:
        ppm2 = df["price_billion"] * 1000.0 / df["area"]
        if (~ppm2.between(lo_ppm2, hi_ppm2, inclusive="both")).any():
            raise AssertionError(f"[check failed] rows outside price/m2 bounds [{lo_ppm2}, {hi_ppm2}]")


def run_preprocess(raw_csv: Path, out_csv: Path, log=print) -> dict:
    """Đọc RAW CSV, chạy 8 bước làm sạch + kiểm định và ghi ra CLEAN CSV (6 cột)."""
    raw_csv, out_csv = Path(raw_csv).resolve(), Path(out_csv).resolve()
    if not raw_csv.exists():
        raise FileNotFoundError(f"raw csv not found: {raw_csv}")

    t0 = time.time()
    log(f"reading raw csv {raw_csv} ({len(RAW_USECOLS)} columns via usecols) ...")
    str_cols = {c: "object" for c in TEXT_FIELDS + ["house_direction", "price", "published_at"]}
    raw_df = pd.read_csv(raw_csv, usecols=RAW_USECOLS, dtype=str_cols, low_memory=False)
    log(f"raw rows: {len(raw_df):,}")

    clean_df, report = clean_dataframe(raw_df, log=log)
    validate_clean(clean_df, report["raw_rows"], report["removed"])
    log(f"all consistency checks passed on {report['final_rows']:,} rows")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_csv, index=False)
    log(f"wrote {out_csv} ({out_csv.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")
    log(f"final rows: {report['final_rows']:,}")
    return {**report, "raw_csv": str(raw_csv), "out_csv": str(out_csv)}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-csv", type=Path, default=None, help="Đường dẫn file raw CSV.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Thư mục xuất clean CSV.")
    parser.add_argument("--name", default=DEFAULT_NAME, help="Tên gốc file raw/clean CSV.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Thư mục chứa raw CSV.")
    args = parser.parse_args()

    raw_csv = args.raw_csv.resolve() if args.raw_csv is not None else raw_csv_path_for(args.raw_dir, args.name)
    if not raw_csv.exists():
        parser.error(f"raw csv not found: {raw_csv}\ndownload it first: python data/download_raw.py --name {args.name}")

    self_test()
    print("direction normalization self-test: OK")
    run_preprocess(raw_csv, Path(args.out_dir).resolve() / f"{args.name}.csv")


if __name__ == "__main__":
    main()
