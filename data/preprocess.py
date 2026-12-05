"""Tiền xử lý dữ liệu chung cư Hà Nội bằng thuần pandas (RAW CSV -> CLEAN CSV).

Không phụ thuộc DuckDB hay Parquet: chỉ đọc đúng 10 cột cần dùng từ file
`dataset/raw/<name>_raw.csv` (bỏ qua 2 cột văn bản lớn `name`/`description`,
4 cột rỗng >99.8%, `balcony_direction` và 2 cột hằng số `property_type_name`/`province_name`
ngay từ lúc đọc), chạy 7 bước làm sạch tuần tự theo quy luật từ EDA (`eda/eda.ipynb`),
kiểm định nhất quán và xuất ra `dataset/processed/<name>.csv` (11 cột gồm `price_billion`).

Thứ tự 7 bước làm sạch:
  1. Chuẩn hóa text (Unicode NFC, khoảng trắng, xóa ký tự ẩn zero-width/BOM).
  2. Làm sạch biến mục tiêu `price` (loại NULL / không ép kiểu được / `<= 0`).
  3. Lọc outlier theo ngưỡng vật lý `NUMERIC_BOUNDS` (`area` ∈ [15, 500] m²,
     `bedroom_count` ∈ [1, 10], `bathroom_count` ∈ [1, 10]; giữ nguyên NULL số phòng).
  4. Lọc đơn giá `price / area / 1e6` ∈ [5, 1000] triệu/m² (TRƯỚC dedup để tránh
     chọn nhầm tin mới gõ sai giá rồi xóa mất cả căn hộ).
  5. Chuẩn hóa `house_direction` về 10 nhãn chuẩn (TRƯỚC dedup để gộp các biến thể
     như 'Tây - Nam' và 'Tây Nam' về chung 1 khóa).
  6. Khử trùng lặp theo 8 thuộc tính căn hộ (`DUP_KEY`, không phân biệt hoa/thường
     trên cột text), giữ tin mới nhất theo `published_at` (hòa thì lấy giá cao hơn).
  7. Kiểm tra tính nguyên, ép kiểu nullable `Int64` cho số phòng và tạo target `price_billion`.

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

# Thêm thư mục gốc project vào sys.path để chạy trực tiếp được bằng `python data/preprocess.py`.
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
    """Ánh xạ hàm `fn` trên tập giá trị duy nhất rồi map ngược lại Series.

    Tối ưu tốc độ gấp nhiều lần so với `series.apply(fn)` trên 300k dòng
    (vd. `district_name` chỉ có ~27 giá trị phân biệt thay vì chạy 300k lần).
    """
    uniques = series.dropna().unique()
    mapping = {v: fn(v) for v in uniques}
    return series.map(mapping)


def _dup_key_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo DataFrame khóa trùng lặp (8 cột) với các cột text chuyển sang chữ thường (`lower`).

    Giúp 'Vinhomes Ocean Park' và 'VINHOMES OCEAN PARK' gom chung 1 căn hộ mà vẫn
    giữ nguyên chữ hoa/thường gốc trên bảng dữ liệu chính `df`.
    """
    text_set = set(TEXT_FIELDS)
    data = {}
    for col in DUP_KEY:
        if col in text_set:
            data[col] = df[col].astype("object").map(lambda v: v.lower() if isinstance(v, str) else None)
        else:
            data[col] = df[col]
    return pd.DataFrame(data, index=df.index)


def clean_dataframe(raw_df: pd.DataFrame, log=print) -> tuple[pd.DataFrame, dict]:
    """Chạy tuần tự 7 bước làm sạch trên DataFrame thô và trả về `(clean_df, report)`. Luật lấy từ EDA raw"""
    raw_rows = len(raw_df)
    removed: dict[str, int] = {}  # Lưu số dòng bị loại ở từng bước để đối soát tổng
    info: dict[str, object] = {}  # Lưu các thống kê phụ phục vụ báo cáo

    # ── Bước 1: Chọn cột hợp lệ & chuẩn hóa text (không xóa dòng) ─────────────
    # Chỉ lấy đúng 10 cột trong RAW_USECOLS (loại 4 cột rỗng >99.8% (floor_count, frontage_width, house_depth, road_width),
    # 2 cột hằng số (property_type_name, province_name), name, description, balcony_direction).
    df = raw_df[RAW_USECOLS].copy()
    zero_width_counts: dict[str, int] = {}
    for col in TEXT_FIELDS:
        s_str = df[col].astype("object")
        # Đếm số dòng có ký tự vô hình trước khi xóa để ghi nhận trong báo cáo.
        zero_width_counts[col] = int(
            s_str.map(lambda v: bool(ZERO_WIDTH_RE.search(v)) if isinstance(v, str) else False).sum()
        )
        # Chuẩn hóa NFC, NBSP, khoảng trắng và đổi chuỗi trắng thành None.
        df[col] = _map_unique(s_str, normalize_text)
        # Dừng ngay nếu vẫn còn ký tự điều khiển bất thường trong cột text.
        has_ctrl = df[col].map(lambda v: bool(CONTROL_RE.search(v)) if isinstance(v, str) else False).any()
        if has_ctrl:
            raise AssertionError(f"[check failed] control characters remain in {col}")
    info["zero_width_removed"] = zero_width_counts

    # ── Bước 2: Làm sạch biến mục tiêu `price` ────────────────────────────────
    # Ép chuỗi giá sang số thực; giá trị không ép được (vd. 'abc', '') thành NaN.
    price_raw = df["price"]
    price_num = pd.to_numeric(price_raw, errors="coerce")
    non_empty_raw = price_raw.notna() & (price_raw.astype(str).str.strip() != "")
    info["price_non_empty_unparseable"] = int((non_empty_raw & price_num.isna()).sum())
    removed["price NULL or unparseable"] = int(price_num.isna().sum())
    removed["price <= 0"] = int((price_num <= 0).sum())

    # Chỉ giữ các dòng có giá bán dương hợp lệ.
    df["price"] = price_num
    df = df[df["price"] > 0].copy()

    # ── Bước 3: Lọc outlier theo ngưỡng vật lý `NUMERIC_BOUNDS` ───────────────
    # Loại area ngoài [15, 500] m² và số phòng ngoài [1, 10]; GIỮ NGUYÊN NULL ở số phòng
    # để mỗi model tự impute trên tập Train (tránh rò rỉ dữ liệu từ Test).
    for col in NUMERIC_BOUNDS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    viol: dict[str, int] = {}
    keep_mask = pd.Series(True, index=df.index)
    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        not_null = df[col].notna()
        bad = not_null & (df[col] < lo)
        if hi is not None:
            bad = bad | (not_null & (df[col] > hi))
        viol[col] = int(bad.sum())
        keep_mask &= ~bad
    info["numeric_violations"] = viol

    n_before = len(df)
    df = df[keep_mask].copy()
    removed["numeric bounds"] = n_before - len(df)

    # ── Bước 4: Lọc đơn giá hợp lý `price / area / 1e6` ∈ [5, 1000] tr/m² ─────
    # Chạy TRƯỚC bước dedup: nếu cùng 1 căn hộ có tin cũ đúng giá và tin mới nhập sai số 0,
    # lọc đơn giá trước giúp loại tin sai và bảo toàn được tin cũ hợp lệ.
    lo_ppm2, hi_ppm2 = PRICE_PER_M2_BOUNDS
    ppm2 = df["price"] / df["area"] / 1e6
    n_before = len(df)
    df = df[ppm2.between(lo_ppm2, hi_ppm2, inclusive="both")].copy()
    removed[f"price/m2 outside [{lo_ppm2}, {hi_ppm2}]"] = n_before - len(df)

    # ── Bước 5: Chuẩn hóa `house_direction` về 10 nhãn chuẩn (không xóa dòng) ─
    # Chạy TRƯỚC dedup để các biến thể như 'Tây - Nam' và 'Tây Nam' gom về chung 1 khóa.
    df["house_direction"] = _map_unique(df["house_direction"], normalize_direction).fillna(UNKNOWN_DIRECTION)

    # ── Bước 6: Khử trùng lặp theo 8 thuộc tính căn hộ (không phân biệt hoa/thường)
    # Giữ tin đăng mới nhất theo chuỗi ISO-8601 `published_at` (NULL xếp cuối), hòa thì lấy `price` cao hơn.
    n_before = len(df)
    key_df = _dup_key_frame(df)
    # Thống kê số nhóm bị đăng trùng và số nhóm có xung đột giá giữa các tin trùng.
    grp_sizes = key_df.groupby(DUP_KEY, dropna=False, sort=False).size()
    dup_groups = int((grp_sizes > 1).sum())
    price_nunique = (
        key_df.assign(_price=df["price"])
        .groupby(DUP_KEY, dropna=False, sort=False)["_price"]
        .nunique()
    )
    info["key_duplicate_groups"] = dup_groups
    info["key_conflict_groups"] = int(((grp_sizes > 1) & (price_nunique > 1)).sum())

    # Sắp xếp ổn định (`mergesort`) để bản ghi mới nhất/giá cao nhất đứng đầu mỗi nhóm trùng.
    pub_str = df["published_at"].astype("object").where(df["published_at"].notna(), None)
    df["_pub_sort"] = pub_str
    df = df.sort_values(
        by=["_pub_sort", "price"],
        ascending=[False, False],
        na_position="last",
        kind="mergesort",
    )
    # Giữ lại đúng dòng đầu tiên (`keep="first"`) của mỗi khóa căn hộ rồi bỏ cột sắp xếp tạm.
    key_sorted = _dup_key_frame(df)
    df = df.loc[~key_sorted.duplicated(keep="first")].drop(columns=["_pub_sort"]).copy()
    removed["duplicate key (keep newest)"] = n_before - len(df)

    # ── Bước 7: Kiểm tra số nguyên, ép kiểu `Int64` & tạo target `price_billion`
    # Dùng nullable `Int64` để khi ghi CSV hiển thị số nguyên gọn (`2` thay vì `2.0`) và vẫn giữ ô trống cho NaN.
    for col in INTEGER_COUNT_COLUMNS:
        non_null = df[col].dropna()
        if (non_null != np.floor(non_null)).any():
            bad_n = int((non_null != np.floor(non_null)).sum())
            raise AssertionError(f"[check failed] {bad_n} non-integer values in count field {col}")
        df[col] = df[col].astype("Int64")

    # Tạo biến mục tiêu theo đơn vị tỷ VND và sắp lại đúng thứ tự `FINAL_COLUMNS`.
    df["price_billion"] = df["price"] / 1e9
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
    """Bộ kiểm định nhất quán đầu ra — nâng AssertionError ngay nếu bất kỳ điều kiện nào sai."""
    # 1. Đối soát số dòng: tổng ban đầu trừ các bước loại bỏ phải khớp chính xác số dòng đầu ra.
    expected_rows = raw_rows - sum(removed.values())
    if expected_rows != len(df):
        raise AssertionError(
            f"[check failed] row count mismatch: raw {raw_rows} - removed {sum(removed.values())} "
            f"= {expected_rows}, final {len(df)}"
        )

    # 2. Kiểm tra đúng danh sách và thứ tự 11 cột đầu ra.
    if list(df.columns) != FINAL_COLUMNS:
        raise AssertionError(f"[check failed] columns differ: got {list(df.columns)}, expected {FINAL_COLUMNS}")

    # 3. Kiểm tra giá dương và khớp tuyệt đối giữa `price_billion` với `price / 1e9`.
    if df["price"].isna().any() or (df["price"] <= 0).any():
        raise AssertionError("[check failed] price contains NULL or <= 0")
    if len(df) > 0:
        max_diff = float((df["price_billion"] - df["price"] / 1e9).abs().max())
        if max_diff > 1e-9:
            raise AssertionError(f"[check failed] price_billion != price / 1e9 (max diff {max_diff})")

    # 4. Kiểm tra ngưỡng vật lý `NUMERIC_BOUNDS` và tính nguyên ở cột đếm phòng.
    for col, (lo, hi) in NUMERIC_BOUNDS.items():
        s = df[col].dropna()
        bad = (s < lo) | ((s > hi) if hi is not None else False)
        if bad.any():
            raise AssertionError(f"[check failed] {int(bad.sum())} rows of {col} outside [{lo}, {hi}]")
    for col in INTEGER_COUNT_COLUMNS:
        s = df[col].dropna().astype(float)
        if (s != np.floor(s)).any():
            raise AssertionError(f"[check failed] non-integer values in {col}")

    # 5. Kiểm tra hướng nhà không có NULL và thuộc đúng 10 nhãn chuẩn.
    allowed = set(CANONICAL_DIRECTIONS)
    if df["house_direction"].isna().any() or not set(df["house_direction"].unique()).issubset(allowed):
        raise AssertionError("[check failed] house_direction contains values outside canonical set")

    # 6. Kiểm tra không còn dòng trùng lặp trên khóa 8 thuộc tính (không phân biệt hoa/thường).
    if _dup_key_frame(df).duplicated().any():
        raise AssertionError("[check failed] duplicate groups remain on 8-attribute key")

    # 7. Kiểm tra không còn ký tự điều khiển ẩn trong các cột text.
    for col in TEXT_FIELDS:
        if df[col].map(lambda v: bool(CONTROL_RE.search(v)) if isinstance(v, str) else False).any():
            raise AssertionError(f"[check failed] control characters remain in {col}")

    # 8. Kiểm tra mọi dòng đều nằm trong khoảng đơn giá hợp lệ `PRICE_PER_M2_BOUNDS`.
    lo_ppm2, hi_ppm2 = PRICE_PER_M2_BOUNDS
    if len(df) > 0:
        ppm2 = df["price"] / df["area"] / 1e6
        if (~ppm2.between(lo_ppm2, hi_ppm2, inclusive="both")).any():
            raise AssertionError(f"[check failed] rows outside price/m2 bounds [{lo_ppm2}, {hi_ppm2}]")


def run_preprocess(raw_csv: Path, out_csv: Path, log=print) -> dict:
    """Đọc file RAW CSV, chạy làm sạch + kiểm định và ghi ra file CLEAN CSV."""
    raw_csv = Path(raw_csv).resolve()
    out_csv = Path(out_csv).resolve()
    if not raw_csv.exists():
        raise FileNotFoundError(f"raw csv not found: {raw_csv}")

    t0 = time.time()
    log(f"reading raw csv {raw_csv} (only {len(RAW_USECOLS)} columns via usecols) ...")
    # Chỉ nạp 10 cột cần thiết (`usecols`) để bỏ qua `name`/`description`, 4 cột rỗng và 2 cột hằng số ngay khi đọc.
    # Ép cột text/price/published_at sang object để không mất giá trị rác hay tự đổi format ngày.
    str_cols = {c: "object" for c in TEXT_FIELDS + ["house_direction", "price", "published_at"]}
    raw_df = pd.read_csv(raw_csv, usecols=RAW_USECOLS, dtype=str_cols, low_memory=False)
    log(f"raw rows: {len(raw_df):,}")

    # Làm sạch 7 bước và chạy toàn bộ bộ kiểm định trước khi ghi ra đĩa.
    clean_df, report = clean_dataframe(raw_df, log=log)
    validate_clean(clean_df, report["raw_rows"], report["removed"])
    log(f"all consistency checks passed on {report['final_rows']:,} rows")

    # Ghi duy nhất file CSV sạch (không ghi thêm file Parquet).
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_csv, index=False)
    elapsed = time.time() - t0
    log(f"wrote {out_csv} ({out_csv.stat().st_size / 1e6:.1f} MB) in {elapsed:.1f}s")
    log(f"final rows: {report['final_rows']:,}")
    return {**report, "raw_csv": str(raw_csv), "out_csv": str(out_csv)}


def main() -> None:
    # Hỗ trợ in tiếng Việt không lỗi cp1252 trên terminal Windows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # 1. Phân tích tham số dòng lệnh.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-csv",
        type=Path,
        default=None,
        help="Đường dẫn trực tiếp tới file raw CSV (mặc định: <raw-dir>/<name>_raw.csv).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Thư mục xuất file clean CSV (mặc định: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_NAME,
        help=f"Tên gốc file raw/clean CSV (mặc định: {DEFAULT_NAME}).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Thư mục chứa file raw CSV (mặc định: {DEFAULT_RAW_DIR}).",
    )
    args = parser.parse_args()

    # 2. Xác định đường dẫn file raw CSV và báo lỗi rõ ràng nếu chưa tải.
    raw_csv = (
        args.raw_csv.resolve()
        if args.raw_csv is not None
        else raw_csv_path_for(args.raw_dir, args.name)
    )
    if not raw_csv.exists():
        parser.error(
            f"raw csv not found: {raw_csv}\n"
            f"download it first: python data/download_raw.py --name {args.name}"
        )

    # 3. Tự kiểm tra bộ chuẩn hóa hướng nhà trước khi xử lý dữ liệu thật.
    self_test()
    print("direction normalization self-test: OK")

    # 4. Chạy pipeline làm sạch RAW CSV -> CLEAN CSV.
    out_csv = Path(args.out_dir).resolve() / f"{args.name}.csv"
    run_preprocess(raw_csv, out_csv)


if __name__ == "__main__":
    main()
