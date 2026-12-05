"""Hằng số và hàm chuẩn hóa dùng chung cho thư mục `data/` (thuần Python, không phụ thuộc DuckDB).

Là nguồn cấu hình duy nhất (Single Source of Truth) cho:
- Đường dẫn mặc định và thông tin tải tập dữ liệu Hugging Face.
- Ngưỡng lọc outlier theo kết quả EDA (`eda/eda.ipynb`).
- Hàm chuẩn hóa văn bản (`normalize_text`) và hướng nhà (`normalize_direction`).
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

# ── Đường dẫn & nguồn dữ liệu ─────────────────────────────────────────────────
# Thư mục gốc của project (đi lên 1 cấp từ `data/utils.py`).
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "dataset" / "raw"           # Chứa file CSV thô tải từ Hugging Face
DEFAULT_OUT_DIR = ROOT / "dataset" / "processed"     # Chứa file CSV sạch sau tiền xử lý
DEFAULT_TEMP_DIR = ROOT / "dataset" / ".duckdb_tmp"  # Thư mục tạm để DuckDB spill đĩa khi tải
DEFAULT_NAME = "vietnam_real_estates_clean"

# Dataset gốc trên Hugging Face được chia thành 10 file Parquet (shard 0..9).
N_SHARDS = 10
URL_TEMPLATE = (
    "https://huggingface.co/api/datasets/tinixai/vietnam-real-estates/"
    "parquet/default/train/{i}.parquet"
)
# Phạm vi bài toán: chỉ lấy tin rao bán căn hộ chung cư tại Hà Nội.
SCOPE_PROVINCE = "Hà Nội"
SCOPE_PROPERTY_TYPE = "Căn hộ chung cư"

# ── Danh sách cột & ngưỡng làm sạch (rút ra từ EDA) ───────────────────────────
# Các cột text cần chuẩn hóa Unicode NFC, khoảng trắng và xóa ký tự ẩn
# (bỏ `name`/`description` là text quảng cáo và bỏ 2 cột hằng số `property_type_name`/`province_name`).
TEXT_FIELDS = [
    "district_name",
    "ward_name",
    "street_name",
    "project_name",
]

# Các cột số/khác đi qua pipeline làm sạch (loại bỏ 4 cột rỗng >99.8%, 2 cột hằng số,
# text quảng cáo name/description và balcony_direction).
SOURCE_OTHER_COLUMNS = [
    "price",
    "area",
    "bedroom_count",
    "bathroom_count",
    "house_direction",
    "published_at",
]

# Chỉ nạp đúng 10 cột này khi đọc raw CSV (bỏ qua `name`, `description`, 4 cột rỗng, 2 cột hằng số ngay lúc đọc).
RAW_USECOLS = TEXT_FIELDS + SOURCE_OTHER_COLUMNS

# Ngưỡng vật lý cho căn hộ chung cư Hà Nội: (cận_dưới, cận_trên), bao gồm hai đầu mút.
# - `area`: [15, 500] m² — chặn diện tích lỗi siêu nhỏ (3–4 m²) và tin bán sỉ nguyên tòa (>500 m²).
# - `bedroom_count` / `bathroom_count`: [1, 10] — chặn số phòng <= 0 và lỗi nhập tới 42 PN / 30 WC.
# - Giá trị NULL ở số phòng được GIỮ NGUYÊN để từng model tự impute trên tập Train (chống Data Leakage).
NUMERIC_BOUNDS: dict[str, tuple[float, float | None]] = {
    "area": (15, 500),
    "bedroom_count": (1, 10),
    "bathroom_count": (1, 10),
}

# Các cột đếm số nguyên (lưu dạng float trong CSV gốc do có NaN, sẽ ép về nullable `Int64`).
INTEGER_COUNT_COLUMNS = ["bedroom_count", "bathroom_count"]

# Ngưỡng đơn giá hợp lý (triệu VND / m²), bao gồm hai đầu mút.
# Loại tin nhập thiếu/thừa số 0 (< 5 tr/m² hoặc > 1,000 tr/m²).
PRICE_PER_M2_BOUNDS: tuple[float, float] = (5, 1000)

# Khóa 8 thuộc tính cấu trúc căn hộ để khử trùng lặp (cố tình KHÔNG gồm `price` và `published_at`;
# không cần `property_type_name` và `province_name` vì đã lọc đồng nhất Hà Nội / Chung cư ở bước tải).
DUP_KEY = [
    "district_name",
    "ward_name",
    "street_name",
    "project_name",
    "area",
    "bedroom_count",
    "bathroom_count",
    "house_direction",
]

# Thứ tự 10 cột nguồn giữ lại ở file sạch đầu ra (đã loại 2 cột hằng số `property_type_name`, `province_name`).
OUTPUT_COLUMNS = [
    "district_name",
    "ward_name",
    "street_name",
    "project_name",
    "area",
    "bedroom_count",
    "bathroom_count",
    "price",
    "house_direction",
    "published_at",
]
# Bổ sung biến mục tiêu `price_billion = price / 1e9` (đơn vị: tỷ VND) ở cột cuối (tổng 11 cột).
FINAL_COLUMNS = OUTPUT_COLUMNS + ["price_billion"]

# ── Biểu thức chuẩn hóa văn bản ───────────────────────────────────────────────
# Ký tự vô hình (Zero-Width Space/Joiner, Word Joiner, BOM) thường lẫn trong tin rao copy/paste.
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
# Ký tự điều khiển ASCII (trừ tab \t, xuống dòng \n, \r) — không được phép còn lại sau làm sạch.
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Gom nhiều khoảng trắng liên tiếp (space, tab, newline) thành 1 dấu cách.
WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value) -> str | None:
    """Chuẩn hóa chuỗi text: NFC, NBSP -> space, bỏ zero-width/BOM, gộp khoảng trắng, rỗng -> None.

    Giữ nguyên chữ hoa/thường gốc, emoji, placeholder ([NUMBER]) và URL.
    """
    # Bảo vệ an toàn với None và mọi kiểu NaN của pandas/numpy.
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    # Đưa dấu tiếng Việt về chuẩn dựng sẵn NFC (tránh cùng 1 từ nhưng khác mã Unicode NFD/NFC).
    s = unicodedata.normalize("NFC", str(value))
    # Đổi non-breaking space (\u00a0) thành khoảng trắng thường.
    s = s.replace("\u00a0", " ")
    # Xóa toàn bộ ký tự độ rộng bằng 0 / BOM.
    s = ZERO_WIDTH_RE.sub("", s)
    # Gộp nhiều khoảng trắng liên tiếp thành 1 khoảng trắng và cắt 2 đầu.
    s = WHITESPACE_RE.sub(" ", s).strip()
    # Chuỗi chỉ toàn khoảng trắng sau khi cắt sẽ quy về None (missing).
    return s or None


# ── Chuẩn hóa hướng nhà tiếng Việt ────────────────────────────────────────────
UNKNOWN_DIRECTION = "Không rõ"
OTHER_DIRECTION = "Khác"

# 10 nhãn hướng hợp lệ duy nhất sau chuẩn hóa (8 hướng la bàn + Không rõ + Khác).
CANONICAL_DIRECTIONS = [
    "Đông", "Tây", "Nam", "Bắc",
    "Đông Bắc", "Đông Nam", "Tây Bắc", "Tây Nam",
    UNKNOWN_DIRECTION, OTHER_DIRECTION,
]

# Bộ test case chuẩn để tự kiểm tra nhanh (self_test) trước khi chạy preprocess.
DIRECTION_CASES = {
    "Đông - Bắc": "Đông Bắc",
    "Bắc Đông": "Đông Bắc",
    "Đông, Nam": "Đông Nam",
    "Nam, Tây": "Tây Nam",
    "Tây - Nam": "Tây Nam",
    "Đông": "Đông",
    "Nam": "Nam",
    "Đông, Tây": UNKNOWN_DIRECTION,
    "Nam, Bắc": UNKNOWN_DIRECTION,
    "Đông Nam, Tây Bắc": UNKNOWN_DIRECTION,
    "Đông, Đông Nam, Nam, Bắc": UNKNOWN_DIRECTION,
    "Tây, Tây Nam": "Tây Nam",
    None: UNKNOWN_DIRECTION,
    "   ": UNKNOWN_DIRECTION,
    "Khác": OTHER_DIRECTION,
}


def normalize_direction(value) -> str:
    """Chuẩn hóa chuỗi hướng nhà tiếng Việt về 1 trong 10 nhãn chuẩn.

    - Rỗng / NULL hoặc mâu thuẫn (vừa Đông vừa Tây, hoặc vừa Nam vừa Bắc) -> 'Không rõ'.
    - Từ không thuộc 4 hướng chính -> 'Khác'.
    - Thứ tự chuẩn: Đông/Tây đứng trước Nam/Bắc (vd. 'Bắc Đông' -> 'Đông Bắc').
    """
    # Giá trị thiếu/rỗng đều gán về 'Không rõ' (không xóa dòng).
    if value is None:
        return UNKNOWN_DIRECTION
    try:
        if pd.isna(value):
            return UNKNOWN_DIRECTION
    except (TypeError, ValueError):
        pass

    # Chuẩn hóa NFC, thay các dấu phân cách (- , / ; – —) thành dấu cách để tách token.
    s = unicodedata.normalize("NFC", str(value))
    s = s.replace("\u00a0", " ")
    s = re.sub(r"[-,/;–—]", " ", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    if not s:
        return UNKNOWN_DIRECTION

    # Nếu chứa bất kỳ từ nào ngoài 4 hướng gốc (vd. 'Phòng khách', 'Khác') -> 'Khác'.
    tokens = s.split(" ")
    valid = {"Đông", "Tây", "Nam", "Bắc"}
    if any(token not in valid for token in tokens):
        return OTHER_DIRECTION

    # Kiểm tra các cặp hướng đối nghịch nhau -> không xác định được -> 'Không rõ'.
    has_east = "Đông" in tokens
    has_west = "Tây" in tokens
    has_south = "Nam" in tokens
    has_north = "Bắc" in tokens

    if (has_east and has_west) or (has_south and has_north):
        return UNKNOWN_DIRECTION

    # Ghép hướng theo chuẩn tiếng Việt: trục ngang (Đông/Tây) trước, trục dọc (Nam/Bắc) sau.
    horizontal = "Đông" if has_east else ("Tây" if has_west else None)
    vertical = "Nam" if has_south else ("Bắc" if has_north else None)
    if horizontal and vertical:
        return f"{horizontal} {vertical}"
    return horizontal or vertical


def self_test() -> None:
    """Kiểm tra nhanh toàn bộ test case chuẩn hóa hướng nhà trước khi xử lý dữ liệu thật."""
    for raw, expected in DIRECTION_CASES.items():
        got = normalize_direction(raw)
        if got != expected:
            raise AssertionError(
                f"normalize_direction({raw!r}) = {got!r}, expected {expected!r}"
            )


def raw_csv_path_for(raw_dir: Path, name: str) -> Path:
    """Trả về đường dẫn chuẩn `<raw_dir>/<name>_raw.csv` cho file dữ liệu thô."""
    return Path(raw_dir).resolve() / f"{name}_raw.csv"
