"""Tải tập dữ liệu thô chung cư Hà Nội từ Hugging Face và xuất thẳng ra RAW CSV.

Đây là file DUY NHẤT trong project sử dụng DuckDB (`httpfs`) để đọc trực tiếp
10 shard Parquet từ xa trên Hugging Face, lọc đúng phạm vi (`province_name = 'Hà Nội'`,
`property_type_name = 'Căn hộ chung cư'`) và ghi thẳng ra `dataset/raw/<name>_raw.csv`
(không lưu thêm file `*_raw.parquet` trung gian).

Bước làm sạch offline được thực hiện bằng thuần pandas tại `data/preprocess.py`.

Cách chạy:
  Tải lần đầu (chưa có file raw CSV):
      python data/download_raw.py

  Ghi đè file raw CSV đã có (bắt buộc truyền --force):
      python data/download_raw.py --force

  Tải mẫu nhỏ để kiểm thử:
      python data/download_raw.py --shard 0 --limit 20000 --name sample_clean
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import duckdb

# Thêm thư mục gốc project vào sys.path để chạy trực tiếp được bằng `python data/download_raw.py`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.utils import (  # noqa: E402
    DEFAULT_NAME,
    DEFAULT_RAW_DIR,
    DEFAULT_TEMP_DIR,
    N_SHARDS,
    SCOPE_PROPERTY_TYPE,
    SCOPE_PROVINCE,
    URL_TEMPLATE,
    raw_csv_path_for,
)

# Regex DuckDB (cú pháp RE2) bắt các ký tự ẩn zero-width / BOM để lọc phạm vi không bị sót dòng.
_ZERO_WIDTH_SQL = r"[\x{200b}\x{200c}\x{200d}\x{2060}\x{feff}]"


def _norm_sql(col: str) -> str:
    """Sinh biểu thức SQL chuẩn hóa chuỗi (NFC + NBSP + xóa zero-width + gộp khoảng trắng)."""
    return (
        f"NULLIF(trim(regexp_replace(regexp_replace(replace(nfc_normalize({col}), chr(160), ' '), "
        f"'{_ZERO_WIDTH_SQL}', '', 'g'), '\\s+', ' ', 'g')), '')"
    )


def connect_duckdb(memory_limit: str, threads: int, temp_dir: Path) -> duckdb.DuckDBPyConnection:
    """Mở kết nối DuckDB có bật `httpfs` để truy vấn trực tiếp file Parquet qua HTTPS."""
    temp_dir = Path(temp_dir).resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={
        "memory_limit": memory_limit,          # Giới hạn RAM tối đa tránh OOM trên máy cấu hình thấp
        "temp_directory": str(temp_dir),       # Ghi tạm ra đĩa (spill) nếu bộ nhớ vượt ngưỡng
        "preserve_insertion_order": False,     # Không giữ thứ tự gốc để giảm RAM khi streaming
        "threads": threads,                    # Số luồng xử lý song song
        "max_temp_directory_size": "50GB",
    })
    # Cài và nạp extension httpfs để đọc URL https://huggingface.co/...
    con.execute("INSTALL httpfs; LOAD httpfs;")
    return con


def configure_hf_auth(con: duckdb.DuckDBPyConnection, log=print) -> bool:
    """Gửi HF_TOKEN tới huggingface.co qua HTTP secret trong bộ nhớ (không in hay lưu ra đĩa)."""
    token = os.getenv("HF_TOKEN")
    if not token:
        # Không có token vẫn tải được nhưng dễ gặp giới hạn HTTP 429 khi chạy nhiều lần.
        log(
            "warning: HF_TOKEN is not set; anonymous requests may hit HTTP 429. "
            "Set HF_TOKEN to use an authenticated quota."
        )
        return False
    # Escape dấu nháy đơn trước khi nhúng vào câu SQL tạo secret tạm trong RAM.
    escaped = token.replace("'", "''")
    con.execute(
        "CREATE OR REPLACE SECRET hf_auth (TYPE HTTP, "
        f"EXTRA_HTTP_HEADERS MAP {{'Authorization': 'Bearer {escaped}'}}, "
        "SCOPE 'https://huggingface.co/')"
    )
    log("HF_TOKEN: sent to huggingface.co via DuckDB HTTP secret")
    return True


def download_raw_csv(
    con: duckdb.DuckDBPyConnection,
    *,
    shard: int | None = None,
    limit: int | None = None,
    name: str = DEFAULT_NAME,
    raw_dir: Path = DEFAULT_RAW_DIR,
    force: bool = False,
    log=print,
) -> dict:
    """Truy vấn remote Parquet trên Hugging Face và xuất thẳng ra `<raw_dir>/<name>_raw.csv`."""
    raw_dir = Path(raw_dir).resolve()
    csv_path = raw_csv_path_for(raw_dir, name)

    # Tránh tải lại tốn băng thông nếu file raw CSV đã tồn tại (trừ khi truyền --force).
    if csv_path.exists() and not force:
        n_rows = int(
            con.execute(
                f"SELECT count(*) FROM read_csv('{csv_path.as_posix()}', header=true, auto_detect=true)"
            ).fetchone()[0]
        )
        log(f"raw csv already exists: {csv_path} ({n_rows:,} rows); use --force to replace")
        return {"raw_csv_path": str(csv_path), "raw_rows": n_rows, "downloaded": False}

    # Ghép danh sách URL các shard cần tải (1 shard cụ thể hoặc toàn bộ 10 shard).
    indices = [shard] if shard is not None else range(N_SHARDS)
    urls = ", ".join(f"'{URL_TEMPLATE.format(i=i)}'" for i in indices)
    # union_by_name=true giúp tự khớp cột ngay cả khi các shard khác nhau thứ tự cột.
    source = f"read_parquet([{urls}], union_by_name = true)"
    if limit is not None:
        # Áp dụng LIMIT trước khi lọc phạm vi để smoke test kết thúc nhanh.
        source = f"(SELECT * FROM {source} LIMIT {limit})"

    # Lọc đúng phạm vi bài toán ngay trên luồng đọc để chỉ lưu các dòng chung cư Hà Nội.
    scoped = (
        f"(SELECT * FROM {source} WHERE "
        f"{_norm_sql('province_name')} = '{SCOPE_PROVINCE}' AND "
        f"{_norm_sql('property_type_name')} = '{SCOPE_PROPERTY_TYPE}')"
    )

    # Xuất thẳng kết quả lọc ra file CSV thô (không lưu file raw Parquet trung gian).
    raw_dir.mkdir(parents=True, exist_ok=True)
    log(f"downloading scoped Hanoi apartment listings to {csv_path} ...")
    con.execute(
        f"COPY (SELECT * FROM {scoped}) TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')"
    )

    # Đếm lại số dòng đã ghi ra file CSV để báo cáo.
    n_rows = int(
        con.execute(
            f"SELECT count(*) FROM read_csv('{csv_path.as_posix()}', header=true, auto_detect=true)"
        ).fetchone()[0]
    )
    return {"raw_csv_path": str(csv_path), "raw_rows": n_rows, "downloaded": True}


def main() -> None:
    # Đảm bảo in tiếng Việt không bị lỗi encoding cp1252 trên terminal Windows.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # 1. Phân tích tham số dòng lệnh.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=None,
                        help=f"Chỉ đọc shard index (0-{N_SHARDS - 1}). Mặc định: tất cả.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Chỉ đọc N dòng đầu trước khi lọc phạm vi (dùng cho smoke test).")
    parser.add_argument("--name", default=DEFAULT_NAME,
                        help=f"Tên gốc file raw CSV (mặc định: {DEFAULT_NAME}).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
                        help=f"Thư mục lưu file raw CSV (mặc định: {DEFAULT_RAW_DIR}).")
    parser.add_argument("--force", action="store_true",
                        help="Ghi đè file raw CSV nếu đã tồn tại.")
    parser.add_argument("--memory-limit", default="3GB", help="Giới hạn RAM DuckDB (mặc định: 3GB).")
    parser.add_argument("--threads", type=int, default=4, help="Số luồng DuckDB (mặc định: 4).")
    parser.add_argument("--temp-dir", type=Path, default=DEFAULT_TEMP_DIR,
                        help=f"Thư mục tạm spill đĩa của DuckDB (mặc định: {DEFAULT_TEMP_DIR}).")
    args = parser.parse_args()

    if args.shard is not None and not 0 <= args.shard < N_SHARDS:
        parser.error(f"--shard must be between 0 and {N_SHARDS - 1}")

    # 2. Mở kết nối DuckDB + gắn HF_TOKEN (nếu có trong biến môi trường).
    con = connect_duckdb(args.memory_limit, args.threads, args.temp_dir)
    configure_hf_auth(con)
    print(f"duckdb: memory_limit={args.memory_limit} threads={args.threads} temp_dir={args.temp_dir}")

    # 3. Tải dữ liệu và xuất thẳng ra file raw CSV.
    result = download_raw_csv(
        con,
        shard=args.shard,
        limit=args.limit,
        name=args.name,
        raw_dir=args.raw_dir,
        force=args.force,
    )
    print(f"raw rows: {result['raw_rows']:,} -> {result['raw_csv_path']}")


if __name__ == "__main__":
    main()
