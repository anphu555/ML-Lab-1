"""Clean the cached raw parquet into the processed table (offline).

Download the raw rows first with scripts/download_raw.py. This step never
touches the network.

Full clean:
    python scripts/preprocess_full.py

Small subset (download it first with the same --name):
    python scripts/download_raw.py --shard 0 --limit 20000 --name sample_clean
    python scripts/preprocess_full.py --name sample_clean --out-dir data/processed/_smoke
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess import pipeline  # noqa: E402
from src.preprocess.config import (  # noqa: E402
    DEFAULT_NAME,
    DEFAULT_OUT_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_TEMP_DIR,
)
from src.preprocess.direction import self_test  # noqa: E402
from src.preprocess.duck import connect  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help=f"Output directory (default: {DEFAULT_OUT_DIR}).")
    parser.add_argument("--name", default=DEFAULT_NAME,
                        help=f"Filename stem, shared with the raw cache (default: {DEFAULT_NAME}).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
                        help=f"Where the raw parquet is cached (default: {DEFAULT_RAW_DIR}).")
    parser.add_argument("--memory-limit", default="3GB", help="DuckDB memory limit (default: 3GB).")
    parser.add_argument("--threads", type=int, default=4, help="DuckDB worker threads (default: 4).")
    parser.add_argument("--temp-dir", type=Path, default=DEFAULT_TEMP_DIR,
                        help=f"DuckDB spill directory (default: {DEFAULT_TEMP_DIR}).")
    args = parser.parse_args()

    raw_path = pipeline.raw_path_for(args.raw_dir, args.name)
    if not raw_path.exists():
        parser.error(
            f"raw parquet not found: {raw_path}\n"
            f"download it first: python scripts/download_raw.py --name {args.name}"
        )

    self_test()
    print("direction normalization self-test: OK")

    temp_dir = args.temp_dir.resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = connect(memory_limit=args.memory_limit, threads=args.threads,
                  temp_dir=temp_dir, load_httpfs=False)
    print(f"duckdb: memory_limit={args.memory_limit} threads={args.threads} temp_dir={temp_dir}")

    pipeline.run(
        con,
        out_dir=args.out_dir,
        name=args.name,
        raw_dir=args.raw_dir,
        reuse_raw=True,
        refresh_raw=False,
        temp_dir=temp_dir,
    )


if __name__ == "__main__":
    main()
