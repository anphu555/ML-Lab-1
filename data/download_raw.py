"""Download the scoped Hanoi apartment rows to dataset/raw/<name>_raw.parquet
and extract dataset/raw/<name>_raw.csv.

This is the network step only. Cleaning is done by data/preprocess_full.py.

First download (no existing cache):
    python data/download_raw.py

Replace an existing cache (required; a bare run never overwrites):
    python data/download_raw.py --force

Small subset for a smoke test:
    python data/download_raw.py --shard 0 --limit 20000 --name sample_clean
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.preprocess import pipeline  # noqa: E402
from data.preprocess.config import (  # noqa: E402
    DEFAULT_NAME,
    DEFAULT_RAW_DIR,
    DEFAULT_TEMP_DIR,
    N_SHARDS,
)
from data.preprocess.duck import configure_hf_auth, connect  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=None,
                        help=f"Read only this shard index (0-{N_SHARDS - 1}). Default: all shards.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Read only the first N rows (for smoke tests).")
    parser.add_argument("--name", default=DEFAULT_NAME,
                        help=f"Raw filename stem (default: {DEFAULT_NAME}).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
                        help=f"Where the raw parquet and csv are stored (default: {DEFAULT_RAW_DIR}).")
    parser.add_argument("--force", action="store_true",
                        help="Replace the raw parquet and csv if they already exist.")
    parser.add_argument("--memory-limit", default="3GB", help="DuckDB memory limit (default: 3GB).")
    parser.add_argument("--threads", type=int, default=4, help="DuckDB worker threads (default: 4).")
    parser.add_argument("--temp-dir", type=Path, default=DEFAULT_TEMP_DIR,
                        help=f"DuckDB spill directory (default: {DEFAULT_TEMP_DIR}).")
    args = parser.parse_args()

    if args.shard is not None and not 0 <= args.shard < N_SHARDS:
        parser.error(f"--shard must be between 0 and {N_SHARDS - 1}")

    con = connect(memory_limit=args.memory_limit, threads=args.threads,
                  temp_dir=args.temp_dir, load_httpfs=True)
    configure_hf_auth(con)
    print(f"duckdb: memory_limit={args.memory_limit} threads={args.threads} "
          f"temp_dir={args.temp_dir}")

    result = pipeline.download_raw(
        con,
        shard=args.shard,
        limit=args.limit,
        name=args.name,
        raw_dir=args.raw_dir,
        force=args.force,
    )
    print(f"raw rows: {result['raw_rows']:,} -> {result['raw_path']}")
    print(f"raw csv:  {result['raw_csv_path']}")


if __name__ == "__main__":
    main()
