"""CLI for the Hanoi apartment preprocessing (logic lives in src/preprocess/).

Full run (all 10 shards):
    python scripts/preprocess_full.py

Smoke test on a small subset:
    python scripts/preprocess_full.py --shard 0 --limit 20000 \
        --out-dir data/processed/_smoke --name sample_clean
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess import pipeline  # noqa: E402
from src.preprocess.config import DEFAULT_NAME, DEFAULT_OUT_DIR, DEFAULT_TEMP_DIR, N_SHARDS  # noqa: E402
from src.preprocess.direction import self_test  # noqa: E402


def configure_hf_auth(con: duckdb.DuckDBPyConnection) -> None:
    """Send HF_TOKEN to huggingface.co with DuckDB's in-memory HTTP secret.

    The token is never printed or written to disk.
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        print(
            "warning: HF_TOKEN is not set; anonymous requests may hit HTTP 429. "
            "Set HF_TOKEN to use an authenticated quota."
        )
        return
    escaped = token.replace("'", "''")
    con.execute(
        "CREATE OR REPLACE SECRET hf_auth (TYPE HTTP, "
        f"EXTRA_HTTP_HEADERS MAP {{'Authorization': 'Bearer {escaped}'}}, "
        "SCOPE 'https://huggingface.co/')"
    )
    print("HF_TOKEN: sent to huggingface.co via DuckDB HTTP secret")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=None,
                        help=f"Read only this shard index (0-{N_SHARDS - 1}). Default: all shards.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Read only the first N rows (for smoke tests).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help=f"Output directory (default: {DEFAULT_OUT_DIR}).")
    parser.add_argument("--name", default=DEFAULT_NAME,
                        help=f"Output filename stem (default: {DEFAULT_NAME}).")
    parser.add_argument("--memory-limit", default="3GB", help="DuckDB memory limit (default: 3GB).")
    parser.add_argument("--threads", type=int, default=4, help="DuckDB worker threads (default: 4).")
    parser.add_argument("--temp-dir", type=Path, default=DEFAULT_TEMP_DIR,
                        help=f"DuckDB temp/spill directory (default: {DEFAULT_TEMP_DIR}).")
    args = parser.parse_args()

    if args.shard is not None and not 0 <= args.shard < N_SHARDS:
        parser.error(f"--shard must be between 0 and {N_SHARDS - 1}")

    self_test()
    print("direction normalization self-test: OK")

    temp_dir = args.temp_dir.resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={
        "memory_limit": args.memory_limit,
        "temp_directory": str(temp_dir),
        "preserve_insertion_order": False,
        "threads": args.threads,
        "max_temp_directory_size": "50GB",
    })
    con.execute("INSTALL httpfs; LOAD httpfs;")
    configure_hf_auth(con)
    print(f"duckdb: memory_limit={args.memory_limit} threads={args.threads} temp_dir={temp_dir}")

    pipeline.run(con, shard=args.shard, limit=args.limit, out_dir=args.out_dir,
                 name=args.name, temp_dir=temp_dir)


if __name__ == "__main__":
    main()
