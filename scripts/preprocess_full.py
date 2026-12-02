"""Preprocess the full Tinix Vietnam real-estate dataset.

Downloads the 10 Parquet shards from Hugging Face, cleans text, price, numeric
outliers, directions and dates, removes exact duplicates, and writes Parquet +
CSV.

Full run:
    python scripts/preprocess_full.py

Smoke test on a small subset:
    python scripts/preprocess_full.py --shard 0 --limit 20000 \
        --out-dir data/processed/_smoke --name sample_clean
"""
from __future__ import annotations

import argparse
import os
import re
import unicodedata
from pathlib import Path

import duckdb
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "data" / "processed"
DEFAULT_TEMP_DIR = ROOT / "data" / ".duckdb_tmp"
DEFAULT_NAME = "vietnam_real_estates_clean"
DEFAULT_REPO_ID = "tinixai/vietnam-real-estates"

N_SHARDS = 10
SHARD_FILENAME = "shard_{i:04d}.parquet"

TEXT_FIELDS = [
    "name",
    "description",
    "property_type_name",
    "province_name",
    "district_name",
    "ward_name",
    "street_name",
    "project_name",
]
DIRECTION_FIELDS = ["house_direction", "balcony_direction"]
NUMERIC_BOUNDS = {
    "area": (1, 100_000),
    "bedroom_count": (0, 20),
    "bathroom_count": (0, 20),
    "floor_count": (1, 100),
    "frontage_width": (0.5, 500),
    "house_depth": (0.5, 500),
    "road_width": (0.5, 200),
}
OUTPUT_COLUMNS = [
    "name",
    "description",
    "property_type_name",
    "province_name",
    "district_name",
    "ward_name",
    "street_name",
    "project_name",
    "area",
    "floor_count",
    "frontage_width",
    "house_depth",
    "road_width",
    "bedroom_count",
    "bathroom_count",
    "price",
    "house_direction",
    "balcony_direction",
    "published_at",
    "published_year",
    "published_month",
    "published_day",
    "published_weekday",
]
DROP = "__DROP__"


def normalize_direction(value) -> str:
    """Normalize a Vietnamese house/balcony direction to a canonical value.

    Returns DROP when the value contains contrasting directions
    (both Đông and Tây, or both Nam and Bắc).
    """
    if value is None:
        return "Không rõ"
    try:
        if pd.isna(value):
            return "Không rõ"
    except (TypeError, ValueError):
        pass

    s = unicodedata.normalize("NFC", str(value))
    s = s.replace("\u00a0", " ")
    s = re.sub(r"[-,/;–—]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return "Không rõ"

    tokens = s.split(" ")
    valid = {"Đông", "Tây", "Nam", "Bắc"}
    if any(token not in valid for token in tokens):
        return "Khác"

    has_east = "Đông" in tokens
    has_west = "Tây" in tokens
    has_south = "Nam" in tokens
    has_north = "Bắc" in tokens

    if (has_east and has_west) or (has_south and has_north):
        return DROP

    horizontal = "Đông" if has_east else ("Tây" if has_west else None)
    vertical = "Nam" if has_south else ("Bắc" if has_north else None)
    if horizontal and vertical:
        return f"{horizontal} {vertical}"
    return horizontal or vertical


def self_test() -> None:
    cases = {
        "Đông - Bắc": "Đông Bắc",
        "Bắc Đông": "Đông Bắc",
        "Đông, Nam": "Đông Nam",
        "Nam, Tây": "Tây Nam",
        "Tây - Nam": "Tây Nam",
        "Đông": "Đông",
        "Nam": "Nam",
        "Đông, Tây": DROP,
        "Nam, Bắc": DROP,
        "Đông Nam, Tây Bắc": DROP,
        "Đông, Đông Nam, Nam, Bắc": DROP,
        "Tây, Tây Nam": "Tây Nam",
        None: "Không rõ",
        "   ": "Không rõ",
        "Khác": "Khác",
    }
    for raw, expected in cases.items():
        got = normalize_direction(raw)
        if got != expected:
            raise AssertionError(
                f"normalize_direction({raw!r}) = {got!r}, expected {expected!r}"
            )


def text_expr(column: str) -> str:
    """SQL expression: NFC, NBSP->space, trim, collapse whitespace, empty->NULL."""
    return (
        f"CASE WHEN {column} IS NULL THEN NULL "
        f"ELSE NULLIF(regexp_replace(trim(replace(nfc_normalize({column}), "
        f"chr(160), ' ')), '\\s+', ' ', 'g'), '') END"
    )


def download_shards(args: argparse.Namespace) -> list[Path]:
    indices = [args.shard] if args.shard is not None else range(N_SHARDS)
    paths = []
    for i in indices:
        filename = SHARD_FILENAME.format(i=i)
        print(f"resolving {args.repo_id}/{filename} ...")
        try:
            path = hf_hub_download(
                repo_id=args.repo_id,
                repo_type="dataset",
                filename=filename,
                revision=args.revision,
                local_files_only=args.local_files_only,
                force_download=args.refresh_cache,
            )
        except Exception as exc:
            message = str(exc)
            if args.local_files_only:
                raise SystemExit(
                    f"{filename} is not cached locally. "
                    "Remove --local-files-only to download it."
                ) from exc
            if "429" in message or "rate limit" in message.lower():
                raise SystemExit(
                    "Hugging Face rate limit (HTTP 429). Wait for the retry "
                    "window, set HF_TOKEN for a higher quota, or rerun with "
                    "--local-files-only if the shards are already cached."
                ) from exc
            raise
        paths.append(Path(path))
        print(f"  {path}")
    return paths


def build_source(paths: list[Path], limit: int | None) -> str:
    quoted = ", ".join(f"'{path.as_posix()}'" for path in paths)
    source = f"read_parquet([{quoted}], union_by_name = true)"
    if limit is not None:
        source = f"(SELECT * FROM {source} LIMIT {limit})"
    return source


def count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def build_direction_map(
    con: duckdb.DuckDBPyConnection, base: str, column: str
) -> pd.DataFrame:
    values = con.execute(f"SELECT DISTINCT {column} FROM {base}").fetchdf()[column]
    rows = [(value, normalize_direction(value)) for value in values.tolist()]
    return pd.DataFrame(rows, columns=["raw", "canon"])


def bounds_sql() -> str:
    return " AND ".join(
        f"({c} IS NULL OR ({c} >= {lo} AND {c} <= {hi}))"
        for c, (lo, hi) in NUMERIC_BOUNDS.items()
    )


def build_stats_sql(base: str) -> str:
    price_ok = (
        "(try_cast(price AS DOUBLE) IS NOT NULL "
        "AND try_cast(price AS DOUBLE) <> 0)"
    )
    bounds = bounds_sql()
    violations = ",\n      ".join(
        f"count(*) FILTER (WHERE {price_ok} AND {c} IS NOT NULL "
        f"AND ({c} < {lo} OR {c} > {hi})) AS viol_{c}"
        for c, (lo, hi) in NUMERIC_BOUNDS.items()
    )
    return f"""
    SELECT
      count(*) FILTER (WHERE {price_ok}) AS price_ok,
      count(*) FILTER (WHERE {price_ok} AND {bounds}) AS numeric_ok,
      {violations},
      count(*) FILTER (
        WHERE {price_ok} AND {bounds} AND hm.canon = '__DROP__'
      ) AS house_drop,
      count(*) FILTER (
        WHERE {price_ok} AND {bounds} AND bm.canon = '__DROP__'
      ) AS balcony_drop,
      count(*) FILTER (
        WHERE {price_ok} AND {bounds}
          AND (hm.canon = '__DROP__' OR bm.canon = '__DROP__')
      ) AS either_drop
    FROM {base} t
    LEFT JOIN house_map hm
      ON t.house_direction IS NOT DISTINCT FROM hm.raw
    LEFT JOIN balcony_map bm
      ON t.balcony_direction IS NOT DISTINCT FROM bm.raw
    """


def build_transform_sql(base: str, dedup: str) -> str:
    text_select = ",\n      ".join(f"{text_expr(c)} AS {c}" for c in TEXT_FIELDS)
    other_columns = [
        "price",
        "area",
        "floor_count",
        "frontage_width",
        "house_depth",
        "road_width",
        "bedroom_count",
        "bathroom_count",
        "house_direction",
        "balcony_direction",
        "published_at",
    ]
    if dedup == "exact":
        dedup_sql = "SELECT DISTINCT * FROM final"
    else:
        hash_columns = ", ".join(OUTPUT_COLUMNS)
        dedup_sql = (
            "SELECT * EXCLUDE (__row_hash) FROM (\n"
            f"      SELECT *, hash(row({hash_columns})) AS __row_hash FROM final\n"
            "    ) QUALIFY row_number() OVER (PARTITION BY __row_hash) = 1"
        )
    return f"""
    WITH base AS (
      SELECT * FROM {base}
    ),
    txt AS (
      SELECT
        {text_select},
        {", ".join(other_columns)}
      FROM base
    ),
    price_ok AS (
      SELECT * EXCLUDE (price), try_cast(price AS DOUBLE) AS price
      FROM txt
      WHERE try_cast(price AS DOUBLE) IS NOT NULL
        AND try_cast(price AS DOUBLE) <> 0
    ),
    numeric_ok AS (
      SELECT * FROM price_ok
      WHERE {bounds_sql()}
    ),
    dir_ok AS (
      SELECT
        t.* EXCLUDE (house_direction, balcony_direction),
        COALESCE(hm.canon, 'Không rõ') AS house_direction,
        COALESCE(bm.canon, 'Không rõ') AS balcony_direction
      FROM numeric_ok t
      LEFT JOIN house_map hm
        ON t.house_direction IS NOT DISTINCT FROM hm.raw
      LEFT JOIN balcony_map bm
        ON t.balcony_direction IS NOT DISTINCT FROM bm.raw
      WHERE COALESCE(hm.canon, 'Không rõ') <> '__DROP__'
        AND COALESCE(bm.canon, 'Không rõ') <> '__DROP__'
    ),
    final AS (
      SELECT
        * EXCLUDE (published_at),
        try_cast(published_at AS TIMESTAMP) AS published_at,
        year(try_cast(published_at AS TIMESTAMP)) AS published_year,
        month(try_cast(published_at AS TIMESTAMP)) AS published_month,
        day(try_cast(published_at AS TIMESTAMP)) AS published_day,
        dayname(try_cast(published_at AS TIMESTAMP)) AS published_weekday
      FROM dir_ok
    )
    {dedup_sql}
    """


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shard",
        type=int,
        default=None,
        help="Read only this shard index (0-9). Default: all shards.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Read only the first N rows (for smoke tests). Default: all rows.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_NAME,
        help=f"Output filename stem (default: {DEFAULT_NAME}).",
    )
    parser.add_argument(
        "--memory-limit",
        default="3GB",
        help="DuckDB memory limit (default: 3GB).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="DuckDB worker threads (default: 4).",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=DEFAULT_TEMP_DIR,
        help=f"DuckDB temp/spill directory (default: {DEFAULT_TEMP_DIR}).",
    )
    parser.add_argument(
        "--dedup",
        choices=["exact", "hash"],
        default="exact",
        help="Deduplication strategy: exact full-row or 64-bit hash (default: exact).",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face dataset repo (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Dataset revision to download (default: main).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use only shards already present in the Hugging Face cache.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Force re-download of the selected shards.",
    )
    args = parser.parse_args()

    if args.local_files_only and args.refresh_cache:
        parser.error("--local-files-only and --refresh-cache cannot be used together")
    if args.shard is not None and not 0 <= args.shard < N_SHARDS:
        parser.error(f"--shard must be between 0 and {N_SHARDS - 1}")

    self_test()
    print("direction normalization self-test: OK")
    if not os.getenv("HF_TOKEN") and not args.local_files_only:
        print(
            "warning: HF_TOKEN is not set. Hugging Face may rate-limit downloads; "
            "set HF_TOKEN or use --local-files-only when shards are cached."
        )

    args.out_dir = args.out_dir.resolve()
    args.temp_dir = args.temp_dir.resolve()
    args.temp_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(
        config={
            "memory_limit": args.memory_limit,
            "temp_directory": str(args.temp_dir),
            "preserve_insertion_order": False,
            "threads": args.threads,
            "max_temp_directory_size": "50GB",
        }
    )
    print(
        f"duckdb: memory_limit={args.memory_limit} threads={args.threads} "
        f"temp_dir={args.temp_dir}"
    )

    paths = download_shards(args)
    base = build_source(paths, args.limit)
    n_raw = count(con, base)
    print(f"raw rows: {n_raw:,} from {len(paths)} local shard(s)")

    house_map = build_direction_map(con, base, "house_direction")
    balcony_map = build_direction_map(con, base, "balcony_direction")
    con.register("house_map", house_map)
    con.register("balcony_map", balcony_map)

    stats = con.execute(build_stats_sql(base)).fetchdf().iloc[0]
    n_price = int(stats["price_ok"])
    n_numeric = int(stats["numeric_ok"])
    n_direction = n_numeric - int(stats["either_drop"])

    print(f"after price cleanup: {n_price:,} (removed {n_raw - n_price:,})")
    print("numeric outliers per field:")
    for column in NUMERIC_BOUNDS:
        print(f"  {column:<16} {int(stats[f'viol_{column}']):>9,}")
    print(f"after numeric bounds: {n_numeric:,} (removed {n_price - n_numeric:,})")
    print("contrasting-direction rows:")
    print(f"  {'house_direction':<16} {int(stats['house_drop']):>9,}")
    print(f"  {'balcony_direction':<16} {int(stats['balcony_drop']):>9,}")
    print(f"  {'either':<16} {int(stats['either_drop']):>9,}")
    print(
        f"after direction cleanup: {n_direction:,} "
        f"(removed {n_numeric - n_direction:,})"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = args.out_dir / f"{args.name}.parquet"
    csv_path = args.out_dir / f"{args.name}.csv"

    transform_sql = build_transform_sql(base, args.dedup)
    con.execute(
        f"COPY ({transform_sql}) TO '{parquet_path.as_posix()}' "
        "(FORMAT PARQUET)"
    )
    con.execute(
        f"COPY (SELECT * FROM read_parquet('{parquet_path.as_posix()}')) "
        f"TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')"
    )

    n_final = con.execute(
        f"SELECT count(*) FROM read_parquet('{parquet_path.as_posix()}')"
    ).fetchone()[0]
    print(
        f"after {args.dedup} dedup: {n_final:,} "
        f"(removed {n_direction - n_final:,})"
    )
    print(f"wrote {parquet_path} ({parquet_path.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {csv_path} ({csv_path.stat().st_size / 1e6:.1f} MB)")
    print(f"final rows: {n_final:,}")


if __name__ == "__main__":
    main()