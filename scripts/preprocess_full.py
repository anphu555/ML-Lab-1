"""Preprocess the Hanoi apartment subset of the Tinix Vietnam real-estate dataset.

Reads all 10 remote Parquet shards with DuckDB httpfs, cleans text, price,
numeric outliers, directions and dates, removes exact duplicates, removes
same-key duplicates (keeps the newest published_at), reports missing values
after preprocessing, and writes Parquet + CSV.

The scope is limited to Hanoi apartments only.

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

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "data" / "processed"
DEFAULT_TEMP_DIR = ROOT / "data" / ".duckdb_tmp"
DEFAULT_NAME = "vietnam_real_estates_clean"

N_SHARDS = 10
URL_TEMPLATE = (
    "https://huggingface.co/api/datasets/tinixai/vietnam-real-estates/"
    "parquet/default/train/{i}.parquet"
)
SCOPE_PROVINCE = "Hà Nội"
SCOPE_PROPERTY_TYPE = "Căn hộ chung cư"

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
# (lo, hi). hi=None means no upper bound (only the lower bound is enforced).
NUMERIC_BOUNDS = {
    "area": (1, 100_000),
    "floor_count": (1, 100),
    "road_width": (0.5, 200),
    "bedroom_count": (0, None),
    "bathroom_count": (0, None),
    "frontage_width": (0, None),
    "house_depth": (0, None),
}
# Columns stored as VARCHAR in the source; values that fail to cast are reported.
CAST_CHECK_COLUMNS = {
    "price": "DOUBLE",
    "published_at": "TIMESTAMP",
}
# A row is a duplicate if all these attributes are equal (NULL == NULL).
# price and published_at are deliberately NOT in the key: rows that differ
# only by price and/or published_at are duplicates, and the newest
# published_at is kept.
DUP_KEY = [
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
    "house_direction",
    "balcony_direction",
]
PRICE_OK_SQL = (
    "(try_cast(price AS DOUBLE) IS NOT NULL AND try_cast(price AS DOUBLE) > 0)"
)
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


def normalize_direction(value) -> str:
    """Normalize a Vietnamese house/balcony direction to a canonical value.

    Returns "Không rõ" when the value contains contrasting directions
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
        return "Không rõ"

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
        "Đông, Tây": "Không rõ",
        "Nam, Bắc": "Không rõ",
        "Đông Nam, Tây Bắc": "Không rõ",
        "Đông, Đông Nam, Nam, Bắc": "Không rõ",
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


def build_source(shard: int | None, limit: int | None) -> str:
    indices = [shard] if shard is not None else range(N_SHARDS)
    urls = ", ".join(f"'{URL_TEMPLATE.format(i=i)}'" for i in indices)
    source = f"read_parquet([{urls}], union_by_name = true)"
    if limit is not None:
        source = f"(SELECT * FROM {source} LIMIT {limit})"
    return source


def scoped_source(source: str) -> str:
    return (
        f"(SELECT * FROM {source} WHERE "
        f"{text_expr('province_name')} = '{SCOPE_PROVINCE}' AND "
        f"{text_expr('property_type_name')} = '{SCOPE_PROPERTY_TYPE}')"
    )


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


def count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


# Columns that exist in the source; the published_* fields are derived later.
DERIVED_COLUMNS = {"published_year", "published_month", "published_day", "published_weekday"}
RAW_COLUMNS = [c for c in OUTPUT_COLUMNS if c not in DERIVED_COLUMNS]
# Source columns stored as text. Blank strings count as missing, using the same
# normalization as the cleaning step, so before/after counts are comparable.
TEXT_SOURCE_COLUMNS = set(TEXT_FIELDS) | set(DIRECTION_FIELDS) | {"price", "published_at"}


def missing_counts(
    con: duckdb.DuckDBPyConnection, relation: str, columns: list[str], raw: bool
) -> dict[str, int]:
    exprs = []
    for c in columns:
        if raw and c in TEXT_SOURCE_COLUMNS:
            cond = f"({text_expr(c)}) IS NULL"
        else:
            cond = f'"{c}" IS NULL'
        exprs.append(f'count(*) FILTER (WHERE {cond}) AS "{c}"')
    row = con.execute(f"SELECT {', '.join(exprs)} FROM {relation}").fetchdf().iloc[0]
    return {c: int(row[c]) for c in columns}


def build_direction_map(
    con: duckdb.DuckDBPyConnection, base: str, column: str
) -> pd.DataFrame:
    values = con.execute(f"SELECT DISTINCT {column} FROM {base}").fetchdf()[column]
    rows = [(value, normalize_direction(value)) for value in values.tolist()]
    return pd.DataFrame(rows, columns=["raw", "canon"])


def range_ok_sql(c: str, lo, hi) -> str:
    cond = f"{c} >= {lo}"
    if hi is not None:
        cond += f" AND {c} <= {hi}"
    return f"({c} IS NULL OR ({cond}))"


def violation_sql(c: str, lo, hi) -> str:
    cond = f"{c} < {lo}"
    if hi is not None:
        cond += f" OR {c} > {hi}"
    return f"{c} IS NOT NULL AND ({cond})"


def bounds_sql() -> str:
    return " AND ".join(
        range_ok_sql(c, lo, hi) for c, (lo, hi) in NUMERIC_BOUNDS.items()
    )


def build_stats_sql(base: str) -> str:
    price_ok = PRICE_OK_SQL
    bounds = bounds_sql()
    violations = ",\n      ".join(
        f"count(*) FILTER (WHERE {price_ok} AND {violation_sql(c, lo, hi)}) "
        f"AS viol_{c}"
        for c, (lo, hi) in NUMERIC_BOUNDS.items()
    )
    cast_fails = ",\n      ".join(
        f"count(*) FILTER (WHERE {c} IS NOT NULL "
        f"AND trim(CAST({c} AS VARCHAR)) <> '' "
        f"AND try_cast({c} AS {typ}) IS NULL) AS castfail_{c}"
        for c, typ in CAST_CHECK_COLUMNS.items()
    )
    return f"""
    SELECT
      count(*) FILTER (WHERE {price_ok}) AS price_ok,
      count(*) FILTER (WHERE try_cast(price AS DOUBLE) <= 0) AS price_nonpositive,
      count(*) FILTER (WHERE {price_ok} AND {bounds}) AS numeric_ok,
      {cast_fails},
      {violations}
    FROM {base}
    """


def build_transform_sql(base: str) -> str:
    """Clean and normalize rows. Returns a query over the `final` CTE.

    Duplicate removal is applied afterwards on a materialized table.
    """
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
      WHERE {PRICE_OK_SQL}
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
    SELECT * FROM final
    """


def build_row_dedup_sql(dedup: str) -> str:
    """Exact full-row dedup over the `stage` table."""
    if dedup == "exact":
        return "SELECT DISTINCT * FROM stage"
    hash_columns = ", ".join(OUTPUT_COLUMNS)
    return (
        "SELECT * EXCLUDE (__row_hash) FROM (\n"
        f"      SELECT *, hash(row({hash_columns})) AS __row_hash FROM stage\n"
        "    ) QUALIFY row_number() OVER (PARTITION BY __row_hash) = 1"
    )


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
    args = parser.parse_args()

    if args.shard is not None and not 0 <= args.shard < N_SHARDS:
        parser.error(f"--shard must be between 0 and {N_SHARDS - 1}")

    self_test()
    print("direction normalization self-test: OK")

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
    con.execute("INSTALL httpfs; LOAD httpfs;")
    configure_hf_auth(con)
    print(
        f"duckdb: memory_limit={args.memory_limit} threads={args.threads} "
        f"temp_dir={args.temp_dir}"
    )

    source = build_source(args.shard, args.limit)
    scoped = scoped_source(source)
    cache_path = args.temp_dir / "raw_cache.parquet"
    if cache_path.exists():
        cache_path.unlink()
    print(f"caching scoped input to {cache_path} ...")
    con.execute(
        f"COPY (SELECT * FROM {scoped}) TO '{cache_path.as_posix()}' "
        "(FORMAT PARQUET)"
    )
    base = f"read_parquet('{cache_path.as_posix()}')"
    n_raw = count(con, base)
    print(
        f"scoped rows: {n_raw:,} "
        f"(Hanoi apartments, {cache_path.stat().st_size / 1e6:.1f} MB cache)"
    )
    missing_before = missing_counts(con, base, RAW_COLUMNS, raw=True)
    print("missing values before preprocessing (blank strings counted as missing):")
    for column in RAW_COLUMNS:
        print(f"  {column:<18} {missing_before[column]:>9,}")

    house_map = build_direction_map(con, base, "house_direction")
    balcony_map = build_direction_map(con, base, "balcony_direction")
    con.register("house_map", house_map)
    con.register("balcony_map", balcony_map)

    stats = con.execute(build_stats_sql(base)).fetchdf().iloc[0]
    n_price = int(stats["price_ok"])
    n_numeric = int(stats["numeric_ok"])

    print("failed casts (non-empty value -> NULL):")
    for column in CAST_CHECK_COLUMNS:
        print(f"  {column:<16} {int(stats[f'castfail_{column}']):>9,}")
    print(
        f"after price cleanup: {n_price:,} (removed {n_raw - n_price:,}; "
        f"of which price <= 0: {int(stats['price_nonpositive']):,})"
    )
    print("numeric outliers per field:")
    for column in NUMERIC_BOUNDS:
        print(f"  {column:<16} {int(stats[f'viol_{column}']):>9,}")
    print(f"after numeric bounds: {n_numeric:,} (removed {n_price - n_numeric:,})")
    print("after direction normalization: no rows dropped")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = args.out_dir / f"{args.name}.parquet"
    csv_path = args.out_dir / f"{args.name}.csv"

    # Stage 1: clean rows -> stage. Stage 2: row dedup -> stage2.
    # Stage 3: same-key dedup keeping newest published_at -> final_rows.
    con.execute(f"CREATE OR REPLACE TEMP TABLE stage AS {build_transform_sql(base)}")
    n_stage = count(con, "stage")
    con.execute(f"CREATE OR REPLACE TEMP TABLE stage2 AS {build_row_dedup_sql(args.dedup)}")
    n_row = count(con, "stage2")
    print(f"after {args.dedup} row dedup: {n_row:,} (removed {n_stage - n_row:,})")

    key = ", ".join(DUP_KEY)
    n_dup_groups, n_conflict_groups = con.execute(
        f"""
        SELECT
          count(*) FILTER (WHERE n > 1) AS dup_groups,
          count(*) FILTER (WHERE n > 1 AND np > 1) AS conflict_groups
        FROM (
          SELECT count(*) AS n, count(DISTINCT price) AS np
          FROM stage2 GROUP BY {key}
        )
        """
    ).fetchone()
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE final_rows AS
        SELECT * FROM stage2
        QUALIFY row_number() OVER (
          PARTITION BY {key}
          ORDER BY published_at DESC NULLS LAST, price DESC
        ) = 1
        """
    )
    n_final_pre_write = count(con, "final_rows")
    print(f"key duplicate groups (same {len(DUP_KEY)} attributes): {n_dup_groups:,}")
    print(
        f"  of which different prices: {n_conflict_groups:,} "
        "(resolved by keeping newest published_at)"
    )
    print(
        f"after key dedup: {n_final_pre_write:,} "
        f"(removed {n_row - n_final_pre_write:,})"
    )

    con.execute(
        f"COPY (SELECT * FROM final_rows) TO '{parquet_path.as_posix()}' "
        "(FORMAT PARQUET)"
    )
    con.execute(
        f"COPY (SELECT * FROM read_parquet('{parquet_path.as_posix()}')) "
        f"TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')"
    )

    n_final = con.execute(
        f"SELECT count(*) FROM read_parquet('{parquet_path.as_posix()}')"
    ).fetchone()[0]

    missing_after = missing_counts(
        con, f"read_parquet('{parquet_path.as_posix()}')", OUTPUT_COLUMNS, raw=False
    )
    print("missing values after preprocessing:")
    for column in OUTPUT_COLUMNS:
        print(f"  {column:<18} {missing_after[column]:>9,}")

    print(f"wrote {parquet_path} ({parquet_path.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {csv_path} ({csv_path.stat().st_size / 1e6:.1f} MB)")
    print(f"final rows: {n_final:,}")


if __name__ == "__main__":
    main()