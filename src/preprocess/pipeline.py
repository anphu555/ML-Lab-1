"""End-to-end preprocessing: remote shards -> scoped cache -> cleaning -> checks -> files.

The caller (scripts/preprocess_full.py) owns the DuckDB connection, the httpfs
install and the Hugging Face token. This module owns the SQL and the outputs.
"""
from __future__ import annotations

from pathlib import Path

import duckdb

from . import checks
from .cleaning import FINAL_TABLE, run_cleaning
from .config import (
    DEFAULT_NAME,
    DEFAULT_OUT_DIR,
    DEFAULT_TEMP_DIR,
    N_SHARDS,
    OUTPUT_COLUMNS,
    SCOPE_PROPERTY_TYPE,
    SCOPE_PROVINCE,
    TEXT_FIELDS,
    URL_TEMPLATE,
)
from .text import text_expr

# Source columns stored as text; blank strings count as missing before cleaning.
TEXT_SOURCE_COLUMNS = set(TEXT_FIELDS) | {"house_direction", "balcony_direction", "price", "published_at"}
RAW_COLUMNS = [c for c in OUTPUT_COLUMNS if not c.startswith("published_") or c == "published_at"]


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


def missing_counts(con, relation: str, columns: list[str], raw: bool) -> dict[str, int]:
    exprs = []
    for c in columns:
        if raw and c in TEXT_SOURCE_COLUMNS:
            cond = f"({text_expr(c)}) IS NULL"
        else:
            cond = f'"{c}" IS NULL'
        exprs.append(f'count(*) FILTER (WHERE {cond}) AS "{c}"')
    row = con.execute(f"SELECT {', '.join(exprs)} FROM {relation}").fetchdf().iloc[0]
    return {c: int(row[c]) for c in columns}


def run(
    con: duckdb.DuckDBPyConnection,
    *,
    shard: int | None = None,
    limit: int | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    name: str = DEFAULT_NAME,
    temp_dir: Path = DEFAULT_TEMP_DIR,
    log=print,
) -> dict:
    out_dir = Path(out_dir).resolve()
    temp_dir = Path(temp_dir).resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    # 1. scoped cache ---------------------------------------------------------
    scoped = scoped_source(build_source(shard, limit))
    cache_path = temp_dir / "raw_cache.parquet"
    if cache_path.exists():
        cache_path.unlink()
    log(f"caching scoped input to {cache_path} ...")
    con.execute(f"COPY (SELECT * FROM {scoped}) TO '{cache_path.as_posix()}' (FORMAT PARQUET)")
    base = f"read_parquet('{cache_path.as_posix()}')"
    log(f"scoped rows: {con.execute(f'SELECT count(*) FROM {base}').fetchone()[0]:,}")

    log("missing values before preprocessing (blank strings counted as missing):")
    before = missing_counts(con, base, RAW_COLUMNS, raw=True)
    for c in RAW_COLUMNS:
        log(f"  {c:<18} {before[c]:>9,}")

    # 2. cleaning + 3. checks on the in-memory final table ---------------------
    res = run_cleaning(con, base, log=log)
    log(f"zero-width characters removed: {res.info['zero_width_removed']}")
    log(f"numeric violations (before bounds): {res.info['numeric_violations']}")
    log(f"key duplicate groups: {res.info['key_duplicate_groups']:,} "
        f"(different prices: {res.info['key_conflict_groups']:,})")
    checks.check_reconcile(res.raw_rows, res.removed, res.final_rows)
    checks.run_all(con, FINAL_TABLE, res.ppm2_bounds)
    log(f"all consistency checks passed on {res.final_rows:,} rows")

    # 4. write ------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{name}.parquet"
    csv_path = out_dir / f"{name}.csv"
    con.execute(f"COPY (SELECT * FROM {FINAL_TABLE}) TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")
    con.execute(
        f"COPY (SELECT * FROM read_parquet('{parquet_path.as_posix()}')) "
        f"TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')"
    )
    written = f"read_parquet('{parquet_path.as_posix()}')"
    n_written = con.execute(f"SELECT count(*) FROM {written}").fetchone()[0]
    checks.check_reconcile(n_written, {}, res.final_rows)

    after = missing_counts(con, written, OUTPUT_COLUMNS, raw=False)
    log("missing values after preprocessing:")
    for c in OUTPUT_COLUMNS:
        log(f"  {c:<18} {after[c]:>9,}")
    log(f"wrote {parquet_path} ({parquet_path.stat().st_size / 1e6:.1f} MB)")
    log(f"wrote {csv_path} ({csv_path.stat().st_size / 1e6:.1f} MB)")
    log(f"final rows: {n_written:,}")
    return {"raw_rows": res.raw_rows, "final_rows": n_written, "removed": res.removed,
            "missing_before": before, "missing_after": after}
