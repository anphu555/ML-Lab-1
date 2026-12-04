"""End-to-end preprocessing: remote shards -> raw parquet -> cleaning -> checks -> files.

``download_raw()`` fetches the scoped Hanoi-apartment rows to
``dataset/raw/<name>_raw.parquet`` (gitignored) and extracts a matching
``dataset/raw/<name>_raw.csv``; ``data/download_raw.py`` exposes
it and requires ``--force`` to replace an existing cache. ``run()`` cleans from
that file, reusing it by default; it only downloads when the file is missing or
``refresh_raw=True``.

The caller owns the DuckDB connection (see ``.duck``). This module owns the SQL
and the outputs.
"""
from __future__ import annotations

from pathlib import Path

import duckdb

from . import checks
from .cleaning import FINAL_TABLE, run_cleaning
from .config import (
    DEFAULT_NAME,
    DEFAULT_OUT_DIR,
    DEFAULT_RAW_DIR,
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
TEXT_SOURCE_COLUMNS = set(TEXT_FIELDS) | {"house_direction", "price", "published_at"}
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


def raw_path_for(raw_dir: Path, name: str) -> Path:
    """Where the scoped raw rows for this run are cached (gitignored)."""
    return Path(raw_dir).resolve() / f"{name}_raw.parquet"


def raw_csv_path_for(raw_dir: Path, name: str) -> Path:
    """Where the raw CSV extracted from the cached parquet is written (gitignored)."""
    return raw_path_for(raw_dir, name).with_suffix(".csv")


def export_raw_csv(
    con: duckdb.DuckDBPyConnection,
    raw_path: Path,
    csv_path: Path,
    log=print,
) -> Path:
    """Extract a raw parquet cache to CSV via DuckDB."""
    raw_path = Path(raw_path).resolve()
    csv_path = Path(csv_path).resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"extracting raw csv to {csv_path} ...")
    con.execute(
        f"COPY (SELECT * FROM read_parquet('{raw_path.as_posix()}')) "
        f"TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')"
    )
    return csv_path


def count_rows(con: duckdb.DuckDBPyConnection, raw_path: Path) -> int:
    relation = f"read_parquet('{Path(raw_path).as_posix()}')"
    return int(con.execute(f"SELECT count(*) FROM {relation}").fetchone()[0])


def download_raw(
    con: duckdb.DuckDBPyConnection,
    *,
    shard: int | None = None,
    limit: int | None = None,
    name: str = DEFAULT_NAME,
    raw_dir: Path = DEFAULT_RAW_DIR,
    force: bool = False,
    export_csv: bool = True,
    log=print,
) -> dict:
    """Fetch the scoped rows to ``<raw_dir>/<name>_raw.parquet`` and extract ``.csv``.

    Refuses to overwrite an existing cache unless ``force`` is set.
    """
    raw_dir = Path(raw_dir).resolve()
    raw_path = raw_path_for(raw_dir, name)
    raw_csv_path = raw_csv_path_for(raw_dir, name)
    if raw_path.exists() and not force:
        rows = count_rows(con, raw_path)
        log(f"raw cache already exists: {raw_path} ({rows:,} rows); use --force to replace")
        if export_csv and not raw_csv_path.exists():
            export_raw_csv(con, raw_path, raw_csv_path, log=log)
        return {
            "raw_path": str(raw_path),
            "raw_csv_path": str(raw_csv_path),
            "raw_rows": rows,
            "downloaded": False,
        }

    scoped = scoped_source(build_source(shard, limit))
    raw_dir.mkdir(parents=True, exist_ok=True)
    log(f"downloading scoped input to {raw_path} ...")
    con.execute(f"COPY (SELECT * FROM {scoped}) TO '{raw_path.as_posix()}' (FORMAT PARQUET)")
    if export_csv:
        export_raw_csv(con, raw_path, raw_csv_path, log=log)
    return {
        "raw_path": str(raw_path),
        "raw_csv_path": str(raw_csv_path),
        "raw_rows": count_rows(con, raw_path),
        "downloaded": True,
    }


def run(
    con: duckdb.DuckDBPyConnection,
    *,
    shard: int | None = None,
    limit: int | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    name: str = DEFAULT_NAME,
    raw_dir: Path = DEFAULT_RAW_DIR,
    reuse_raw: bool = True,
    refresh_raw: bool = False,
    temp_dir: Path = DEFAULT_TEMP_DIR,
    log=print,
) -> dict:
    out_dir = Path(out_dir).resolve()
    raw_dir = Path(raw_dir).resolve()
    temp_dir = Path(temp_dir).resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)

    # 1. scoped raw input (download once, or reuse a previous download) --------
    raw_path = raw_path_for(raw_dir, name)
    use_cache = reuse_raw and not refresh_raw and raw_path.exists()
    if use_cache:
        if shard is not None or limit is not None:
            log("note: --shard/--limit are ignored when reusing the raw cache")
        log(f"reusing raw input {raw_path} ...")
        raw_origin = "cache"
    else:
        if refresh_raw and raw_path.exists():
            log(f"refreshing raw cache {raw_path} ...")
        elif reuse_raw:
            log(f"raw cache not found at {raw_path}; downloading ...")
        else:
            log(f"raw reuse disabled; downloading to {raw_path} ...")
        download_raw(con, shard=shard, limit=limit, name=name, raw_dir=raw_dir,
                     force=True, log=log)
        raw_origin = "download"
    base = f"read_parquet('{raw_path.as_posix()}')"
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
            "missing_before": before, "missing_after": after,
            "raw_path": str(raw_path), "raw_origin": raw_origin}
