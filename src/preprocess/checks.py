"""Consistency assertions for the preprocessing output (step 5).

Every check raises AssertionError on failure, so a bad run exits non-zero and
nothing is reported as clean. `rel` is any DuckDB FROM expression (a table name
or read_parquet(...)).
"""
from __future__ import annotations

import duckdb

from .config import (
    CANONICAL_DIRECTIONS,
    DUP_KEY,
    FINAL_COLUMNS,
    INTEGER_COUNT_COLUMNS,
    NUMERIC_BOUNDS,
    TEXT_FIELDS,
)
from .text import CONTROL_RX


def _scalar(con: duckdb.DuckDBPyConnection, sql: str):
    return con.execute(sql).fetchone()[0]


def _fail(msg: str) -> None:
    raise AssertionError(f"[check failed] {msg}")


def check_columns(con, rel: str, expected: list[str] = FINAL_COLUMNS) -> None:
    got = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()]
    if got != expected:
        _fail(f"columns differ: missing={set(expected) - set(got)} extra={set(got) - set(expected)}")


def check_dtypes(con, rel: str, expected: dict[str, str]) -> None:
    types = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()}
    for col, typ in expected.items():
        if types.get(col) != typ:
            _fail(f"{col} has type {types.get(col)}, expected {typ}")


def check_price(con, rel: str) -> None:
    bad = _scalar(con, f"SELECT count(*) FROM {rel} WHERE price IS NULL OR price <= 0")
    if bad:
        _fail(f"{bad} rows with price NULL or <= 0")
    diff = _scalar(
        con,
        f"SELECT coalesce(max(abs(price_billion - price / 1e9)), 0) FROM {rel}",
    )
    if diff > 1e-9:
        _fail(f"price_billion != price / 1e9 (max diff {diff})")


def check_bounds(con, rel: str, bounds: dict = NUMERIC_BOUNDS) -> None:
    for col, (lo, hi) in bounds.items():
        cond = f"{col} < {lo}"
        if hi is not None:
            cond += f" OR {col} > {hi}"
        bad = _scalar(con, f"SELECT count(*) FROM {rel} WHERE {col} IS NOT NULL AND ({cond})")
        if bad:
            _fail(f"{bad} rows of {col} outside [{lo}, {hi}]")


def check_directions(con, rel: str, cols=("house_direction", "balcony_direction")) -> None:
    allowed = ", ".join("'" + v.replace("'", "''") + "'" for v in CANONICAL_DIRECTIONS)
    for col in cols:
        bad = _scalar(
            con, f"SELECT count(*) FROM {rel} WHERE {col} IS NULL OR {col} NOT IN ({allowed})"
        )
        if bad:
            _fail(f"{bad} rows of {col} not in canonical set")


def check_published(con, rel: str) -> None:
    bad = _scalar(con, f"SELECT count(*) FROM {rel} WHERE published_at IS NULL")
    if bad:
        _fail(f"{bad} rows with published_at NULL")


def check_key_unique(con, rel: str, key: list[str] = DUP_KEY) -> None:
    cols = ", ".join(key)
    bad = _scalar(
        con,
        f"SELECT count(*) FROM (SELECT 1 FROM {rel} GROUP BY {cols} HAVING count(*) > 1)",
    )
    if bad:
        _fail(f"{bad} duplicate groups remain on the {len(key)}-attribute key")


def check_no_control_chars(con, rel: str, cols: list[str] = TEXT_FIELDS) -> None:
    for col in cols:
        bad = _scalar(
            con, f"SELECT count(*) FROM {rel} WHERE regexp_matches({col}, '{CONTROL_RX}')"
        )
        if bad:
            _fail(f"{bad} rows of {col} contain control characters")


def check_integer_counts(con, rel: str, cols: list[str] = INTEGER_COUNT_COLUMNS) -> None:
    for col in cols:
        bad = _scalar(
            con, f"SELECT count(*) FROM {rel} WHERE {col} IS NOT NULL AND {col} <> floor({col})"
        )
        if bad:
            _fail(f"{bad} non-integer values in count field {col}")


def check_ppm2_bounds(con, rel: str, lo: float, hi: float) -> None:
    bad = _scalar(
        con,
        f"SELECT count(*) FROM {rel} WHERE NOT (price / area / 1e6 BETWEEN {lo} AND {hi})",
    )
    if bad:
        _fail(f"{bad} rows outside price/m2 bounds [{lo}, {hi}]")


def check_reconcile(raw: int, removed: dict[str, int], final: int) -> None:
    expected = raw - sum(removed.values())
    if expected != final:
        _fail(f"row count mismatch: raw {raw} - removed {sum(removed.values())} = {expected}, final {final}")


def run_all(con, rel: str, ppm2_bounds: tuple[float, float]) -> None:
    """Final-output checks, run on the table before it is written."""
    check_columns(con, rel)
    check_dtypes(con, rel, {c: "INTEGER" for c in INTEGER_COUNT_COLUMNS})
    check_price(con, rel)
    check_bounds(con, rel)
    check_directions(con, rel)
    check_published(con, rel)
    check_key_unique(con, rel)
    check_no_control_chars(con, rel)
    check_integer_counts(con, rel)
    check_ppm2_bounds(con, rel, *ppm2_bounds)
