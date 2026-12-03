"""Staged cleaning of the scoped Hanoi apartment rows (DuckDB SQL).

Stage order (each stage writes a temp table; removed counts are recorded):
  1. text normalization + zero-width removal (no rows dropped)
  2. price: NULL / unparseable / <= 0 dropped
  3. numeric bounds (NUMERIC_BOUNDS, NULL allowed)
  4. direction canonicalization (no rows dropped)
  5. published_at parsed; unparseable/NULL dropped
  6. duplicate key (DUP_KEY): keep newest published_at, ties -> higher price
  7. count fields cast to INTEGER (asserted integer-valued first)
  8. price_billion = price / 1e9 and price/m2 percentile filter
"""
from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import pandas as pd

from . import checks
from .config import (
    DUP_KEY,
    FINAL_COLUMNS,
    INTEGER_COUNT_COLUMNS,
    NUMERIC_BOUNDS,
    PRICE_PER_M2_BOUNDS,
    SOURCE_OTHER_COLUMNS,
    TEXT_FIELDS,
)
from .direction import normalize_direction
from .text import ZERO_WIDTH_RX, text_select_sql

FINAL_TABLE = "final_clean"


@dataclass
class CleanResult:
    raw_rows: int
    removed: dict[str, int] = field(default_factory=dict)  # stage -> rows removed
    final_rows: int = 0
    ppm2_bounds: tuple[float, float] = (0.0, 0.0)
    info: dict[str, object] = field(default_factory=dict)  # counts for the report


def _count(con, sql: str) -> int:
    return con.execute(sql).fetchone()[0]


def bounds_sql() -> str:
    parts = []
    for c, (lo, hi) in NUMERIC_BOUNDS.items():
        cond = f"{c} >= {lo}"
        if hi is not None:
            cond += f" AND {c} <= {hi}"
        parts.append(f"({c} IS NULL OR ({cond}))")
    return " AND ".join(parts)


def _direction_map(con, table: str, column: str, name: str) -> None:
    values = con.execute(f"SELECT DISTINCT {column} FROM {table}").fetchdf()[column]
    rows = [(v, normalize_direction(v)) for v in values.tolist()]
    con.register(name, pd.DataFrame(rows, columns=["raw", "canon"]))


def run_cleaning(con: duckdb.DuckDBPyConnection, base: str, log=print) -> CleanResult:
    """Run all cleaning stages over relation `base` and leave `final_clean` in `con`."""
    raw_rows = _count(con, f"SELECT count(*) FROM {base}")
    res = CleanResult(raw_rows=raw_rows)

    # 1. text normalization ------------------------------------------------
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE s_text AS SELECT {text_select_sql()}, "
        f"{', '.join(SOURCE_OTHER_COLUMNS)} FROM {base}"
    )
    checks.check_no_control_chars(con, "s_text")
    res.info["zero_width_removed"] = {
        c: _count(con, f"SELECT count(*) FROM {base} WHERE regexp_matches({c}, '{ZERO_WIDTH_RX}')")
        for c in TEXT_FIELDS
    }

    # 2. price ------------------------------------------------------------------
    price_num = "try_cast(price AS DOUBLE)"
    res.removed["price NULL or unparseable"] = _count(
        con, f"SELECT count(*) FROM s_text WHERE {price_num} IS NULL")
    res.removed["price <= 0"] = _count(
        con, f"SELECT count(*) FROM s_text WHERE {price_num} <= 0")
    res.info["price_non_empty_unparseable"] = _count(
        con,
        f"SELECT count(*) FROM {base} WHERE trim(CAST(price AS VARCHAR)) <> '' "
        f"AND try_cast(price AS DOUBLE) IS NULL",
    )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE s_price AS SELECT * EXCLUDE (price), "
        f"{price_num} AS price FROM s_text WHERE {price_num} > 0"
    )

    # 3. numeric bounds ---------------------------------------------------------
    viol = {}
    for c, (lo, hi) in NUMERIC_BOUNDS.items():
        cond = f"{c} < {lo}"
        if hi is not None:
            cond += f" OR {c} > {hi}"
        viol[c] = _count(con, f"SELECT count(*) FROM s_price WHERE {c} IS NOT NULL AND ({cond})")
    res.info["numeric_violations"] = viol
    n_before = _count(con, "SELECT count(*) FROM s_price")
    con.execute(f"CREATE OR REPLACE TEMP TABLE s_bounds AS SELECT * FROM s_price WHERE {bounds_sql()}")
    res.removed["numeric bounds"] = n_before - _count(con, "SELECT count(*) FROM s_bounds")

    # 4. directions (no rows dropped) -------------------------------------------
    _direction_map(con, "s_bounds", "house_direction", "house_map")
    _direction_map(con, "s_bounds", "balcony_direction", "balcony_map")
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE s_dir AS
        SELECT
          t.* EXCLUDE (house_direction, balcony_direction),
          COALESCE(hm.canon, 'Không rõ') AS house_direction,
          COALESCE(bm.canon, 'Không rõ') AS balcony_direction
        FROM s_bounds t
        LEFT JOIN house_map hm ON t.house_direction IS NOT DISTINCT FROM hm.raw
        LEFT JOIN balcony_map bm ON t.balcony_direction IS NOT DISTINCT FROM bm.raw
        """
    )

    # 5. dates --------------------------------------------------------------------
    ts = "try_cast(published_at AS TIMESTAMP)"
    n_before = _count(con, "SELECT count(*) FROM s_dir")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE s_date AS
        SELECT
          * EXCLUDE (published_at),
          {ts} AS published_at,
          year({ts}) AS published_year,
          month({ts}) AS published_month,
          day({ts}) AS published_day,
          dayname({ts}) AS published_weekday
        FROM s_dir WHERE {ts} IS NOT NULL
        """
    )
    res.removed["published_at NULL or unparseable"] = n_before - _count(con, "SELECT count(*) FROM s_date")

    # 6. duplicate key -----------------------------------------------------------
    key = ", ".join(DUP_KEY)
    n_before = _count(con, "SELECT count(*) FROM s_date")
    groups, conflicts = con.execute(
        f"""
        SELECT
          count(*) FILTER (WHERE n > 1),
          count(*) FILTER (WHERE n > 1 AND np > 1)
        FROM (SELECT count(*) AS n, count(DISTINCT price) AS np FROM s_date GROUP BY {key})
        """
    ).fetchone()
    res.info["key_duplicate_groups"] = groups
    res.info["key_conflict_groups"] = conflicts
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE s_key AS
        SELECT * FROM s_date
        QUALIFY row_number() OVER (
          PARTITION BY {key}
          ORDER BY published_at DESC NULLS LAST, price DESC
        ) = 1
        """
    )
    res.removed["duplicate key (keep newest)"] = n_before - _count(con, "SELECT count(*) FROM s_key")

    # 7. integer count fields -----------------------------------------------------
    checks.check_integer_counts(con, "s_key")
    replace_sql = ", ".join(f"CAST({c} AS INTEGER) AS {c}" for c in INTEGER_COUNT_COLUMNS)
    con.execute(f"CREATE OR REPLACE TEMP TABLE s_int AS SELECT * REPLACE ({replace_sql}) FROM s_key")

    # 8. price/m2 absolute bounds and target ----------------------------------------
    ppm2 = "price / area / 1e6"
    lo, hi = PRICE_PER_M2_BOUNDS
    res.ppm2_bounds = (float(lo), float(hi))
    n_before = _count(con, "SELECT count(*) FROM s_int")
    cols = ", ".join(FINAL_COLUMNS[:-1])
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE {FINAL_TABLE} AS
        SELECT {cols}, price / 1e9 AS price_billion
        FROM s_int WHERE {ppm2} BETWEEN {lo} AND {hi}
        """
    )
    res.removed[f"price/m2 outside [{lo}, {hi}]"] = n_before - _count(con, f"SELECT count(*) FROM {FINAL_TABLE}")
    res.final_rows = _count(con, f"SELECT count(*) FROM {FINAL_TABLE}")

    for name, n in res.removed.items():
        log(f"  removed {name}: {n:,}")
    return res
