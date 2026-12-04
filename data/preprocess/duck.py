"""Shared DuckDB connection and Hugging Face auth helpers for the scripts."""
from __future__ import annotations

import os
from pathlib import Path

import duckdb

from .config import DEFAULT_TEMP_DIR


def connect(
    *,
    memory_limit: str = "3GB",
    threads: int = 4,
    temp_dir: Path = DEFAULT_TEMP_DIR,
    load_httpfs: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection configured for the preprocessing scripts."""
    temp_dir = Path(temp_dir).resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={
        "memory_limit": memory_limit,
        "temp_directory": str(temp_dir),
        "preserve_insertion_order": False,
        "threads": threads,
        "max_temp_directory_size": "50GB",
    })
    if load_httpfs:
        con.execute("INSTALL httpfs; LOAD httpfs;")
    return con


def configure_hf_auth(con: duckdb.DuckDBPyConnection, log=print) -> bool:
    """Send HF_TOKEN to huggingface.co with DuckDB's in-memory HTTP secret.

    The token is never printed or written to disk. Returns True when a token was
    configured.
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        log(
            "warning: HF_TOKEN is not set; anonymous requests may hit HTTP 429. "
            "Set HF_TOKEN to use an authenticated quota."
        )
        return False
    escaped = token.replace("'", "''")
    con.execute(
        "CREATE OR REPLACE SECRET hf_auth (TYPE HTTP, "
        f"EXTRA_HTTP_HEADERS MAP {{'Authorization': 'Bearer {escaped}'}}, "
        "SCOPE 'https://huggingface.co/')"
    )
    log("HF_TOKEN: sent to huggingface.co via DuckDB HTTP secret")
    return True
