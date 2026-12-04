"""SQL text normalization and text-noise handling for DuckDB.

Emoji and symbols are kept (decision: keep emoji). Placeholders ([NUMBER], ...)
and URLs are kept unchanged. Zero-width / BOM characters are removed. Control
characters are not expected; checks.py asserts none remain.
"""
from .config import TEXT_FIELDS

# DuckDB RE2 syntax (\x{...} escapes).
ZERO_WIDTH_RX = r"[\x{200b}\x{200c}\x{200d}\x{2060}\x{feff}]"
CONTROL_RX = r"[\x{0}-\x{8}\x{b}\x{c}\x{e}-\x{1f}\x{7f}]"


def text_expr(column: str) -> str:
    """SQL expression: NFC, NBSP->space, drop zero-width chars, collapse
    whitespace, trim, empty -> NULL."""
    return (
        f"CASE WHEN {column} IS NULL THEN NULL ELSE NULLIF(trim("
        f"regexp_replace(regexp_replace(replace(nfc_normalize({column}), chr(160), ' '), "
        f"'{ZERO_WIDTH_RX}', '', 'g'), "
        r"'\s+', ' ', 'g')), '') END"
    )


def text_select_sql() -> str:
    return ",\n  ".join(f"{text_expr(c)} AS {c}" for c in TEXT_FIELDS)
