"""Direction normalization (Vietnamese house/balcony direction strings)."""
import re
import unicodedata

import pandas as pd

UNKNOWN = "Không rõ"
OTHER = "Khác"

DIRECTION_CASES = {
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


def normalize_direction(value) -> str:
    """Normalize a Vietnamese house/balcony direction to a canonical value.

    Returns "Không rõ" when the value is empty or contains contrasting directions
    (both Đông and Tây, or both Nam and Bắc). Returns "Khác" for any token that
    is not a compass direction.
    """
    if value is None:
        return UNKNOWN
    try:
        if pd.isna(value):
            return UNKNOWN
    except (TypeError, ValueError):
        pass

    s = unicodedata.normalize("NFC", str(value))
    s = s.replace("\u00a0", " ")
    s = re.sub(r"[-,/;–—]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return UNKNOWN

    tokens = s.split(" ")
    valid = {"Đông", "Tây", "Nam", "Bắc"}
    if any(token not in valid for token in tokens):
        return OTHER

    has_east = "Đông" in tokens
    has_west = "Tây" in tokens
    has_south = "Nam" in tokens
    has_north = "Bắc" in tokens

    if (has_east and has_west) or (has_south and has_north):
        return UNKNOWN

    horizontal = "Đông" if has_east else ("Tây" if has_west else None)
    vertical = "Nam" if has_south else ("Bắc" if has_north else None)
    if horizontal and vertical:
        return f"{horizontal} {vertical}"
    return horizontal or vertical


def self_test() -> None:
    for raw, expected in DIRECTION_CASES.items():
        got = normalize_direction(raw)
        if got != expected:
            raise AssertionError(
                f"normalize_direction({raw!r}) = {got!r}, expected {expected!r}"
            )
