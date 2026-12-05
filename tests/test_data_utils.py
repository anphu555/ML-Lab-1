import unicodedata

import pytest

from data.utils import (
    DIRECTION_CASES,
    normalize_direction,
    normalize_text,
    self_test,
)


@pytest.mark.parametrize("raw,expected", list(DIRECTION_CASES.items()))
def test_direction_cases(raw, expected):
    assert normalize_direction(raw) == expected


def test_direction_self_test():
    self_test()


def test_normalize_text_nfc_whitespace_and_zero_width():
    nfd = unicodedata.normalize("NFD", "Hà Nội")
    assert normalize_text(f"  {nfd}\u00a0\u200b  ") == unicodedata.normalize("NFC", "Hà Nội")
    assert normalize_text("Ca\u200bn   hộ\ufeff") == "Can hộ"


def test_normalize_text_keeps_emoji_and_placeholders_and_drops_blanks():
    assert normalize_text("🏠 [NUMBER] https://example.com") == "🏠 [NUMBER] https://example.com"
    assert normalize_text("   \t\u00a0 ") is None
    assert normalize_text(None) is None
