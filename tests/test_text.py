import duckdb

from data.preprocess.text import text_expr


def _norm(value):
    con = duckdb.connect()
    return con.execute(f"SELECT {text_expr('x')} FROM (SELECT ?::VARCHAR AS x)", [value]).fetchone()[0]


def test_zero_width_removed():
    assert _norm("Ca\u200bn\ufeff ho") == "Can ho"


def test_nbsp_and_whitespace_collapsed():
    assert _norm("  Căn\u00a0hộ   \n A ") == "Căn hộ A"


def test_empty_becomes_null():
    assert _norm("   ") is None
    assert _norm("\u200b") is None
    assert _norm(None) is None


def test_emoji_kept():
    assert _norm("Nhà đẹp 🏠") == "Nhà đẹp 🏠"


def test_placeholder_and_url_kept():
    assert _norm("Gọi [NUMBER] tại https://x.vn") == "Gọi [NUMBER] tại https://x.vn"
