import duckdb
import pytest

from factories import raw_frame
from data.preprocess import checks
from data.preprocess.cleaning import FINAL_TABLE, run_cleaning


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def _run(con, rows):
    con.register("raw_df", raw_frame(rows))
    return run_cleaning(con, "raw_df", log=lambda *_: None)


def test_price_null_and_nonpositive_removed(con):
    res = _run(con, [
        {}, {"price": ""}, {"price": "abc"}, {"price": "0"}, {"price": "-5"},
    ])
    assert res.removed["price NULL or unparseable"] == 2
    assert res.removed["price <= 0"] == 2
    assert res.info["price_non_empty_unparseable"] == 1


def test_numeric_bounds_removed_and_null_kept(con):
    res = _run(con, [
        {}, {"area": 0.5}, {"bedroom_count": -1.0}, {"bedroom_count": None},
    ])
    assert res.info["numeric_violations"]["area"] == 1
    assert res.info["numeric_violations"]["bedroom_count"] == 1
    assert res.removed["numeric bounds"] == 2
    nulls = con.execute("SELECT count(*) FROM s_bounds WHERE bedroom_count IS NULL").fetchone()[0]
    assert nulls == 1


def test_duplicate_key_keeps_newest_published_at(con):
    old = {"price": "3000000000", "published_at": "2026-06-01 00:00:00"}
    new = {"price": "3500000000", "published_at": "2026-07-01 00:00:00"}
    res = _run(con, [old, new, {"district_name": "Hoàn Kiếm"}])
    assert res.info["key_duplicate_groups"] == 1
    assert res.info["key_conflict_groups"] == 1
    assert res.removed["duplicate key (keep newest)"] == 1
    kept = con.execute("SELECT price FROM s_key WHERE district_name = 'Cầu Giấy'").fetchall()
    assert kept == [(3_500_000_000.0,)]


def test_directions_canonicalized(con):
    _run(con, [
        {"house_direction": "Tây - Bắc"},
        {"house_direction": "Đông, Tây"},
        {"house_direction": "Phòng khách"},
        {"house_direction": None},
    ])
    got = sorted(r[0] for r in con.execute("SELECT house_direction FROM s_dir").fetchall())
    assert got == sorted(["Tây Bắc", "Không rõ", "Khác", "Không rõ"])


def test_published_at_kept_verbatim(con):
    res = _run(con, [
        {"district_name": "A", "published_at": "not a date"},
        {"district_name": "B", "published_at": None},
        {},
    ])
    assert "published_at NULL or unparseable" not in res.removed
    rows = con.execute("SELECT published_at FROM s_key").fetchall()
    assert ("not a date",) in rows
    assert any(v[0] is None for v in rows)


def test_text_noise_cleaned_in_output(con):
    _run(con, [{"project_name": "Ca\u200bn  hộ", "district_name": "Đống  Đa"}])
    project, district = con.execute("SELECT project_name, district_name FROM s_text").fetchone()
    assert project == "Can hộ"
    assert district == "Đống Đa"


def test_counts_cast_to_integer_and_target_added(con):
    _run(con, [{}])
    types = {r[0]: r[1] for r in con.execute(f"DESCRIBE {FINAL_TABLE}").fetchall()}
    assert types["bedroom_count"] == "INTEGER"
    assert types["bathroom_count"] == "INTEGER"
    assert "price_billion" in types


def test_non_integer_count_fails_before_cast(con):
    con.register("raw_df", raw_frame([{"bedroom_count": 2.5}]))
    with pytest.raises(AssertionError, match="non-integer"):
        run_cleaning(con, "raw_df", log=lambda *_: None)


def test_ppm2_bounds_remove_low_and_high(con):
    # price/m2 = price / area / 1e6 (million VND per m2)
    rows = [
        {"district_name": "A", "price": "3500000000"},             # 50 mVND/m2 kept
        {"district_name": "B", "price": "100000000"},              # ~1.4 mVND/m2 < 5
        {"district_name": "C", "price": "100000000000"},           # 1428 mVND/m2 > 1000
        {"district_name": "D", "price": "70000000000"},            # exactly 1000 kept
    ]
    res = _run(con, rows)
    assert res.removed["price/m2 outside [5, 1000]"] == 2
    assert res.ppm2_bounds == (5.0, 1000.0)
    checks.run_all(con, FINAL_TABLE, res.ppm2_bounds)
    checks.check_reconcile(res.raw_rows, res.removed, res.final_rows)
