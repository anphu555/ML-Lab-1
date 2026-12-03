import duckdb
import pandas as pd
import pytest

from src.preprocess import checks
from src.preprocess.config import FINAL_COLUMNS


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def _final_row(**overrides):
    row = {c: None for c in FINAL_COLUMNS}
    row.update({
        "name": "A", "description": "B", "property_type_name": "Căn hộ chung cư",
        "province_name": "Hà Nội", "district_name": "Cầu Giấy", "ward_name": None,
        "street_name": None, "project_name": None, "area": 70.0,
        "floor_count": None, "frontage_width": None, "house_depth": None,
        "road_width": None, "bedroom_count": 2, "bathroom_count": 2,
        "price": 3.5e9, "house_direction": "Đông", "balcony_direction": "Tây",
        "published_at": pd.Timestamp("2026-07-01"), "published_year": 2026,
        "published_month": 7, "published_day": 1, "published_weekday": "Wednesday",
        "price_billion": 3.5,
    })
    row.update(overrides)
    return row


def _load(con, rows, name="t"):
    df = pd.DataFrame(rows, columns=FINAL_COLUMNS)
    con.register(name, df)
    # Let the INTEGER dtype checks see the right types.
    con.execute(f"CREATE OR REPLACE TABLE {name}_typed AS SELECT * REPLACE ("
                "CAST(bedroom_count AS INTEGER) AS bedroom_count, "
                "CAST(bathroom_count AS INTEGER) AS bathroom_count, "
                "CAST(floor_count AS INTEGER) AS floor_count) FROM " + name)
    return f"{name}_typed"


def test_good_table_passes(con):
    rel = _load(con, [_final_row(), _final_row(district_name="Hoàn Kiếm", area=80.0)])
    checks.run_all(con, rel, ppm2_bounds=(5, 1000))


def test_price_mismatch_fails(con):
    rel = _load(con, [_final_row(price_billion=9.9)])
    with pytest.raises(AssertionError, match="price_billion"):
        checks.check_price(con, rel)


def test_nonpositive_price_fails(con):
    rel = _load(con, [_final_row(price=0.0, price_billion=0.0)])
    with pytest.raises(AssertionError, match="price"):
        checks.check_price(con, rel)


def test_bounds_fail(con):
    rel = _load(con, [_final_row(area=0.5)])
    with pytest.raises(AssertionError, match="area"):
        checks.check_bounds(con, rel)


def test_unknown_direction_fails(con):
    rel = _load(con, [_final_row(house_direction="Phòng")])
    with pytest.raises(AssertionError, match="house_direction"):
        checks.check_directions(con, rel)


def test_duplicate_key_fails(con):
    rel = _load(con, [_final_row(), _final_row()])
    with pytest.raises(AssertionError, match="duplicate"):
        checks.check_key_unique(con, rel)


def test_missing_published_fails(con):
    rel = _load(con, [_final_row(published_at=None)])
    with pytest.raises(AssertionError, match="published_at"):
        checks.check_published(con, rel)


def test_control_char_fails(con):
    rel = _load(con, [_final_row(description="a\x01b")])
    with pytest.raises(AssertionError, match="control"):
        checks.check_no_control_chars(con, rel)


def test_ppm2_bounds_fail_outside(con):
    rel = _load(con, [_final_row(price=3.5e9, area=70.0)])  # ppm2 = 50
    with pytest.raises(AssertionError, match="price/m2"):
        checks.check_ppm2_bounds(con, rel, 60.0, 90.0)


def test_ppm2_bounds_pass_inside(con):
    rel = _load(con, [_final_row(price=3.5e9, area=70.0)])
    checks.check_ppm2_bounds(con, rel, 5, 1000)


def test_reconcile_mismatch_fails():
    with pytest.raises(AssertionError, match="mismatch"):
        checks.check_reconcile(100, {"a": 10, "b": 5}, 86)


def test_reconcile_ok():
    checks.check_reconcile(100, {"a": 10, "b": 5}, 85)


def test_wrong_columns_fail(con):
    rel = _load(con, [_final_row()])
    with pytest.raises(AssertionError, match="columns"):
        checks.check_columns(con, f"(SELECT area FROM {rel})")
