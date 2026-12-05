import pandas as pd
import pytest

from factories import raw_frame
from data import loader
from data.preprocess import clean_dataframe, run_preprocess, validate_clean
from data.utils import FINAL_COLUMNS


def _clean(rows: list[dict]):
    return clean_dataframe(raw_frame(rows), log=lambda *_: None)


def test_price_null_unparseable_and_nonpositive_removed():
    df, rep = _clean([
        {},
        {"price": ""},
        {"price": "abc"},
        {"price": "0"},
        {"price": "-5"},
    ])
    assert rep["removed"]["price NULL or unparseable"] == 2
    assert rep["removed"]["price <= 0"] == 2
    assert rep["info"]["price_non_empty_unparseable"] == 1
    assert len(df) == 1
    assert list(df.columns) == FINAL_COLUMNS
    validate_clean(df, rep["raw_rows"], rep["removed"])


def test_numeric_bounds_remove_outliers_and_keep_null_rooms():
    df, rep = _clean([
        {"district_name": "A"},                                    # valid
        {"district_name": "B", "bedroom_count": None},             # NULL kept
        {"district_name": "C", "area": 4.0},                       # < 15 m2
        {"district_name": "D", "area": 12446.0},                   # > 500 m2
        {"district_name": "E", "bedroom_count": 42.0},             # > 10 bedrooms
        {"district_name": "F", "bathroom_count": 30.0},            # > 10 bathrooms
    ])
    assert rep["removed"]["numeric bounds"] == 4
    assert len(df) == 2
    assert int(df["bedroom_count"].isna().sum()) == 1
    validate_clean(df, rep["raw_rows"], rep["removed"])


def test_ppm2_bounds_run_before_dedup_and_preserve_valid_older_listing():
    # Tin mới nhất bị gõ dư số 0 (>1000 tr/m²), tin cũ hợp lệ (50 tr/m²): phải giữ tin cũ.
    old_valid = {"price": "3500000000", "published_at": "2026-06-01 00:00:00"}
    new_typo = {"price": "350000000000", "published_at": "2026-07-01 00:00:00"}
    low_typo = {"district_name": "B", "price": "100000000"}        # ~1.4 tr/m2 < 5
    df, rep = _clean([old_valid, new_typo, low_typo])
    assert rep["removed"]["price/m2 outside [5, 1000]"] == 2
    assert rep["removed"]["duplicate key (keep newest)"] == 0
    assert len(df) == 1
    assert df.loc[0, "price_billion"] == pytest.approx(3.5)
    assert "price" not in df.columns
    validate_clean(df, rep["raw_rows"], rep["removed"])


def test_direction_canonicalized_before_case_insensitive_dedup_and_eda2_columns_dropped():
    older = {
        "project_name": "Vinhomes Ocean Park",
        "house_direction": "Tây - Nam",
        "price": "3500000000",
        "published_at": "2026-06-01 00:00:00",
    }
    newer = {
        "project_name": "VINHOMES OCEAN PARK",
        "house_direction": "Nam, Tây",
        "price": "3800000000",
        "published_at": "2026-07-01 00:00:00",
    }
    df, rep = _clean([older, newer])
    assert rep["removed"]["duplicate key (keep newest)"] == 1
    assert len(df) == 1
    assert df.loc[0, "has_project"] == 1
    assert df.loc[0, "price_billion"] == pytest.approx(3.8)
    for dropped in ("ward_name", "street_name", "project_name", "house_direction", "published_at", "price"):
        assert dropped not in df.columns
    validate_clean(df, rep["raw_rows"], rep["removed"])


def test_unparseable_published_at_handled_and_non_integer_count_fails():
    df, rep = _clean([
        {"district_name": "A", "project_name": "Mipec", "published_at": "not a date"},
        {"district_name": "B", "project_name": None, "published_at": None},
    ])
    assert str(df["bedroom_count"].dtype) == "Int64"
    assert sorted(df["has_project"].tolist()) == [0, 1]
    validate_clean(df, rep["raw_rows"], rep["removed"])

    with pytest.raises(AssertionError, match="non-integer"):
        _clean([{"bedroom_count": 2.5}])


def test_validate_clean_catches_bad_rows():
    df, rep = _clean([{}, {"district_name": "Hoàn Kiếm", "area": 80.0}])
    validate_clean(df, rep["raw_rows"], rep["removed"])

    zero_price = df.copy()
    zero_price.loc[0, "price_billion"] = 0.0
    with pytest.raises(AssertionError, match="price_billion"):
        validate_clean(zero_price, rep["raw_rows"], rep["removed"])

    bad_ppm2 = df.copy()
    bad_ppm2.loc[0, "price_billion"] = 999.0
    with pytest.raises(AssertionError, match="price/m2"):
        validate_clean(bad_ppm2, rep["raw_rows"], rep["removed"])

    bad_hp = df.copy()
    bad_hp.loc[0, "has_project"] = 2
    with pytest.raises(AssertionError, match="has_project"):
        validate_clean(bad_hp, rep["raw_rows"], rep["removed"])

    with pytest.raises(AssertionError, match="mismatch"):
        validate_clean(df, rep["raw_rows"] + 1, rep["removed"])


def test_run_preprocess_csv_to_csv_and_loader_reads_it(tmp_path, monkeypatch):
    raw_csv = tmp_path / "sample_raw.csv"
    out_csv = tmp_path / "sample_clean.csv"
    raw_frame([
        {"district_name": "Cầu Giấy", "project_name": "Mipec", "price": "3500000000"},
        {"district_name": "Hoàn Kiếm", "project_name": None, "bedroom_count": None, "price": "5000000000"},
        {"district_name": "Ba Đình", "price": "abc"},
    ]).to_csv(raw_csv, index=False)

    res = run_preprocess(raw_csv, out_csv, log=lambda *_: None)
    assert res["raw_rows"] == 3
    assert res["final_rows"] == 2
    assert out_csv.exists()
    assert not (tmp_path / "sample_clean.parquet").exists()

    written = pd.read_csv(out_csv)
    assert list(written.columns) == FINAL_COLUMNS
    for dropped in ("property_type_name", "province_name", "ward_name", "street_name", "project_name", "house_direction", "published_at", "price"):
        assert dropped not in written.columns

    monkeypatch.setattr(loader, "CLEAN", out_csv)
    loaded = loader.load_clean()
    assert len(loaded) == 2
    assert "house_direction" not in loader.FEATURES
    assert len(loader.FEATURES) == 5
    assert sorted(loaded["has_project"].tolist()) == [0, 1]
