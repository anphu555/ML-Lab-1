"""Synthetic raw rows shaped like the scoped source (see data/preprocess/cleaning.py)."""
import pandas as pd

RAW_DEFAULTS = {
    "name": "Căn hộ A",
    "description": "Mô tả căn hộ",
    "property_type_name": "Căn hộ chung cư",
    "province_name": "Hà Nội",
    "district_name": "Cầu Giấy",
    "ward_name": "Dịch Vọng",
    "street_name": "Xuân Thủy",
    "project_name": None,
    "area": 70.0,
    "floor_count": None,
    "frontage_width": None,
    "house_depth": None,
    "road_width": None,
    "bedroom_count": 2.0,
    "bathroom_count": 2.0,
    "price": "3500000000",
    "house_direction": "Đông Nam",
    "balcony_direction": "Tây",
    "published_at": "2026-07-01 10:00:00",
}


def raw_frame(rows: list[dict]) -> pd.DataFrame:
    """Build a raw DataFrame; each dict overrides RAW_DEFAULTS for that row."""
    records = [{**RAW_DEFAULTS, **r} for r in rows]
    df = pd.DataFrame(records, columns=list(RAW_DEFAULTS))
    for c in ["area", "floor_count", "frontage_width", "house_depth", "road_width",
              "bedroom_count", "bathroom_count"]:
        df[c] = df[c].astype("float64")
    return df
