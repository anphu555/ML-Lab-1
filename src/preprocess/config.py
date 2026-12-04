"""Constants for the Hanoi apartment preprocessing pipeline.

Single source of truth for bounds, the duplicate key, the output schema and paths.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = ROOT / "data" / "processed"
DEFAULT_TEMP_DIR = ROOT / "data" / ".duckdb_tmp"
DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_NAME = "vietnam_real_estates_clean"

N_SHARDS = 10
URL_TEMPLATE = (
    "https://huggingface.co/api/datasets/tinixai/vietnam-real-estates/"
    "parquet/default/train/{i}.parquet"
)
SCOPE_PROVINCE = "Hà Nội"
SCOPE_PROPERTY_TYPE = "Căn hộ chung cư"

TEXT_FIELDS = [
    "name",
    "description",
    "property_type_name",
    "province_name",
    "district_name",
    "ward_name",
    "street_name",
    "project_name",
]
DIRECTION_FIELDS = ["house_direction", "balcony_direction"]

# (lo, hi). hi=None means no upper bound (only the lower bound is enforced).
NUMERIC_BOUNDS = {
    "area": (1, 100_000),
    "floor_count": (1, 100),
    "road_width": (0.5, 200),
    "bedroom_count": (0, None),
    "bathroom_count": (0, None),
    "frontage_width": (0, None),
    "house_depth": (0, None),
}

# Count fields stored as DOUBLE in the source. Cast to INTEGER after the NULL
# policy; the checks assert they are integer-valued before the cast.
INTEGER_COUNT_COLUMNS = ["bedroom_count", "bathroom_count", "floor_count"]

# Absolute price per m2 bounds (million VND / m2), inclusive. Upper bound sits just
# above the top of the Grand Hanoi resale range (488-888 mVND/m2).
PRICE_PER_M2_BOUNDS = (5, 1000)

# Duplicate key (17 attributes). Rows equal on all of these are duplicates; the
# newest published_at is kept (ties: higher price). price and published_at are
# deliberately NOT in the key.
DUP_KEY = [
    "name",
    "description",
    "property_type_name",
    "province_name",
    "district_name",
    "ward_name",
    "street_name",
    "project_name",
    "area",
    "floor_count",
    "frontage_width",
    "house_depth",
    "road_width",
    "bedroom_count",
    "bathroom_count",
    "house_direction",
    "balcony_direction",
]

# Columns read from the source that are passed through cleaning unchanged or cast.
SOURCE_OTHER_COLUMNS = [
    "price",
    "area",
    "floor_count",
    "frontage_width",
    "house_depth",
    "road_width",
    "bedroom_count",
    "bathroom_count",
    "house_direction",
    "balcony_direction",
    "published_at",
]

OUTPUT_COLUMNS = [
    "name",
    "description",
    "property_type_name",
    "province_name",
    "district_name",
    "ward_name",
    "street_name",
    "project_name",
    "area",
    "floor_count",
    "frontage_width",
    "house_depth",
    "road_width",
    "bedroom_count",
    "bathroom_count",
    "price",
    "house_direction",
    "balcony_direction",
    "published_at",
    "published_year",
    "published_month",
    "published_day",
    "published_weekday",
]
# Target used by the modelling code (billion VND).
FINAL_COLUMNS = OUTPUT_COLUMNS + ["price_billion"]

# Canonical direction values produced by normalize_direction.
CANONICAL_DIRECTIONS = [
    "Đông", "Tây", "Nam", "Bắc",
    "Đông Bắc", "Đông Nam", "Tây Bắc", "Tây Nam",
    "Không rõ", "Khác",
]
