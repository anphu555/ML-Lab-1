"""Download Hanoi apartment-for-sale listings from the Tinix Vietnam Real Estate dataset.

Source: https://huggingface.co/datasets/tinixai/vietnam-real-estates (CC BY-NC 4.0)
Queries the 10 parquet shards remotely with DuckDB, so the 1.7 GB dataset is never
downloaded in full. Output: dataset/raw/hanoi_apartments.csv

Usage:  python data/fetch_data.py
"""
from pathlib import Path

import duckdb

N_SHARDS = 10
URL = "https://huggingface.co/api/datasets/tinixai/vietnam-real-estates/parquet/default/train/{i}.parquet"
OUT = Path(__file__).resolve().parents[1] / "dataset" / "raw" / "hanoi_apartments.csv"

COLUMNS = """
    district_name, ward_name, street_name, project_name,
    try_cast(price AS DOUBLE) AS price, area, bedroom_count, bathroom_count,
    house_direction, balcony_direction, published_at
"""


def main() -> None:
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    urls = ", ".join(f"'{URL.format(i=i)}'" for i in range(N_SHARDS))
    query = f"""
        SELECT {COLUMNS}
        FROM read_parquet([{urls}], union_by_name = true)
        WHERE province_name = 'Hà Nội' AND property_type_name = 'Căn hộ chung cư'
    """
    df = con.execute(query).fetchdf()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df):,} rows to {OUT}")


if __name__ == "__main__":
    main()
