# Lab 01 — Hanoi Apartment Price Prediction with Linear Regression

Predict the asking price (tỷ VND) of Hanoi apartments for sale from area, bedrooms,
bathrooms, district, directions and whether the unit belongs to a named project.

## Data

- Source: [Tinix Vietnam Real Estate Listings 2025–2026](https://huggingface.co/datasets/tinixai/vietnam-real-estates)
  (TiniX AI, CC BY-NC 4.0), filtered to `province_name = Hà Nội`, `property_type_name = Căn hộ chung cư`.
- `src/preprocess/` works in two steps. `scripts/download_raw.py` fetches the scoped listings from
  the 10 remote shards into `data/raw/vietnam_real_estates_clean_raw.parquet` (~129 MB, gitignored);
  `scripts/preprocess_full.py` cleans that file offline into
  `data/processed/vietnam_real_estates_clean.parquet` (243,458 rows, committed, ~99 MB).
- Price is VND. `price_billion` (= price / 1e9) is the modelling target. Rules are in `PREPROCESSING.md`.
- `src/data.py` reads the parquet, derives `has_project` (1 if `project_name` is set), and defines the
  **single shared 80/20 train/test split (seed 42)** that every model uses.

## Columns

One row per Hanoi apartment listing (24 columns).

| Column | Meaning |
| --- | --- |
| `name` | Listing / unit title |
| `description` | Free-text listing description |
| `property_type_name` | Property type; always `Căn hộ chung cư` after the scope filter |
| `province_name` | Province/city; always `Hà Nội` |
| `district_name` | District |
| `ward_name` | Ward |
| `street_name` | Street |
| `project_name` | Building/project name; `NULL` when no project is named |
| `area` | Floor area in m² |
| `floor_count` | Number of floors (>99% missing) |
| `frontage_width` | Street frontage width in m (>99% missing) |
| `house_depth` | House depth in m (>99% missing) |
| `road_width` | Access-road width in m (>99% missing) |
| `bedroom_count` | Number of bedrooms |
| `bathroom_count` | Number of bathrooms |
| `price` | Asking price in VND |
| `house_direction` | Unit's facing direction (canonical directions + `Khác` / `Không rõ`) |
| `balcony_direction` | Balcony direction (same value set) |
| `published_at` | Listing publication timestamp |
| `published_year` | Publication year (derived) |
| `published_month` | Publication month (derived) |
| `published_day` | Publication day (derived) |
| `published_weekday` | English weekday name, e.g. `Wednesday` (derived) |
| `price_billion` | `price / 1e9` in billion VND; the model target |

Notes:

- `has_project` is not stored; `src/data.py` derives it as `project_name IS NOT NULL` (1/0).
- `floor_count`, `frontage_width`, `house_depth`, and `road_width` are kept in the
  data but are too sparse to use as model features.
- Model features are `area`, `bedroom_count`, `bathroom_count`, `district_name`,
  `house_direction`, `balcony_direction`, and `has_project`.

## Setup

Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python -m pytest                              # unit tests (tests/)
python -m src.data                            # print the processed table summary and split sizes
python -m src.train_all                       # train implemented models -> results/metrics.csv, results/models/
streamlit run app/app.py                      # the application (needs train_all output)
```

Rebuild the processed parquet (optional, since the parquet is committed). Downloading is the only
network step; cleaning is offline:

```bash
python scripts/download_raw.py         # fetch raw rows (fails if the cache exists)
python scripts/download_raw.py --force # replace an existing raw cache
python scripts/preprocess_full.py      # clean the cached raw rows -> data/processed/
```

Smoke test on a small subset (distinct `--name` keeps its raw cache separate):

```bash
python scripts/download_raw.py --shard 0 --limit 20000 --name sample_clean
python scripts/preprocess_full.py --name sample_clean --out-dir data/processed/_smoke
```

On Windows consoles, set `PYTHONIOENCODING=utf-8` before `python -m src.train_all`, because the
Vietnamese output otherwise fails with a cp1252 error.

## Models (one per member)

| File | Model | Owner | Status |
| --- | --- | --- | --- |
| `src/models/m1_ols.py` | OLS baseline, median-imputed numerics, one-hot categoricals, `has_project` (reference implementation) | L1-lead | done (test R² 0.732, RMSE 4.417 tỷ) |
| `src/models/m2_log_target.py` | Log-target OLS | L3-repro | TODO |
| `src/models/m3_poly.py` | Polynomial / interaction OLS | L3-improve | TODO |
| `src/models/m4_ridge.py` | Ridge (alpha by CV on train) | L1-app | TODO |
| `src/models/m5_lasso.py` | Lasso (feature selection) | L3-paper | TODO |

Rules for adding a model: copy `m1_ols.py`, define `NAME`, `DESCRIPTION`, `build_model()`;
predict price in tỷ VND; never touch the test set while tuning (use CV on the training set).
`SimpleImputer` belongs inside the model pipeline, fitted on the training split only.

## Layout

```
app/app.py                       Streamlit app (reads results/ and data/processed/)
scripts/download_raw.py          network step: fetch the scoped raw parquet (--force to replace)
scripts/preprocess_full.py       offline step: clean the cached raw parquet
scripts/fetch_data.py            legacy: downloads a raw CSV to data/raw/ (not used by the pipeline)
src/preprocess/                  pipeline: config, duck, direction, text, cleaning, checks, pipeline
src/data.py                      loads the processed parquet, derives has_project, shared split
src/evaluate.py                  MAE, MSE, RMSE, R², MAPE
src/models/                      one file per model (m1 implemented; m2–m5 TODO)
src/train_all.py                 trains all implemented models, writes results/
tests/                           pytest unit tests (direction, text, cleaning, checks, pipeline)
pytest.ini                       pytest configuration
requirements.txt                 pinned dependencies (includes pytest)
data/processed/                  processed parquet (committed); *.csv is gitignored (too large)
data/raw/                        scoped raw parquet cache (gitignored, written by download_raw.py)
data/.duckdb_tmp/                DuckDB spill directory (gitignored, recreated per run)
results/                         metrics.csv, models/*.joblib, figures/*.png
notebooks/01_eda.ipynb           EDA notebook (tasks 2–6 partly TODO; outputs predate the current data)
PREPROCESSING.md                 preprocessing rules and run instructions
```
