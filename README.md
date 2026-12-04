# Lab 01 — Hanoi Apartment Price Prediction with Linear Regression

Predict the asking price (tỷ VND) of Hanoi apartments for sale from area, bedrooms,
bathrooms, district, directions and whether the unit belongs to a named project.

## Data

- Source: [Tinix Vietnam Real Estate Listings 2025–2026](https://huggingface.co/datasets/tinixai/vietnam-real-estates)
  (TiniX AI, CC BY-NC 4.0), filtered to `province_name = Hà Nội`, `property_type_name = Căn hộ chung cư`.
- `src/preprocess/` cleans the scoped listings (run by `scripts/preprocess_full.py`, which reads the
  10 remote shards over the network). Output: `data/processed/vietnam_real_estates_clean.parquet`,
  243,458 rows, committed to the repo (~99 MB).
- Price is VND. `price_billion` (= price / 1e9) is the modelling target. Rules are in `PREPROCESSING.md`.
- `src/data.py` reads the parquet, derives `has_project` (1 if `project_name` is set), and defines the
  **single shared 80/20 train/test split (seed 42)** that every model uses.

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

Rebuild the processed parquet (needs network access to Hugging Face; optional, since the parquet is committed):

```bash
python scripts/preprocess_full.py                                   # full run, ~all 10 shards
python scripts/preprocess_full.py --shard 0 --limit 20000 \
    --out-dir data/processed/_smoke --name sample_clean             # smoke test (writes to a gitignored folder)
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
scripts/preprocess_full.py       CLI for the preprocessing pipeline
scripts/fetch_data.py            legacy: downloads a raw CSV to data/raw/ (not used by the pipeline)
src/preprocess/                  pipeline: config, direction, text, cleaning, checks, pipeline
src/data.py                      loads the processed parquet, derives has_project, shared split
src/evaluate.py                  MAE, MSE, RMSE, R², MAPE
src/models/                      one file per model (m1 implemented; m2–m5 TODO)
src/train_all.py                 trains all implemented models, writes results/
tests/                           pytest unit tests (direction, text, cleaning, checks)
pytest.ini                       pytest configuration
requirements.txt                 pinned dependencies (includes pytest)
data/processed/                  processed parquet (committed); *.csv is gitignored (too large)
data/.duckdb_tmp/                DuckDB spill and raw cache (gitignored, recreated per run)
results/                         metrics.csv, models/*.joblib, figures/*.png
notebooks/01_eda.ipynb           EDA notebook (tasks 2–6 partly TODO; outputs predate the current data)
PREPROCESSING.md                 preprocessing rules and run instructions
```
