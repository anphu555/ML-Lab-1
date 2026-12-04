# Lab 01 — Hanoi Apartment Price Prediction with Linear Regression

Predict the asking price (tỷ VND) of Hanoi apartments for sale from area, bedrooms,
bathrooms, district, house direction and whether the unit belongs to a named project.

## Data

- Source: [Tinix Vietnam Real Estate Listings 2025–2026](https://huggingface.co/datasets/tinixai/vietnam-real-estates)
  (TiniX AI, CC BY-NC 4.0), filtered to `province_name = Hà Nội`, `property_type_name = Căn hộ chung cư`.
- `data/preprocess/` works in two steps. `data/download_raw.py` fetches the scoped listings from
  the 10 remote shards into `dataset/raw/vietnam_real_estates_clean_raw.parquet` (~129 MB, gitignored);
  `data/preprocess_full.py` cleans that file offline into
  `dataset/processed/vietnam_real_estates_clean.parquet` (111,494 rows, gitignored, ~2.5 MB).
- `dataset/` is gitignored locally. To build or refresh the dataset from Hugging Face, run
  `python data/download_raw.py` followed by `python data/preprocess_full.py`.
- Price is VND. `price_billion` (= price / 1e9) is the modelling target. Rules are in `docs/PREPROCESSING.md`.
- `data/loader.py` reads the parquet, derives `has_project` (1 if `project_name` is set), and defines the
  **single shared 80/20 train/test split (seed 42)** that every model uses.

## Columns

One row per Hanoi apartment listing (13 columns).

| Column | Meaning |
| --- | --- |
| `property_type_name` | Property type; always `Căn hộ chung cư` after the scope filter |
| `province_name` | Province/city; always `Hà Nội` |
| `district_name` | District |
| `ward_name` | Ward |
| `street_name` | Street |
| `project_name` | Building/project name; `NULL` when no project is named (984 distinct values) |
| `area` | Floor area in m² |
| `bedroom_count` | Number of bedrooms |
| `bathroom_count` | Number of bathrooms |
| `price` | Asking price in VND |
| `house_direction` | Unit's facing direction (canonical directions + `Khác` / `Không rõ`) |
| `published_at` | Listing publication timestamp, kept as raw text |
| `price_billion` | `price / 1e9` in billion VND; the model target |

Notes:

- `has_project` is not stored; `data/loader.py` derives it as `project_name IS NOT NULL` (1/0).
- `floor_count` and `balcony_direction` are removed.
- Model features are `area`, `bedroom_count`, `bathroom_count`, `district_name`,
  `house_direction`, and `has_project`.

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
python -m data.loader                         # print the processed table summary and split sizes
python eda/pre_model_check.py                 # run pre-model EDA checks -> eda/output/figures/pre_model/
python -m src.train_all                       # train implemented models -> src/metrics.csv, src/weights/
python -m src.post_model_check --model m1_ols # post-model residual diagnostics -> eda/output/
streamlit run src/app.py                      # the application (needs train_all output)
```

Rebuild the processed parquet locally (downloading is the only network step; cleaning is offline):

```bash
python data/download_raw.py         # fetch raw rows (fails if the cache exists)
python data/download_raw.py --force # replace an existing raw cache
python data/preprocess_full.py      # clean the cached raw rows -> dataset/processed/
```

Smoke test on a small subset (distinct `--name` keeps its raw cache separate):

```bash
python data/download_raw.py --shard 0 --limit 20000 --name sample_clean
python data/preprocess_full.py --name sample_clean --out-dir dataset/processed/_smoke
```

On Windows consoles, set `PYTHONIOENCODING=utf-8` (or run `python -X utf8 ...`) before `python -m src.train_all`,
because the Vietnamese output otherwise fails with a cp1252 error.

## Models (one per member)

| File | Model | Owner | Status |
| --- | --- | --- | --- |
| `src/models/m1_ols.py` | OLS baseline, median-imputed numerics, one-hot categoricals, `has_project` (reference implementation) | L1-lead | done (test R² 0.772, RMSE 5.100 tỷ) |
| `src/models/m2_log_target.py` | Log-target OLS | L3-repro | TODO |
| `src/models/m3_poly.py` | Polynomial / interaction OLS | L3-improve | TODO |
| `src/models/m4_ridge.py` | Ridge (alpha by CV on train) | L1-app | TODO |
| `src/models/m5_lasso.py` | Lasso (feature selection) | L3-paper | TODO |

Rules for adding a model: copy `m1_ols.py`, define `NAME`, `DESCRIPTION`, `build_model()`;
predict price in tỷ VND; never touch the test set while tuning (use CV on the training set).
`SimpleImputer` belongs inside the model pipeline, fitted on the training split only.

## Layout

```
dataset/                         gitignored local data (raw/, processed/, .duckdb_tmp/)
data/
  loader.py                      loads dataset/processed/*.parquet, derives has_project, shared split
  download_raw.py                network step: fetch the scoped raw parquet (--force to replace)
  preprocess_full.py             offline step: clean the cached raw parquet
  fetch_data.py                  legacy: downloads a raw CSV to dataset/raw/ (not used by the pipeline)
  preprocess/                    pipeline: config, duck, direction, text, cleaning, checks, pipeline
eda/
  01_eda.ipynb                   EDA notebook (categorical & target analysis)
  02_pre_model_check.ipynb       pre-model dataset check notebook
  pre_model_check.py             CLI runner for 02_pre_model_check.ipynb
  output/                        figures/, pre_model & post_model reports/metrics
src/
  app.py                         Streamlit app (reads src/metrics.csv, src/weights/, dataset/processed/)
  evaluate.py                    MAE, MSE, RMSE, R², MAPE
  train_all.py                   trains all implemented models, writes src/metrics.csv & src/weights/
  post_model_check.py            post-model Gauss-Markov & residual diagnostics
  metrics.csv                    train/test metrics comparison table
  models/                        one file per model (m1 implemented; m2–m5 TODO)
  weights/                       saved model weights (*.joblib)
tests/                           pytest unit tests (direction, text, cleaning, checks, pipeline)
docs/                            1. data_preparation/, 2. eda/, 3. models/, 4. experiment_analysis/, *.md
pytest.ini                       pytest configuration
requirements.txt                 pinned dependencies (includes pytest)
```
