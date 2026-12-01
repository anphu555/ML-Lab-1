# Lab 01 — Hanoi Apartment Price Prediction with Linear Regression

Predict the asking price (tỷ VND) of Hanoi apartments for sale from area, bedrooms,
bathrooms, district, directions and whether the unit belongs to a named project.

## Data

- Source: [Tinix Vietnam Real Estate Listings 2025–2026](https://huggingface.co/datasets/tinixai/vietnam-real-estates)
  (TiniX AI, CC BY-NC 4.0), filtered to `province_name = Hà Nội`, `property_type_name = Căn hộ chung cư`.
- `scripts/fetch_data.py` downloads the subset (303,589 listings → `data/raw/`, not committed).
- `src/data.py` cleans it (148,431 rows after cleaning and de-duplication → `data/processed/`, committed)
  and defines the **single shared 80/20 train/test split (seed 42)** that every model uses.

## Setup

Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/fetch_data.py     # only needed to rebuild from the raw source
python -m src.data               # clean + print the cleaning log
python -m src.train_all          # train all implemented models → results/metrics.csv
streamlit run app/app.py         # the application
```

## Models (one per member)

| File | Model | Owner | Status |
| --- | --- | --- | --- |
| `src/models/m1_ols.py` | OLS baseline (reference implementation) | L1-lead | done (test R² 0.720) |
| `src/models/m2_log_target.py` | Log-target OLS | L3-repro | TODO |
| `src/models/m3_poly.py` | Polynomial / interaction OLS | L3-improve | TODO |
| `src/models/m4_ridge.py` | Ridge (alpha by CV on train) | L1-app | TODO |
| `src/models/m5_lasso.py` | Lasso (feature selection) | L3-paper | TODO |

Rules for adding a model: copy `m1_ols.py`, define `NAME`, `DESCRIPTION`, `build_model()`;
predict price in tỷ VND; never touch the test set while tuning (use CV on the training set).

## Layout

```
scripts/fetch_data.py   download subset from Hugging Face
src/data.py             cleaning + shared split
src/evaluate.py         MAE, MSE, RMSE, R², MAPE
src/models/             one file per model
src/train_all.py        trains everything, writes results/
app/app.py              Streamlit app
notebooks/              EDA and per-model analysis
```
