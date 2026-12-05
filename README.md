# Lab 01 — Hanoi Apartment Price Prediction with Linear Regression

Predict the asking price (billion VND / `tỷ VND`) of Hanoi apartments for sale from floor area, bedrooms, bathrooms, district, house direction, and whether the listing belongs to a named project.

---

## Team Members

| Role | Member Name | Student ID | Model / Responsibility | Status |
| --- | --- | --- | --- | --- |
| `L1-lead` | _TBD_ | _TBD_ | [m1_ols.py](src/models/m1_ols.py) — OLS baseline (reference implementation) | Done |
| `L3-repro` | _TBD_ | _TBD_ | [m2_log_target.py](src/models/m2_log_target.py) — Log-target OLS (with `log(area)`, `log1p(rooms)`, Duan smearing) | Done |
| `L3-improve` | _TBD_ | _TBD_ | [m3_poly.py](src/models/m3_poly.py) — Polynomial / interaction OLS (`area × district`) | TODO |
| `L1-app` | _TBD_ | _TBD_ | [m4_ridge.py](src/models/m4_ridge.py) — Ridge regression (alpha via Train CV) & [app.py](src/app.py) | TODO |
| `L3-paper` | _TBD_ | _TBD_ | [m5_lasso.py](src/models/m5_lasso.py) — Lasso regression (feature selection via Train CV) | TODO |

> **Modeling rules:** copy `m1_ols.py`'s interface (`NAME`, `DESCRIPTION`, `build_model()`); output predictions in billion VND (`tỷ VND`); fit imputers, encoders, scalers, and hyperparameters on the training split only (never touch the test split while tuning).

---

## Setup

Requires **Python 3.11+**.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows (PowerShell): .venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt
```

*(Optional, for downloading raw shards from Hugging Face without HTTP 429 rate limits)*:

```powershell
$env:HF_TOKEN="hf_..."             # Linux/macOS: export HF_TOKEN="hf_..."
```

---

## Data

### Source

- **Original dataset:** [Tinix Vietnam Real Estate Listings 2025–2026](https://huggingface.co/datasets/tinixai/vietnam-real-estates) (TiniX AI, CC BY-NC 4.0) — 10 remote Parquet shards (~3.5M nationwide listings).
- **Scope filter:** Hanoi apartments only (`province_name = 'Hà Nội'` and `property_type_name = 'Căn hộ chung cư'`).
- Local `dataset/` files are gitignored (`dataset/raw/` and `dataset/processed/`).

### Building the Dataset

Dataset construction is split into two lightweight steps: **DuckDB (`httpfs`) is used exclusively for downloading remote Parquet shards to CSV**, while **preprocessing and data loading are 100% pure `pandas` on CSV**.

```bash
# Step 1 (network — DuckDB httpfs): stream remote HF Parquet shards -> raw CSV
python data/download_raw.py           # writes dataset/raw/vietnam_real_estates_clean_raw.csv
python data/download_raw.py --force   # overwrite an existing raw CSV

# Step 2 (offline — pure pandas): clean raw CSV -> processed CSV
python data/preprocess.py             # writes dataset/processed/vietnam_real_estates_clean.csv
```

Cleaning steps applied in order by [data/preprocess.py](data/preprocess.py) (see [docs/PREPROCESSING.md](docs/PREPROCESSING.md) for full details):
1. Select the 12 modeling/metadata columns via `usecols` (dropping >99.8%-empty columns `floor_count`, `frontage_width`, `house_depth`, `road_width`, free-text `name`/`description`, and `balcony_direction`) and normalize text (Unicode NFC, whitespace collapse, zero-width/BOM stripping).
2. Remove rows with missing, unparseable, or `<= 0` price.
3. Enforce physical Hanoi apartment bounds (`area ∈ [15, 500]` m², `bedroom_count ∈ [1, 10]`, `bathroom_count ∈ [1, 10]`; `NULL` room counts are preserved for train-only imputation).
4. Filter unit price `price / area / 1e6 ∈ [5, 1000]` million VND/m² (before deduplication so price typos never overwrite valid older listings).
5. Canonicalize `house_direction` into 10 standard labels (`8` compass directions + `Không rõ` + `Khác`).
6. Deduplicate on the 10-attribute apartment key (case-insensitive on text fields), keeping the newest `published_at` (tie-break: higher price).
7. Cast room counts to nullable integer (`Int64`), compute `price_billion = price / 1e9`, run full consistency checks, and write the processed CSV.

Smoke test on a small subset (uses a separate `--name` and output folder):

```bash
python data/download_raw.py --shard 0 --limit 20000 --name sample_clean
python data/preprocess.py --name sample_clean --out-dir dataset/processed/_smoke
```

### Dataset Schema (Processed CSV)

One row per cleaned Hanoi apartment listing (13 columns):

| Column | Type | Description |
| --- | --- | --- |
| `property_type_name` | string | Property type; constant `Căn hộ chung cư` after scope filtering |
| `province_name` | string | City/province; constant `Hà Nội` after scope filtering |
| `district_name` | string | District in Hanoi |
| `ward_name` | string | Ward (may be empty) |
| `street_name` | string | Street (may be empty) |
| `project_name` | string | Building/project name; empty when unnamed |
| `area` | float | Floor area in m² (`[15, 500]`) |
| `bedroom_count` | Int64 | Number of bedrooms (`[1, 10]`, nullable) |
| `bathroom_count` | Int64 | Number of bathrooms (`[1, 10]`, nullable) |
| `price` | float | Asking price in VND (`> 0`) |
| `house_direction` | string | Canonical facing direction (`8` directions + `Khác` / `Không rõ`) |
| `published_at` | string | Raw ISO-8601 listing timestamp |
| `price_billion` | float | **Modeling target:** `price / 1e9` in billion VND (`tỷ VND`) |

**Shared modeling contract ([data/loader.py](data/loader.py)):**
- Reads `dataset/processed/vietnam_real_estates_clean.csv` directly and derives `has_project = project_name.notna().astype(int)`.
- Exposes the single shared **80/20 train/test split (`seed = 42`)** on 6 input features (`area`, `bedroom_count`, `bathroom_count`, `district_name`, `house_direction`, `has_project`) and target `price_billion`.

---

## Workflow

> **Windows note:** if Vietnamese text triggers a `cp1252` console encoding error, prefix commands with `python -X utf8 ...` (or set `PYTHONIOENCODING=utf-8`).

### 1. Load & Inspect Data

```bash
# Print processed CSV shape, summary statistics, and train/test split sizes
python -m data.loader

# Optional: run pre-model EDA checks -> eda/output/pre_model_report.md & figures/pre_model/
python eda/pre_model_check.py
```

### 2. Train Models

```bash
# Train all implemented models -> updates src/metrics.csv & src/weights/<module>.joblib
python -m src.train_all

# Train a single model and update only its row in src/metrics.csv
python -m src.train_all --model m2_log_target
```

### 3. Evaluate & Run Post-Model Diagnostics

Training writes unified train/test metrics (**MAE, MSE, RMSE, R², MAPE%**) in billion VND to [src/metrics.csv](src/metrics.csv). To run full Gauss–Markov residual diagnostics, Leverage, Cook's Distance, and price-segment error slices:

```bash
# Diagnose one model -> eda/output/post_model_<module>_report.md & figures/post_model/
python -m src.post_model_check --model m2_log_target

# Diagnose all implemented models
python -m src.post_model_check --model all
```

### 4. Run the Streamlit App

```bash
# Launch interactive price predictor & model comparison UI (requires train_all outputs)
streamlit run src/app.py
```

### 5. Run Unit Tests

```bash
python -m pytest
```

---

## Project Structure

```text
ML-Lab-1/
├── data/
│   ├── utils.py                       # Shared constants, normalize_text, normalize_direction (pure Python)
│   ├── download_raw.py                # Network step (DuckDB httpfs only): HF Parquet shards -> raw CSV
│   ├── preprocess.py                  # Offline step (pure pandas): raw CSV -> 7-stage cleaning -> clean CSV
│   ├── loader.py                      # Pure pandas loader for processed CSV + shared 80/20 split (seed=42)
│   └── README.md                      # Data module quick reference
├── dataset/                           # Gitignored local data (raw/, processed/, .duckdb_tmp/)
├── eda/
│   ├── eda.ipynb                      # 4-layer EDA on raw CSV (Schema, Univariate, Bivariate, Business Lens)
│   ├── 01_eda.ipynb                   # Categorical & target analysis notebook
│   ├── 02_pre_model_check.ipynb       # Pre-model statistical checks on processed dataset
│   ├── pre_model_check.py             # CLI runner for 02_pre_model_check.ipynb
│   └── output/                        # Generated EDA figures, JSON metrics, and Markdown reports
├── src/
│   ├── models/
│   │   ├── m1_ols.py                  # Model 1: OLS baseline (implemented)
│   │   ├── m2_log_target.py           # Model 2: Log-target OLS + Duan smearing (implemented)
│   │   ├── m3_poly.py                 # Model 3: Polynomial / interaction OLS (TODO)
│   │   ├── m4_ridge.py                # Model 4: Ridge regression (TODO)
│   │   └── m5_lasso.py                # Model 5: Lasso feature selection (TODO)
│   ├── weights/                       # Saved trained model artifacts (*.joblib)
│   ├── evaluate.py                    # Shared regression metrics (MAE, MSE, RMSE, R², MAPE%)
│   ├── train_all.py                   # CLI trainer (--model all|<name>) -> src/metrics.csv & weights
│   ├── post_model_check.py            # Post-model Gauss–Markov & influence diagnostics
│   ├── metrics.csv                    # Train/test benchmark comparison table
│   └── app.py                         # Streamlit interactive price predictor
├── tests/
│   ├── factories.py                   # Synthetic raw DataFrame factory for tests
│   ├── test_data_utils.py             # Unit tests for text & direction normalization
│   ├── test_preprocess.py             # Unit tests for 7-stage cleaning, validation, CSV I/O & loader
│   ├── test_m2_log_target.py          # Unit tests for Model 2 pipeline & post_model_check compatibility
│   └── test_train_all.py              # Unit tests for train_all CLI & metrics merging
├── docs/                              # Report sections (1. data_preparation .. 4. experiment_analysis) & guides
├── pytest.ini                         # Pytest configuration
├── requirements.txt                   # Pinned Python dependencies
└── README.md                          # Project overview (this file)
```
