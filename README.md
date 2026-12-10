# Lab 01 — Hanoi Apartment Price Prediction with Linear Regression

Predict the asking price (billion VND / `tỷ VND`) of Hanoi apartments for sale from floor area, bedrooms, bathrooms, district, and whether the listing belongs to a named project.

---

## Team Members

| Member Name | Student ID | Model | Status |
| --- | --- | --- | --- |
| Võ An Phú | 24127494 | M1 Baseline OLS | Done |
| Nguyễn Tuấn An | 24127011 | M2 Log-Log | Done |
| Nguyễn Hoàng Tiến | 24127308 | M3 Log-Log + Area × District Interaction | Done |
| Nguyễn Hải Nam | 24127088 | M4 Log-Log Polynomial | Done |
| Phạm Đinh Gia Khánh | 24127420 | M5 Log-Log Area-Room Interaction | Done |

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
- **Ready-made copies (raw + preprocessed CSV):** [Google Drive](https://drive.google.com/drive/folders/1_fKiX2rqM93x8zbQlRIE_bsNbHBYiUdp?usp=sharing). To skip the download/cleaning steps below, place the files at `dataset/raw/vietnam_real_estates_clean_raw.csv` and `dataset/processed/vietnam_real_estates_clean.csv`. The preprocessed CSV (111,402 rows) is also included in the submission under `dataset/`.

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
1. Select the 10 useful columns via `usecols` (dropping >99.8%-empty columns `floor_count`, `frontage_width`, `house_depth`, `road_width`, constant scope columns `property_type_name`/`province_name`, free-text `name`/`description`, and `balcony_direction`) and normalize text (Unicode NFC, whitespace collapse, zero-width/BOM stripping).
2. Remove rows with missing, unparseable, or `<= 0` price.
3. Enforce physical Hanoi apartment bounds (`area ∈ [15, 500]` m², `bedroom_count ∈ [1, 10]`, `bathroom_count ∈ [1, 10]`; `NULL` room counts are preserved for train-only imputation).
4. Filter unit price `price / area / 1e6 ∈ [5, 1000]` million VND/m² (before deduplication so price typos never overwrite valid older listings).
5. Canonicalize `house_direction` into 10 standard labels (`8` compass directions + `Không rõ` + `Khác`).
6. Deduplicate on the 8-attribute apartment key (case-insensitive on text fields), keeping the newest `published_at` (tie-break: higher price).
7. **[EDA 1]** Cast room counts to nullable integer (`Int64`) and compute `price_billion = price / 1e9`.
8. **[EDA 2]** Drop non-modeled columns (`ward_name`, `street_name`, `project_name`, `house_direction`, `published_at`, and duplicate `price`), run consistency checks, and write the 5-column processed CSV.

Smoke test on a small subset (uses a separate `--name` and output folder):

```bash
python data/download_raw.py --shard 0 --limit 20000 --name sample_clean
python data/preprocess.py --name sample_clean --out-dir dataset/processed/_smoke
```

### Dataset Schema (Processed CSV)

One row per cleaned Hanoi apartment listing (**5 columns** after EDA 1 cleaning and EDA 2 pruning; `ward_name`, `street_name`, `project_name`, and `house_direction` are still retained through step 6 for accurate deduplication before export):

| Column | Type | Description |
| --- | --- | --- |
| `district_name` | string | District in Hanoi |
| `area` | float | Floor area in m² (`[15, 500]`) |
| `bedroom_count` | Int64 | Number of bedrooms (`[1, 10]`, nullable) |
| `bathroom_count` | Int64 | Number of bathrooms (`[1, 10]`, nullable) |
| `price_billion` | float | **Modeling target:** `price / 1e9` in billion VND (`tỷ VND`) |

**Shared modeling contract ([data/loader.py](data/loader.py)):**
- Reads `dataset/processed/vietnam_real_estates_clean.csv` directly.
- Exposes the single shared **80/20 train/test split (`seed = 42`)** on 4 input features (`area`, `bedroom_count`, `bathroom_count`, `district_name`) and target `price_billion`.

---

## Workflow

### 1. Load & Inspect Data

```bash
# Print processed CSV shape, summary statistics, and train/test split sizes
python -m data.loader
```

### 2. Train Models

Open the notebook of each model in [src/training_notebook/](src/training_notebook) (`m1_baseline` … `m5_room_interaction`); each one fits the model, saves the weights to `src/weights/` and writes its row to `src/metrics.csv`. Requires the processed CSV from the Data section.

### 3. Evaluate & Run Post-Model Diagnostics

Training writes unified train/test metrics (**MAE, MSE, RMSE, R², MAPE%**) in billion VND to [src/metrics.csv](src/metrics.csv).

### 4. Run the Streamlit App

```bash
# Launch interactive price predictor & model comparison UI (requires trained weights in src/weights/ and src/metrics.csv)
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
│   ├── eda_raw.ipynb                  # Round 1: 4-layer EDA on raw CSV (303,589 × 19)
│   ├── eda_preprocessed.ipynb         # Round 2: 4-layer EDA on 11-col cleaned CSV (111,402 × 11)
│   ├── eda_preprocessed_2.ipynb       # Final EDA on pruned 5-col dataset for M1–M5 (111,402 × 5)
│   └── README.md                      # EDA folder guide
├── src/
│   ├── models/
│   │   ├── abstract.py                # BaseLinearRegressionModel abstract class
│   │   ├── m1_baseline.py             # Model 1: Baseline OLS
│   │   ├── m2_log_log.py              # Model 2: Log-Log OLS with Duan's Smearing
│   │   ├── m3_interaction.py          # Model 3: Log-Log + area × district interaction
│   │   ├── m4_polynomial.py           # Model 4: Log-Log Polynomial OLS (deg-2 log(area) + area × district) with Duan's Smearing
│   │   ├── m5_room_interaction.py     # Model 5: M4 + deg-2 and cross terms between log(area), bedroom, bathroom
│   │   └── README.md                  # Model architecture & guide for M4–M5
│   ├── training_notebook/             # Jupyter notebooks for training & evaluation
│   │   ├── m1_baseline.ipynb          # Train & evaluate M1
│   │   ├── m2_log_log.ipynb           # Train & evaluate M2
│   │   ├── m3_interaction.ipynb       # Train & evaluate M3
│   │   ├── m4_polynomial.ipynb        # Train & evaluate M4
│   │   └── m5_room_interaction.ipynb  # Train & evaluate M5
│   ├── weights/                       # Saved trained model artifacts (*.joblib)
│   ├── evaluate.py                    # Shared regression metrics (MAE, MSE, RMSE, R², MAPE%)
│   ├── metrics.csv                    # Train/test benchmark comparison table
│   ├── predictor.py                   # Prediction service layer (BaseLinearRegressionModel + weights)
│   └── app.py                         # Streamlit interactive price predictor
├── scripts/                           # generate_eda_report_assets.py: tables and figures for the EDA report
├── notebooks/                         # experiment_analysis.ipynb: post-model evaluation (figures for docs/4)
├── tests/                             # Pytest suite (preprocessing, models, app/predictor)
├── docs/                              # Report sections (1. data_preparation .. 5. app) & guides
├── submission/                        # Final submission: dataset/, source_code/, latex/ (report), requirements.txt
├── pytest.ini                         # Pytest configuration
├── requirements.txt                   # Pinned Python dependencies
└── README.md                          # Project overview (this file)
```
