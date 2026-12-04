# `data/` — Dataset Fetching, Preprocessing & Loading

This package handles fetching raw Hanoi apartment listings from Hugging Face (`tinixai/vietnam-real-estates`), cleaning and validating them offline with DuckDB, and providing the shared 80/20 train/test split for all models.

All generated data artifacts are stored under the gitignored `dataset/` directory (`dataset/raw/`, `dataset/processed/`, `dataset/.duckdb_tmp/`).

## Contents

| Path | Role |
| --- | --- |
| `download_raw.py` | Network step: queries the 10 remote parquet shards (`province_name = 'Hà Nội'`, `property_type_name = 'Căn hộ chung cư'`), caches `dataset/raw/<name>_raw.parquet`, and extracts `dataset/raw/<name>_raw.csv`. Supports `--force`, `--shard`, `--limit`, `--name`, `--raw-dir`, `--temp-dir`, `--memory-limit`, `--threads`, and optional `HF_TOKEN`. |
| `preprocess_full.py` | Offline step: cleans the cached raw parquet and writes `dataset/processed/<name>.parquet` and `.csv` (requires `download_raw.py` first). |
| `loader.py` | Reads `dataset/processed/vietnam_real_estates_clean.parquet`, derives `has_project`, exposes `NUMERIC`, `CATEGORICAL`, `BINARY`, `FEATURES`, `TARGET`, `DIRECTIONS`, and provides `load_clean()` and `load_split()` (80/20 split, `seed=42`). |
| `preprocess/` | Core DuckDB cleaning pipeline: `config.py`, `duck.py`, `direction.py`, `text.py`, `cleaning.py`, `checks.py`, `pipeline.py`. |

## Quick Start

Run commands from the repository root:

```bash
# 1. Inspect the processed dataset and shared train/test split
python -m data.loader

# 2. Rebuild the processed parquet from Hugging Face (optional if already present locally)
python data/download_raw.py           # network step (use --force to overwrite cache)
python data/preprocess_full.py        # offline cleaning -> dataset/processed/

# 3. Smoke test on a small subset (separate raw cache and output folder)
python data/download_raw.py --shard 0 --limit 20000 --name sample_clean
python data/preprocess_full.py --name sample_clean --out-dir dataset/processed/_smoke

# 4. Run preprocessing unit tests
python -m pytest
```

For detailed cleaning bounds, duplicate keys, consistency checks, and CLI flags, see [docs/PREPROCESSING.md](../docs/PREPROCESSING.md).
