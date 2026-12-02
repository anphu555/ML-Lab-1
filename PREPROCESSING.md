# Preprocessing — Full Vietnam Real Estate Dataset

## Overview

`scripts/preprocess_full.py` preprocesses the **entire** `tinixai/vietnam-real-estates`
dataset (no province or property-type filter) and writes both Parquet and CSV.

- Source: 10 Parquet shards from the Hugging Face dataset repo
  `tinixai/vietnam-real-estates`, downloaded with `huggingface_hub`.
- Input size: **3,500,744 rows**, 19 columns, 5 property types, 63 provinces.
- Shards are downloaded once into the Hugging Face cache and reused on later
  runs; DuckDB reads the cached local files directly.
- Existing Hanoi apartment pipeline (`scripts/fetch_data.py`, `src/data.py`,
  models, app) is **not modified**.

## Requirements

- Python 3.11+
- Dependencies from `requirements.txt` (`duckdb`, `pandas`, `huggingface_hub`)
- Internet access to Hugging Face (not needed with `--local-files-only`)

```bash
pip install -r requirements.txt
```

## Hugging Face token

Downloads work without a token, but anonymous requests are rate-limited. Set a
read token to avoid HTTP 429 errors:

1. Create a read token at <https://huggingface.co/settings/tokens>.
2. Set it in the terminal that runs the script:

```powershell
$env:HF_TOKEN="hf_..."
```

Or persist it for new terminals:

```powershell
setx HF_TOKEN "hf_..."
```

`huggingface_hub` reads `HF_TOKEN` automatically. Never commit the token.

Shards are cached under `%USERPROFILE%\.cache\huggingface\hub` by default. Use
`--local-files-only` to run fully offline from that cache, or `--refresh-cache`
to force a fresh download.

## How to run

### Full dataset

```bash
python scripts/preprocess_full.py
```

Outputs:

- `data/processed/vietnam_real_estates_clean.parquet`
- `data/processed/vietnam_real_estates_clean.csv`

### Smoke test on a small subset

```bash
python scripts/preprocess_full.py --shard 0 --limit 20000 \
  --out-dir data/processed/_smoke --name sample_clean
```

Outputs:

- `data/processed/_smoke/sample_clean.parquet`
- `data/processed/_smoke/sample_clean.csv`

### Medium test (~500k rows)

```bash
python scripts/preprocess_full.py --limit 500000 \
  --out-dir data/processed/_medium --name sample_500k
```

### CLI options

| Option | Default | Meaning |
| --- | --- | --- |
| `--shard` | all 10 shards | Read only shard index `0`–`9` |
| `--limit` | no limit | Read only the first N input rows |
| `--out-dir` | `data/processed` | Output directory |
| `--name` | `vietnam_real_estates_clean` | Output filename stem |
| `--memory-limit` | `3GB` | DuckDB memory limit |
| `--threads` | `4` | DuckDB worker threads |
| `--temp-dir` | `data/.duckdb_tmp` | DuckDB spill directory |
| `--dedup` | `exact` | `exact` full-row dedup or `hash` dedup |
| `--repo-id` | `tinixai/vietnam-real-estates` | Hugging Face dataset repo |
| `--revision` | `main` | Dataset revision |
| `--local-files-only` | off | Use only shards already in the HF cache |
| `--refresh-cache` | off | Force re-download of selected shards |

`--limit` only limits the rows DuckDB reads. Unless `--shard` is also given,
all 10 shards are downloaded first, so use `--shard 0` for small tests.

## Processing order

1. Resolve/download the selected shards, then read the cached local files.
2. Normalize text fields.
3. Clean price.
4. Drop numeric outliers.
5. Normalize directions.
6. Parse `published_at` and add date parts.
7. Remove duplicate rows (`exact` by default, or `hash`).
8. Write Parquet, then generate CSV from the Parquet file.

## Preprocessing decisions

### Text fields

Fields: `name`, `description`, `property_type_name`, `province_name`,
`district_name`, `ward_name`, `street_name`, `project_name`.

- Trim leading/trailing whitespace.
- Collapse internal whitespace (including non-breaking spaces) to one space.
- Apply Unicode NFC normalization for consistent Vietnamese diacritics.
- Whitespace-only values become `NULL`.
- Preserve original wording and case; do not translate, abbreviate, or re-case.
- `province_name` and `property_type_name` are validated against known sets but
  **not remapped**.

### Price

- Cast with `try_cast(price AS DOUBLE)`.
- Kept in **đồng (VND), as-is** — no conversion to tỷ.
- Drop rows with null, empty, or `0` price.
- Do **not** cap or remove high prices.

### Numeric outliers

Drop a row when a **non-null** value is outside its valid range. Missing values
are kept (no imputation).

| Field | Valid range |
| --- | --- |
| `area` | 1 – 100,000 m² |
| `bedroom_count` | 0 – 20 |
| `bathroom_count` | 0 – 20 |
| `floor_count` | 1 – 100 |
| `frontage_width` | 0.5 – 500 m |
| `house_depth` | 0.5 – 500 m |
| `road_width` | 0.5 – 200 m |

These are broad "physically possible" limits, not statistical outlier fences.

### Direction normalization

Applies to both `house_direction` and `balcony_direction`.

- Null/empty -> `Không rõ`.
- Replace commas, dashes, slashes, semicolons, en/em dashes with spaces.
- Collapse whitespace and tokenize into `Đông`, `Tây`, `Nam`, `Bắc`.
- Output order: horizontal (`Đông`/`Tây`) first, then vertical (`Nam`/`Bắc`).
- If both `Đông` and `Tây`, or both `Nam` and `Bắc`, appear -> **drop the row**.
- Unknown tokens -> `Khác`.
- Apply to both columns; a row is dropped if either column is contrasting.

Examples:

| Input | Output |
| --- | --- |
| `Đông - Bắc` | `Đông Bắc` |
| `Bắc Đông` | `Đông Bắc` |
| `Đông, Nam` | `Đông Nam` |
| `Nam, Tây` | `Tây Nam` |
| `Tây - Nam` | `Tây Nam` |
| `Đông` | `Đông` |
| `Đông, Tây` | row dropped |
| `Nam, Bắc` | row dropped |
| `Đông Nam, Tây Bắc` | row dropped |
| `Tây, Tây Nam` | `Tây Nam` |
| null / empty | `Không rõ` |
| `Khác` | `Khác` |

The script runs a built-in self-test of these cases before processing.

### Dates

- `published_at` is parsed with `try_cast(published_at AS TIMESTAMP)`.
- Unparseable values become null.
- Added columns: `published_year`, `published_month`, `published_day`,
  `published_weekday` (English day name, e.g. `Wednesday`).

### Duplicates

- Default `--dedup exact`: remove **exact full-row duplicates** across all output
  columns.
- Optional `--dedup hash`: deduplicate on a 64-bit hash of the full row. This uses
  less memory but has a negligible, non-zero hash-collision risk.
- Runs **after** text normalization, price cleanup, numeric filtering, direction
  normalization, and date parsing, so rows that become identical after cleanup
  are also removed.

### Not done

- No numeric imputation.
- No `has_project` flag.
- No sparse-column dropping (`floor_count`, `house_depth`, `road_width`,
  `frontage_width` are kept).
- No price outlier capping/removal beyond missing/zero.
- No province or property-type filtering.

## Output schema

All 19 original columns are retained, plus four derived date columns:

`name`, `description`, `property_type_name`, `province_name`, `district_name`,
`ward_name`, `street_name`, `project_name`, `area`, `floor_count`,
`frontage_width`, `house_depth`, `road_width`, `bedroom_count`,
`bathroom_count`, `price`, `house_direction`, `balcony_direction`,
`published_at`, `published_year`, `published_month`, `published_day`,
`published_weekday`.

- `price` is `DOUBLE` in VND.
- `published_at` is a timestamp.
- Direction columns contain only the 8 canonical directions plus `Khác` /
  `Không rõ`.

## Cleaning log

The script prints row counts after each stage. Example smoke run:

```text
direction normalization self-test: OK
duckdb: memory_limit=3GB threads=4 temp_dir=...\data\.duckdb_tmp
resolving tinixai/vietnam-real-estates/shard_0000.parquet ...
  ...\hub\datasets--tinixai--vietnam-real-estates\snapshots\...\shard_0000.parquet
raw rows: 20,000 from 1 local shard(s)
after price cleanup: 19,410 (removed 590)
numeric outliers per field:
  area                     3
  bedroom_count           19
  bathroom_count          16
  floor_count              0
  frontage_width           2
  house_depth              0
  road_width               0
after numeric bounds: 19,386 (removed 24)
contrasting-direction rows:
  house_direction          0
  balcony_direction        0
  either                   0
after direction cleanup: 19,386 (removed 0)
after exact dedup: 19,386 (removed 0)
wrote ...\data\processed\_smoke\sample_clean.parquet (9.1 MB)
wrote ...\data\processed\_smoke\sample_clean.csv (18.4 MB)
final rows: 19,386
```

## Validation performed

### Smoke test (20,000 rows)

- Parquet and CSV both contain 19,386 rows.
- No null or zero `price`.
- No exact duplicate rows.
- All direction values are canonical (`Không rõ` included; no variants).
- No numeric values outside the configured ranges.
- Date parts are populated wherever `published_at` is present.

### Medium test (500,000 rows)

- Raw rows: 500,000 -> final rows: 471,056.
- Parquet and CSV both contain 471,056 rows.
- No null or zero `price`.
- No exact duplicate rows.
- All direction values are canonical.
- No numeric values outside the configured ranges.
- Date parts are populated wherever `published_at` is present.

## Memory / OOM notes

The first version of the script ran out of memory on the full dataset because
DuckDB used a 12.5 GiB limit on a machine with ~4.7 GiB free RAM and materialized
several full copies of the text-heavy data.

The current script avoids this by:

- Using `--memory-limit 3GB` by default (overridable).
- Spilling to `data/.duckdb_tmp` with `preserve_insertion_order = false`.
- Using 4 threads by default (overridable with `--threads`).
- Reading shards from the local Hugging Face cache, then running one streaming
  transform query instead of creating 7 full temp tables.
- Writing CSV from the local Parquet file instead of re-reading remote data.

If the full run still runs out of memory, try:

```bash
python scripts/preprocess_full.py --memory-limit 2GB --threads 2
```

or use the lower-memory hash dedup path:

```bash
python scripts/preprocess_full.py --dedup hash
```

## Notes

- The full CSV will be large (roughly twice the Parquet size); ensure enough
  disk space.
- Spill files under `data/.duckdb_tmp/` are safe to delete. The downloaded
  shards live in the Hugging Face cache and can be removed with
  `hf cache rm dataset/tinixai/vietnam-real-estates` if needed.
- Hugging Face may return HTTP 429. Wait for the retry window, set `HF_TOKEN`
  for a higher quota, or use `--local-files-only` when the shards are cached.
- Smoke/medium outputs under `data/processed/_smoke/` and
  `data/processed/_medium/` are safe to delete.
