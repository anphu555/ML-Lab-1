# Preprocessing — Hanoi Apartments

## Overview

`scripts/preprocess_full.py` preprocesses the **Hanoi apartment** subset of the
`tinixai/vietnam-real-estates` dataset and writes both Parquet and CSV.

- Source: 10 remote Parquet shards from Hugging Face, read with DuckDB `httpfs`.
- Input size: **3,500,744 rows**, 19 columns, 5 property types, 63 provinces.
- Scope: only rows with `province_name = 'Hà Nội'` and
  `property_type_name = 'Căn hộ chung cư'` are kept.
- The scoped input is cached once at `data/.duckdb_tmp/raw_cache.parquet` so the
  cleaning passes do not re-download the remote dataset.
- Existing Hanoi apartment pipeline (`scripts/fetch_data.py`, `src/data.py`,
  models, app) is **not modified**.

## Requirements

- Python 3.11+
- Dependencies from `requirements.txt` (`duckdb`, `pandas`)
- Internet access to Hugging Face

```bash
pip install -r requirements.txt
```

## Hugging Face token

Anonymous requests to the Hugging Face API are rate-limited and can return
HTTP 429. Set a read token to use an authenticated quota:

1. Create a read token at <https://huggingface.co/settings/tokens>.
2. Set it in the terminal that runs the script:

```powershell
$env:HF_TOKEN="hf_..."
```

Or persist it for new terminals (open a new terminal afterwards):

```powershell
setx HF_TOKEN "hf_..."
```

The script reads `HF_TOKEN` and sends it as a `Bearer` header to
`huggingface.co` through a temporary, in-memory DuckDB HTTP secret. The token
is not printed or saved to disk. Never commit the token.

## Scope

The filter is applied after text normalization and before the raw cache:

```sql
WHERE province_name = 'Hà Nội'
  AND property_type_name = 'Căn hộ chung cư'
```

Only the matching Hanoi apartment rows are cached, cleaned, and written.

## How to run

### Full run (all shards, Hanoi scope)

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

### Medium test (~500k input rows, scoped to Hanoi apartments)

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
| `--temp-dir` | `data/.duckdb_tmp` | DuckDB spill/cache directory |
| `--dedup` | `exact` | `exact` full-row dedup or `hash` dedup |

`--limit` limits the rows read before the scope filter. Use `--shard 0` for
small tests.

## Processing order

1. Read remote shards, apply the Hanoi apartment scope, and cache the result.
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
| `floor_count` | 1 – 100 |
| `road_width` | 0.5 – 200 m |

`bedroom_count`, `bathroom_count`, `frontage_width`, and `house_depth` are not
range-checked because their values could not be verified. They are kept as-is.

These are broad "physically possible" limits, not statistical outlier fences.

### Direction normalization

Applies to both `house_direction` and `balcony_direction`.

- Null/empty -> `Không rõ`.
- Replace commas, dashes, slashes, semicolons, en/em dashes with spaces.
- Collapse whitespace and tokenize into `Đông`, `Tây`, `Nam`, `Bắc`.
- Output order: horizontal (`Đông`/`Tây`) first, then vertical (`Nam`/`Bắc`).
- If both `Đông` and `Tây`, or both `Nam` and `Bắc`, appear -> `Không rõ`.
- Unknown tokens -> `Khác`.
- Apply to both columns; contrasting values are replaced, not dropped.

Examples:

| Input | Output |
| --- | --- |
| `Đông - Bắc` | `Đông Bắc` |
| `Bắc Đông` | `Đông Bắc` |
| `Đông, Nam` | `Đông Nam` |
| `Nam, Tây` | `Tây Nam` |
| `Tây - Nam` | `Tây Nam` |
| `Đông` | `Đông` |
| `Đông, Tây` | `Không rõ` |
| `Nam, Bắc` | `Không rõ` |
| `Đông Nam, Tây Bắc` | `Không rõ` |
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

- Duplicate key: 17 attributes (`name`, `description`, `property_type_name`,
  `province_name`, `district_name`, `ward_name`, `street_name`, `project_name`,
  `area`, `floor_count`, `frontage_width`, `house_depth`, `road_width`,
  `bedroom_count`, `bathroom_count`, `house_direction`, `balcony_direction`).
  NULLs compare equal. `price` and `published_at` are not in the key.
- Rows that share the key are collapsed to the one with the newest
  `published_at` (ties: higher price). The count of key groups and of groups with
  conflicting prices is logged.
- Runs after cleaning, so rows that become identical after normalization are also removed.

### Price rules

- `price` must be a positive number: NULL, unparseable and `<= 0` rows are removed.
- Price per m² (`price / area / 1e6`, million VND per m²) must lie in **[5, 1000]**,
  inclusive. The upper bound sits just above the top of the Grand Hanoi resale
  range (488-888 mVND/m²); the lower bound removes implausibly cheap entries.
- `price_billion = price / 1e9` is the modelling target.

### Derived feature

- `has_project` (binary, 0/1) is derived in `src/data.py` as
  `project_name IS NOT NULL`. It is not stored in the processed table.

### Not done

- No numeric imputation in preprocessing (models impute with `SimpleImputer`, fitted on train).
- No sparse-column dropping (`floor_count`, `house_depth`, `road_width`,
  `frontage_width` are kept).
- No price cap in billions (the price/m² bound handles impossible values).
- No filtering beyond the Hanoi apartment scope.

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
caching scoped input to ...\data\.duckdb_tmp\raw_cache.parquet ...
scoped rows: 1,563 (Hanoi apartments, 0.7 MB cache)
after price cleanup: 1,496 (removed 67)
numeric outliers per field:
  area                     0
  floor_count              0
  road_width               0
after numeric bounds: 1,496 (removed 0)
after direction normalization: no rows dropped
after exact dedup: 1,496 (removed 0)
wrote ...\data\processed\_smoke\sample_clean.parquet (0.7 MB)
wrote ...\data\processed\_smoke\sample_clean.csv (1.5 MB)
final rows: 1,496
```

## Validation performed

### Smoke test (20,000 input rows -> 1,563 scoped -> 1,496 final)

- Parquet and CSV both contain 1,496 rows.
- All rows match the Hanoi apartment scope.
- No null or zero `price`.
- No exact duplicate rows.
- All direction values are canonical (`Không rõ` included; no variants).
- Contrasting directions normalize to `Không rõ`, not a dropped row.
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
- Caching the scoped input once, then running one streaming transform query
  instead of creating 7 full temp tables.
- Writing CSV from the local Parquet file instead of re-reading remote data.

If the full run still runs out of memory, try:

```bash
python scripts/preprocess_full.py --memory-limit 2GB --threads 2
```

(The `--dedup` option was removed; duplicates are always handled by the 17-attribute key.)

## Notes

- The full CSV will be large (roughly twice the Parquet size); ensure enough
  disk space.
- The raw cache and spill files under `data/.duckdb_tmp/` are safe to delete.
- Hugging Face may rate-limit repeated remote reads. Use `--shard` and `--limit`
  for testing. On HTTP 429, wait for the `retryAfter` period shown in the error,
  then rerun with `HF_TOKEN` set.
- Smoke/medium outputs under `data/processed/_smoke/` and
  `data/processed/_medium/` are safe to delete.
