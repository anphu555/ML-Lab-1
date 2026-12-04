# Preprocessing — Hanoi Apartments

## Overview

Preprocessing the **Hanoi apartment** subset of the
`tinixai/vietnam-real-estates` dataset is split into two scripts:

- `scripts/download_raw.py` (network): fetch the scoped rows to
  `data/raw/<name>_raw.parquet` (gitignored, ~129 MB for the full run). It never
  overwrites an existing cache unless `--force` is passed.
- `scripts/preprocess_full.py` (offline): clean the cached raw parquet and write
  both Parquet and CSV. It fails with a hint if the raw file is missing.

- Source: 10 remote Parquet shards from Hugging Face, read with DuckDB `httpfs`.
- Input size: **3,500,744 rows**, 19 columns, 5 property types, 63 provinces.
- Scope: only rows with `province_name = 'Hà Nội'` and
  `property_type_name = 'Căn hộ chung cư'` are kept.
- `src/data.py` reads only the processed parquet; it never downloads.
  `scripts/fetch_data.py` is legacy and not part of this pipeline.

## Requirements

- Python 3.11+
- Dependencies from `requirements.txt` (`duckdb`, `pandas`)
- Internet access to Hugging Face (download step only)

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

`download_raw.py` reads `HF_TOKEN` and sends it as a `Bearer` header to
`huggingface.co` through a temporary, in-memory DuckDB HTTP secret. The token
is not printed or saved to disk. Never commit the token.

## Scope

The scope filter normalizes `province_name` and `property_type_name` (NFC,
whitespace collapse) before comparing, and runs before the raw cache is written:

```sql
WHERE province_name = 'Hà Nội'
  AND property_type_name = 'Căn hộ chung cư'
```

Only the matching Hanoi apartment rows are cached, cleaned, and written.

## How to run

Two steps: download once (network), then clean (offline, repeatable).

### 1. Download the raw rows

```bash
python scripts/download_raw.py           # fails if the cache already exists
python scripts/download_raw.py --force   # replace an existing cache
```

Output: `data/raw/vietnam_real_estates_clean_raw.parquet`.

### 2. Clean the raw rows

```bash
python scripts/preprocess_full.py
```

The script reads the raw parquet (no network) and writes:

- `data/processed/vietnam_real_estates_clean.parquet`
- `data/processed/vietnam_real_estates_clean.csv`

If the raw file is missing it stops with a message telling you to run
`download_raw.py`.

### Smoke test on a small subset

Download and clean with the same `--name` so they point at the same raw cache:

```bash
python scripts/download_raw.py --shard 0 --limit 20000 --name sample_clean
python scripts/preprocess_full.py --name sample_clean --out-dir data/processed/_smoke
```

Outputs:

- `data/processed/_smoke/sample_clean.parquet`
- `data/processed/_smoke/sample_clean.csv`

### Medium test (~500k input rows, scoped to Hanoi apartments)

```bash
python scripts/download_raw.py --limit 500000 --name sample_500k
python scripts/preprocess_full.py --name sample_500k --out-dir data/processed/_medium
```

### CLI options

`scripts/download_raw.py`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--shard` | all 10 shards | Read only shard index `0`–`9` |
| `--limit` | no limit | Read only the first N input rows |
| `--name` | `vietnam_real_estates_clean` | Raw filename stem |
| `--raw-dir` | `data/raw` | Where `<name>_raw.parquet` is cached |
| `--force` | off | Replace an existing raw cache |
| `--memory-limit` | `3GB` | DuckDB memory limit |
| `--threads` | `4` | DuckDB worker threads |
| `--temp-dir` | `data/.duckdb_tmp` | DuckDB spill directory |

`--limit` limits the rows read before the scope filter. Use `--shard 0` for
small tests.

`scripts/preprocess_full.py`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--out-dir` | `data/processed` | Output directory |
| `--name` | `vietnam_real_estates_clean` | Filename stem; must match the downloaded raw cache |
| `--raw-dir` | `data/raw` | Where `<name>_raw.parquet` is read from |
| `--memory-limit` | `3GB` | DuckDB memory limit |
| `--threads` | `4` | DuckDB worker threads |
| `--temp-dir` | `data/.duckdb_tmp` | DuckDB spill directory |

## Processing order

1. `download_raw.py`: read remote shards, apply the Hanoi apartment scope, and
   write `data/raw/<name>_raw.parquet` (requires `--force` to replace it).
2. `preprocess_full.py`: read that raw parquet and normalize text fields.
3. Clean price.
4. Drop numeric outliers.
5. Normalize directions.
6. Parse `published_at` and add date parts.
7. Remove duplicates by the 17-attribute key (keep newest `published_at`).
8. Write Parquet, then generate CSV from the Parquet file.

## Preprocessing decisions

### Text fields

Fields: `name`, `description`, `property_type_name`, `province_name`,
`district_name`, `ward_name`, `street_name`, `project_name`.

- Trim leading/trailing whitespace.
- Collapse internal whitespace (including non-breaking spaces) to one space.
- Apply Unicode NFC normalization for consistent Vietnamese diacritics.
- Remove zero-width/BOM characters; keep emoji, placeholders (e.g. `[NUMBER]`),
  and URLs unchanged.
- Whitespace-only values become `NULL`.
- Preserve original wording and case; do not translate, abbreviate, or re-case.
- A check fails the run if a control character remains.
- `province_name` and `property_type_name` are validated against known sets but
  **not remapped**.

### Price

- Cast with `try_cast(price AS DOUBLE)`.
- Kept in **đồng (VND), as-is** — no conversion to tỷ.
- Drop rows with NULL, empty, unparseable, or `<= 0` price.
- No fixed price cap in VND; implausible values are handled only by the
  price/m² rule below.

### Numeric outliers

Drop a row when a **non-null** value is outside its valid range. Missing values
are kept (no imputation).

| Field | Valid range |
| --- | --- |
| `area` | 1 – 100,000 m² |
| `floor_count` | 1 – 100 |
| `road_width` | 0.5 – 200 m |
| `bedroom_count` | `>= 0` (no upper bound) |
| `bathroom_count` | `>= 0` (no upper bound) |
| `frontage_width` | `>= 0` (no upper bound) |
| `house_depth` | `>= 0` (no upper bound) |

The four lower-only fields have no upper bound because plausible values could not
be verified. These are broad "physically possible" limits, not statistical
outlier fences.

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
- Rows with NULL or unparseable `published_at` are dropped (latest run: 0 rows).
- Added columns: `published_year`, `published_month`, `published_day`,
  `published_weekday` (English day name, e.g. `Wednesday`). They are populated
  for every output row.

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

All 19 source columns are retained, plus four derived date columns and the
target (24 columns total):

`name`, `description`, `property_type_name`, `province_name`, `district_name`,
`ward_name`, `street_name`, `project_name`, `area`, `floor_count`,
`frontage_width`, `house_depth`, `road_width`, `bedroom_count`,
`bathroom_count`, `price`, `house_direction`, `balcony_direction`,
`published_at`, `published_year`, `published_month`, `published_day`,
`published_weekday`, `price_billion`.

- `price` is `DOUBLE` in VND; `price_billion = price / 1e9` is the model target.
- `published_at` is a timestamp; the date-part columns are `INTEGER`/`VARCHAR`.
- `bedroom_count`, `bathroom_count`, and `floor_count` are `INTEGER`.
- Direction columns contain only the 8 canonical directions plus `Khác` /
  `Không rõ`.
- See the column table in `README.md` for one-line meanings.

## Cleaning log

`download_raw.py` prints the download target and row count:

```text
downloading scoped input to ...\data\raw\vietnam_real_estates_clean_raw.parquet ...
raw rows: 303,589 -> ...\data\raw\vietnam_real_estates_clean_raw.parquet
```

`preprocess_full.py` prints the scoped rows, removals per stage, and the final
count. Full-run excerpt (the before/after missing-value block is omitted):

```text
direction normalization self-test: OK
reusing raw input ...\data\raw\vietnam_real_estates_clean_raw.parquet ...
scoped rows: 303,589
  removed price NULL or unparseable: 34,488
  removed price <= 0: 11,462
  removed numeric bounds: 1
  removed published_at NULL or unparseable: 0
  removed duplicate key (keep newest): 13,820
  removed price/m2 outside [5, 1000]: 360
zero-width characters removed: {'description': 7, 'project_name': 66, ...}
numeric violations (before bounds): {'area': 1, ...}
key duplicate groups: 11,142 (different prices: 950)
all consistency checks passed on 243,458 rows
wrote ...\data\processed\vietnam_real_estates_clean.parquet (99.1 MB)
wrote ...\data\processed\vietnam_real_estates_clean.csv (244.0 MB)
final rows: 243,458
```

## Validation performed

### Full run (303,589 scoped -> 243,458 final)

Checks run before writing and again on the written file; any failure raises and
the run exits non-zero:

- Reconciliation: `raw - removed = final` (303,589 - 60,131 = 243,458).
- Column set and order match `FINAL_COLUMNS` (24 columns).
- `bedroom_count`, `bathroom_count`, `floor_count` are `INTEGER`.
- `price > 0` and `price_billion = price / 1e9`.
- No numeric value outside `NUMERIC_BOUNDS` (NULL allowed).
- Both direction columns are in the canonical set (no NULLs).
- `published_at` is non-null on every row.
- No duplicate 17-attribute keys remain.
- No control characters in the text fields.
- Price/m² is inside `[5, 1000]` for every row.
- Parquet and CSV row counts match the written Parquet (243,458).

## Memory / OOM notes

The first version of the script ran out of memory on the full dataset because
DuckDB used a 12.5 GiB limit on a machine with ~4.7 GiB free RAM and materialized
several full copies of the text-heavy data.

The current two-step pipeline avoids this by:

- Using `--memory-limit 3GB` by default (overridable).
- Spilling to `data/.duckdb_tmp` with `preserve_insertion_order = false`.
- Using 4 threads by default (overridable with `--threads`).
- Writing the scoped input to a raw parquet once, then running one streaming
  transform query instead of creating 7 full temp tables.
- Writing CSV from the local Parquet file instead of re-reading remote data.

If the full run still runs out of memory, try:

```bash
python scripts/preprocess_full.py --memory-limit 2GB --threads 2
```

## Notes

- The full CSV will be large (roughly twice the Parquet size); ensure enough
  disk space.
- The raw cache under `data/raw/` and the spill files under `data/.duckdb_tmp/`
  are safe to delete; run `download_raw.py` again to rebuild the raw cache.
- Hugging Face may rate-limit repeated remote reads. Use `--shard` and `--limit`
  on `download_raw.py` for testing. On HTTP 429, wait for the `retryAfter`
  period shown in the error,
  then rerun with `HF_TOKEN` set.
- Smoke/medium outputs under `data/processed/_smoke/` and
  `data/processed/_medium/` are safe to delete.
