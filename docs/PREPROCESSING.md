# Preprocessing — Hanoi Apartments

## Overview

Preprocessing the **Hanoi apartment** subset of the
`tinixai/vietnam-real-estates` dataset is split into two scripts:

- `data/download_raw.py` (network, DuckDB `httpfs` only): fetch the scoped rows directly to
  `dataset/raw/<name>_raw.csv` (gitignored). It never overwrites an existing
  file unless `--force` is passed.
- `data/preprocess.py` (offline, pure `pandas`): clean the raw CSV and write
  `dataset/processed/<name>.csv`. It fails with a hint if the raw CSV is missing.

- Source: 10 remote Parquet shards from Hugging Face, read with DuckDB `httpfs`.
- Input size: **3,500,744 rows**, 19 columns, 5 property types, 63 provinces.
- Scope: only rows with `province_name = 'Hà Nội'` and
  `property_type_name = 'Căn hộ chung cư'` are kept (both constant scope columns
  are then dropped during preprocessing).
- `data/loader.py` reads only the processed CSV; it never downloads.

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
python data/download_raw.py           # fails if the cache already exists
python data/download_raw.py --force   # replace an existing cache
```

Outputs: `dataset/raw/vietnam_real_estates_clean_raw.csv`.

### 2. Clean the raw rows

```bash
python data/preprocess.py
```

The script reads the raw CSV (no network, pure `pandas`) and writes:

- `dataset/processed/vietnam_real_estates_clean.csv`

If the raw CSV is missing it stops with a message telling you to run
`download_raw.py`.

### Smoke test on a small subset

Download and clean with the same `--name` so they point at the same raw CSV:

```bash
python data/download_raw.py --shard 0 --limit 20000 --name sample_clean
python data/preprocess.py --name sample_clean --out-dir dataset/processed/_smoke
```

Outputs:

- `dataset/processed/_smoke/sample_clean.csv`

### Medium test (~500k input rows, scoped to Hanoi apartments)

```bash
python data/download_raw.py --limit 500000 --name sample_500k
python data/preprocess.py --name sample_500k --out-dir dataset/processed/_medium
```

### CLI options

`data/download_raw.py`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--shard` | all 10 shards | Read only shard index `0`–`9` |
| `--limit` | no limit | Read only the first N input rows |
| `--name` | `vietnam_real_estates_clean` | Raw filename stem |
| `--raw-dir` | `dataset/raw` | Where `<name>_raw.parquet` is cached |
| `--force` | off | Replace an existing raw cache |
| `--memory-limit` | `3GB` | DuckDB memory limit |
| `--threads` | `4` | DuckDB worker threads |
| `--temp-dir` | `dataset/.duckdb_tmp` | DuckDB spill directory |

`--limit` limits the rows read before the scope filter. Use `--shard 0` for
small tests.

`data/preprocess.py`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--raw-csv` | `<raw-dir>/<name>_raw.csv` | Explicit path to the raw CSV file |
| `--out-dir` | `dataset/processed` | Output directory |
| `--name` | `vietnam_real_estates_clean` | Filename stem; must match the downloaded raw CSV |
| `--raw-dir` | `dataset/raw` | Where `<name>_raw.csv` is read from |

## Processing order

1. `download_raw.py`: read remote shards via DuckDB `httpfs`, apply the Hanoi apartment scope, and
   write `dataset/raw/<name>_raw.csv` (requires `--force` to replace it).
2. `preprocess.py`: read the 10 useful columns from the raw CSV via `usecols` (dropping 4 >99.8%-empty columns,
   2 constant scope columns `property_type_name`/`province_name`, `name`, `description`, and `balcony_direction`)
   and normalize text fields.
3. Clean `price` (drop NULL, unparseable, or `<= 0`).
4. Drop numeric outliers (`NUMERIC_BOUNDS`: `area ∈ [15, 500]`, `bedroom_count ∈ [1, 10]`, `bathroom_count ∈ [1, 10]`; NULL kept).
5. Apply the `price/m²` bound `[5, 1000]` million VND/m² **before** deduplication so price typos never displace valid older listings.
6. Normalize `house_direction` into the 10 canonical values **before** deduplication.
7. Remove duplicates by the 8-attribute apartment key (case-insensitive on text fields, keep newest `published_at`, ties: higher price).
8. Cast room counts to nullable integer (`Int64`) and compute `price_billion = price / 1e9`.
9. **[EDA 2]** Derive binary `has_project` from `project_name`, drop unused columns (`ward_name`, `street_name`, `project_name`, `house_direction`, `published_at`, and duplicate `price`), run consistency checks, and write the compact 6-column processed CSV.

## Preprocessing decisions

### Text fields

Fields: `district_name`, `ward_name`, `street_name`, `project_name`
(`property_type_name` and `province_name` are constant after the scope filter and are dropped).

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
| `area` | `15 – 500 m²` |
| `bedroom_count` | `1 – 10` (NULL kept) |
| `bathroom_count` | `1 – 10` (NULL kept) |

These bounds remove extreme typos (e.g., `area = 3 m²`, wholesale `area = 12,446–82,000,000 m²`,
`bedroom_count = 42`, `bathroom_count = 30`) identified during EDA (`eda/eda.ipynb`).

`floor_count`, `frontage_width`, `house_depth`, `road_width` (>99.8% missing),
`property_type_name`, `province_name` (constant scope columns), `name`, `description`,
and `balcony_direction` are dropped at read time via `usecols`.

### Direction normalization

Applies to `house_direction`.

- Null/empty -> `Không rõ`.
- Replace commas, dashes, slashes, semicolons, en/em dashes with spaces.
- Collapse whitespace and tokenize into `Đông`, `Tây`, `Nam`, `Bắc`.
- Output order: horizontal (`Đông`/`Tây`) first, then vertical (`Nam`/`Bắc`).
- If both `Đông` and `Tây`, or both `Nam` and `Bắc`, appear -> `Không rõ`.
- Unknown tokens -> `Khác`.
- Contrasting tokens are replaced with `Không rõ`, not dropped.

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

- `published_at` is kept as the raw `VARCHAR` value; it is not cast or parsed.
- No date-part columns are derived.
- Rows with NULL/blank `published_at` are kept. Because the values are ISO-8601,
  their lexicographic order matches timestamp order, so dedup can sort on the text.

### Duplicates

- Duplicate key: 8 attributes (`district_name`, `ward_name`, `street_name`,
  `project_name`, `area`, `bedroom_count`, `bathroom_count`, `house_direction`),
  compared **case-insensitively** on text fields while preserving original casing.
  NULLs compare equal. `price` and `published_at` are not in the key.
- `property_type_name` and `province_name` are constant across the Hanoi apartment
  scope and are dropped before deduplication. `name` and `description` are listing text,
  not apartment attributes, so they are excluded.
- Runs **after** `price/m²` filtering and `house_direction` normalization so invalid
  price typos cannot displace valid older listings and equivalent direction formats
  collapse together.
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

- `has_project` (binary, 0/1) is derived in `data/loader.py` as
  `project_name IS NOT NULL`. It is not stored in the processed table.

### Not done

- No numeric imputation in preprocessing (models impute with `SimpleImputer`, fitted on train).
- No other sparse-column dropping (`floor_count` was removed at 99.7% missing).
- No price cap in billions (the price/m² bound handles impossible values).
- No filtering beyond the Hanoi apartment scope.

### EDA 2 Addendum (Post-EDA 2 Schema Simplification)

After validating the cleaned dataset in `eda/eda_preprocessed.ipynb` (`docs/2. eda/eda_summary.md`), the following rules are **appended at export time (Step 9)** without altering Steps 1–8 above:

- **Derive `has_project` during preprocessing:** compute `has_project = project_name.notna().astype(int)` immediately after deduplication (`loader.py` still keeps a fallback if reading an older CSV with `project_name`).
- **Drop non-modeled / redundant columns on export:** `ward_name`, `street_name`, `project_name`, `house_direction`, `published_at`, and `price` are omitted from the final CSV because M1–M5 use only the 5 core features + `price_billion` (`ward_name`/`street_name`/`project_name` have extreme cardinality/missingness, `house_direction` has ~44.2% `Không rõ` and $\eta^2_{\log y} \approx 0.006$, and `price` duplicates `price_billion`).
- **Keep 8-attribute dedup before dropping:** `ward_name`, `street_name`, `project_name`, and `house_direction` **must still be read and used through Step 7**; removing them before dedup would falsely collapse ~28,800 distinct listings across different wards/streets/projects.
- **Additional things intentionally NOT done in CSV (leakage prevention & real tail preservation):**
  - Do not trim the right tails of `area` or `price_billion` with IQR / `p99` rules (penthouses/luxury units are real market listings; handled via `log` transform in M2).
  - Do not hardcode merging of the 5 rare districts (`< 50` listings); group them inside each model's `OneHotEncoder(min_frequency=50)` fitted on Train only.

## Output schema

### Current [EDA 2] Final Schema (6 columns)

| Column | Type | Description |
| --- | --- | --- |
| `district_name` | string | District in Hanoi |
| `has_project` | int64 | Binary flag (`1` if `project_name` present, `0` otherwise) |
| `area` | float | Floor area in m² (`[15, 500]`) |
| `bedroom_count` | Int64 | Number of bedrooms (`[1, 10]`, nullable) |
| `bathroom_count` | Int64 | Number of bathrooms (`[1, 10]`, nullable) |
| `price_billion` | float | **Modeling target:** `price / 1e9` in billion VND (`tỷ VND`) |

*(Historical note — Prior [EDA 1] 11-column intermediate schema before EDA 2 export pruning: `district_name`, `ward_name`, `street_name`, `project_name`, `area`, `bedroom_count`, `bathroom_count`, `price`, `house_direction`, `published_at`, `price_billion`.)*

*(Original EDA 1 reference note retained below:)*

10 selected source columns plus the target (11 columns total):

`district_name`, `ward_name`, `street_name`, `project_name`, `area`,
`bedroom_count`, `bathroom_count`, `price`, `house_direction`, `published_at`,
`price_billion`.

- `property_type_name` and `province_name` are dropped (constant across the Hanoi apartment scope).
- `price` is `DOUBLE` in VND; `price_billion = price / 1e9` is the model target.
- `published_at` stays `VARCHAR` (raw ISO-8601 text) and may be NULL.
- `bedroom_count` and `bathroom_count` are nullable integer (`Int64`).
- `house_direction` contains only the 8 canonical directions plus `Khác` / `Không rõ`.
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
reusing raw input ...\dataset\raw\vietnam_real_estates_clean_raw.parquet ...
scoped rows: 303,589
  removed price NULL or unparseable: 34,488
  removed price <= 0: 11,462
  removed numeric bounds: 1
  removed duplicate key (keep newest): 145,944
  removed price/m2 outside [5, 1000]: 200
zero-width characters removed: {'project_name': 66, ...}
numeric violations (before bounds): {'area': 1, ...}
key duplicate groups: 44,948 (different prices: 31,347)
all consistency checks passed on 111,494 rows
wrote ...\dataset\processed\vietnam_real_estates_clean.parquet (2.5 MB)
wrote ...\dataset\processed\vietnam_real_estates_clean.csv (16.2 MB)
final rows: 111,494
```

## Validation performed

### Full run (303,589 scoped -> 111,494 final)

Checks run before writing and again on the written file; any failure raises and
the run exits non-zero:

- Reconciliation: `raw - removed = final` (303,589 - 192,095 = 111,494).
- Column set and order match `FINAL_COLUMNS` (13 columns).
- `bedroom_count` and `bathroom_count` are `INTEGER`.
- `price > 0` and `price_billion = price / 1e9`.
- No numeric value outside `NUMERIC_BOUNDS` (NULL allowed).
- `house_direction` is in the canonical set (no NULLs).
- `published_at` is raw text and may be NULL.
- No duplicate 10-attribute keys remain.
- No control characters in the text fields.
- Price/m² is inside `[5, 1000]` for every row.
- Parquet and CSV row counts match the written Parquet (111,494).

## Memory / OOM notes

The first version of the script ran out of memory on the full dataset because
DuckDB used a 12.5 GiB limit on a machine with ~4.7 GiB free RAM and materialized
several full copies of the text-heavy data.

The current two-step pipeline avoids this by:

- Using `--memory-limit 3GB` by default (overridable).
- Spilling to `dataset/.duckdb_tmp` with `preserve_insertion_order = false`.
- Using 4 threads by default (overridable with `--threads`).
- Writing the scoped input to a raw parquet once, then running one streaming
  transform query instead of creating 7 full temp tables.
- Writing CSV from the local Parquet file instead of re-reading remote data.

If the full run still runs out of memory, try:

```bash
python data/preprocess_full.py --memory-limit 2GB --threads 2
```

## Notes

- The full CSV will be large (roughly twice the Parquet size); ensure enough
  disk space.
- The raw cache under `dataset/raw/` and the spill files under `dataset/.duckdb_tmp/`
  are safe to delete; run `download_raw.py` again to rebuild the raw cache.
- Hugging Face may rate-limit repeated remote reads. Use `--shard` and `--limit`
  on `download_raw.py` for testing. On HTTP 429, wait for the `retryAfter`
  period shown in the error,
  then rerun with `HF_TOKEN` set.
- Smoke/medium outputs under `dataset/processed/_smoke/` and
  `dataset/processed/_medium/` are safe to delete.
