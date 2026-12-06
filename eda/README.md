# `eda/` — Exploratory Data Analysis & Outputs

This folder contains the two-round structured 4-layer EDA notebooks (Schema → Univariate → Bivariate → Business Lens).

## Contents

| Path | Role |
| --- | --- |
| `eda_raw.ipynb` | Round 1 EDA on the raw CSV (`303,589 × 19`) to identify outliers, direction formatting, duplicates, and preprocessing rules. |
| `eda_preprocessed.ipynb` | Round 2 EDA on the intermediate 11-column cleaned CSV (`111,402 × 11`) with zoom views for `price_billion` (`0–30 tỷ`) and `log(price_billion)`. |
| `eda_preprocessed_2.ipynb` | Final EDA on the pruned 5-column dataset (`111,402 × 5`: `district_name`, `area`, `bedroom_count`, `bathroom_count`, `price_billion`) validating the 4 modeling inputs for M1–M5. |

See [docs/2. eda/eda_summary.md](../docs/2.%20eda/eda_summary.md) for the condensed summary of workflow, rules across both EDA rounds, and Linear Regression decisions.
