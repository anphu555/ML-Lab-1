# `docs/` — Project Documentation & Report Sections

This directory holds structured report folders alongside reference notes for data preprocessing, exploratory analysis, and Linear Regression assumptions.

## Report Folders

| Folder | Contents |
| --- | --- |
| `1. data_preparation/` | Data collection, cleaning rules, schema decisions, and preprocessing validation notes. |
| `2. eda/` | Exploratory data analysis summaries, plots interpretation, and pre-model findings. |
| `3. models/` | Model specifications and implementation notes for M1–M5 (`OLS`, `Log-target`, `Poly/Interaction`, `Ridge`, `Lasso`). |
| `4. experiment_analysis/` | Train/test evaluation comparisons, residual diagnostics, and error analysis. |

## Reference Documents

| File | Description |
| --- | --- |
| [PREPROCESSING.md](PREPROCESSING.md) | Full specification of the DuckDB preprocessing pipeline (`data/preprocess/`), cleaning bounds, duplicate resolution, consistency checks, and CLI flags. |
| [Gauss-Markov.md](Gauss-Markov.md) | The 5 Gauss–Markov and normality assumptions for Ordinary Least Squares (OLS). |
| [NOTE.md](NOTE.md) | Checklist and notes for pre-model checks and post-model residual diagnostics. |
| [PLAN.md](PLAN.md) | Step-by-step pre-model plan for evaluating dataset suitability for Linear Regression. |
| [POST_MODEL_CHECK.md](POST_MODEL_CHECK.md) | Post-model residual diagnostics guide (Gauss–Markov #2–#5, Leverage, Cook's Distance, error slicing) and CLI usage for `src/post_model_check.py`. |
