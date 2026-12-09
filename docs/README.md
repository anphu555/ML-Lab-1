# `docs/` — Project Documentation & Report Sections

This directory holds structured report folders alongside reference notes for data preprocessing, exploratory analysis, and Linear Regression assumptions.

## Report Folders

| Folder | Contents |
| --- | --- |
| `1. data_preparation/` | [Data report](1.%20data_preparation/bao_cao_du_lieu.md): collection, cleaning, and snapshot reproduction. |
| `2. eda/` | [EDA report](2.%20eda/bao_cao_eda.md): descriptive statistics, figures, and model diagnostics, with a separate summary of the early EDA. |
| `3. models/` | Model specifications and implementation notes for M1–M5 (`OLS`, `Log-target`, `Poly/Interaction`, `Ridge`, `Lasso`). |
| `4. experiment_analysis/` | Train/test evaluation comparisons, residual diagnostics, and error analysis. |
| `5. app/` | Streamlit application requirements (`yêu cầu.md`) and implementation report (`app_report.md`). |

## Reference Documents

| File | Description |
| --- | --- |
| [PREPROCESSING.md](PREPROCESSING.md) | Full specification of the dataset pipeline (`data/download_raw.py` + `data/preprocess.py`), cleaning bounds, duplicate resolution, consistency checks, EDA 1 + EDA 2 rules, and CLI flags. |
| [Gauss-Markov.md](Gauss-Markov.md) | The 5 Gauss–Markov and normality assumptions for Ordinary Least Squares (OLS). |
| [POST_MODEL_CHECK.md](POST_MODEL_CHECK.md) | Post-model residual diagnostics guide (Gauss–Markov #2–#5, Leverage, Cook's Distance, error slicing) and CLI usage for `src/post_model_check.py`. |
