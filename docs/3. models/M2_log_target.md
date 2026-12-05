# Model 2 — Log-Target OLS (`m2_log_target`)

## 1. Motivation (EDA Findings)

Pre-model diagnostics on the training split (see `eda/eda_preprocessed.ipynb` and `docs/2. eda/eda_summary.md`; historical 111,494-row split `n = 89,195`) show three structural issues when fitting plain OLS directly on raw `price_billion` (Model 1):

1. **Severe right-skewness & heavy tails:** raw `price_billion` has `skew = 30.71`, `excess kurtosis = 3011.8` (`mean = 8.27` vs. `median = 6.50` tỷ VND). Applying $\ln(\text{price\_billion})$ reduces skewness to `0.717` and excess kurtosis to `2.06` (`mean = 1.92` ≈ `median = 1.87`).
2. **Strong heteroscedasticity (GM #2 violation):** across 10 area deciles, `std(price_billion)` expands **15.64×** (funnel shape). On the log scale, `std(ln(price_billion))` stabilizes to **1.19×** across D1–D9 (**1.95×** overall).
3. **Multiplicative pricing structure & area nonlinearity:** apartment prices behave multiplicatively ($\text{price} \approx \text{area} \times \text{unit\_price}(\text{district}, \dots)$), with district slopes spanning `60.1` to `136.3` triệu/m². Moreover, `Pearson(area, ln(price))` is only `0.5393`, whereas `Pearson(ln(area), ln(price))` reaches **`0.8097`**. Transforming `area` to $\ln(\text{area})$ also prevents exponential prediction blow-up on extreme-area listings (up to `12,446 m²`) when exponentiating back to tỷ VND.

---

## 2. Target & Feature Specification

All models share the 6-column input contract from `data/loader.py` (`X`) and target `price_billion` (`y`):

| Column | Role | Transformation in M2 | Notes |
| --- | --- | --- | --- |
| `price_billion` | **Target ($y$)** | $\ln(y)$ (via `TransformedTargetRegressor`) | Never used as an input feature (avoids target leakage). |
| `area` | Numeric input | Median impute → $\ln(\text{area})$ → scale | Strongest predictor ($r_{\log\text{–}\log} = 0.8097$); prevents $\exp(\beta \cdot \text{area})$ overflow. |
| `bedroom_count` | Numeric input | Median impute → $\ln(1 + \text{bed})$ → scale | Missing `9.97%` (Train); `log1p` selected via Train-only 5-fold CV (dampens extreme room outliers up to 42). |
| `bathroom_count` | Numeric input | Median impute → $\ln(1 + \text{bath})$ → scale | Missing `15.52%` (Train); `log1p` selected via Train-only 5-fold CV (dampens extreme room outliers up to 30). |
| `district_name` | Categorical input | One-Hot (`drop=["Nam Từ Liêm"]`, `min_frequency=50`) | Avoids M1's alphabetical `Ba Vì` ($n = 1$) reference trap (`VIF: 12,165 → 1.81`). |
| `has_project` | Binary input | Passthrough ($0 / 1$) | Derived from `project_name IS NOT NULL` (`VIF = 1.009`, $\eta^2_{\log} = 0.0223$). |
| `house_direction` | Categorical input | Dropped (`remainder="drop"`) | `44.2%` `"Không rõ"`, $\eta^2_{\log} = 0.0057$ (`< 0.6%` variance explained; removing 8 dummies changes CV $R^2_{\log}$ by only `-0.0011`). |

Excluded columns from `vietnam_real_estates_clean.csv`:
- `price` — exact multiple of target (`1e9 * price_billion`, data leakage).
- `property_type_name`, `province_name` — constant across the Hanoi apartment scope (zero variance; dropped in `data/preprocess.py`).
- `ward_name`, `street_name`, `project_name` — sparse / high-cardinality text excluded by `data/loader.py` (`project_name` is distilled into `has_project`).
- `published_at` — excluded from the shared 6-column contract (`data/loader.py`, `src/post_model_check.py`, `src/app.py`) to keep M1–M5 directly comparable, though `+24.8%` temporal price drift is noted as a known limitation.

---

## 3. Mathematical Formulation

### 3.1 Linear Regression Model on the Log-Price Scale

For apartment listing $i \in \{1, \dots, n\}$ with asking price $y_i = \text{price\_billion}_i > 0$:

$$
\ln(y_i) = \beta_0 + \beta_1 \ln(\text{area}_i) + \beta_2 \ln(1 + \text{bed}_i) + \beta_3 \ln(1 + \text{bath}_i) + \beta_4 \, \text{has\_project}_i + \sum_{d \in \mathcal{D} \setminus \{d_0\}} \gamma_d \, \mathbb{I}(\text{district}_i = d) + \varepsilon_i
$$

where:
- $\ln(y_i)$ is the natural logarithm of asking price in tỷ VND.
- $\ln(\text{area}_i)$ is the natural logarithm of floor area in m² ($\text{area}_i > 0$).
- $\text{bed}_i = \text{bedroom\_count}_i$ and $\text{bath}_i = \text{bathroom\_count}_i$ are median-imputed on the training split and transformed via $\ln(1 + x)$ (`log1p`) to dampen extreme outliers (up to 42 bedrooms / 30 bathrooms).
- $\text{has\_project}_i \in \{0, 1\}$ indicates whether the listing belongs to a named residential project.
- $d_0 = \text{"Nam Từ Liêm"}$ is the dropped reference category (most frequent district in Train). The set $\mathcal{D} \setminus \{d_0\}$ contains the 19 other districts with $\ge 50$ training rows plus 1 grouped `"infrequent"` dummy combining the 6 rare districts (`Mê Linh`, `Quốc Oai`, `Thường Tín`, `Sóc Sơn`, `Sơn Tây`, `Ba Vì`).
- $\varepsilon_i$ is the zero-mean random error on the log scale with approximately constant variance $\text{Var}(\varepsilon_i \mid \mathbf{x}_i) = \sigma^2$.

> **Note on `StandardScaler`:** Standardizing numeric predictors ($z_{ij} = (x_{ij} - \mu_j)/\sigma_j$) improves the numerical condition number of $\mathbf{X}^\top \mathbf{X}$ and expresses numeric coefficients per $+1$ SD, while leaving OLS predictions $\widehat{\ln y_i}$, residuals $e_i$, and $R^2$ completely invariant.

---

### 3.2 OLS Objective & Closed-Form Solution

Let $\mathbf{x}_i \in \mathbb{R}^{p}$ be the encoded design vector (including the intercept $1$) and $\boldsymbol{\theta} = [\beta_0, \beta_1, \beta_2, \beta_3, \beta_4, \gamma_1, \dots, \gamma_K]^\top$. OLS estimates $\hat{\boldsymbol{\theta}}$ by minimizing the sum of squared residuals on the **training split** in log-space:

$$
\hat{\boldsymbol{\theta}} = \arg\min_{\boldsymbol{\theta}} \sum_{i=1}^{n_{\text{train}}} \bigl(\ln y_i - \mathbf{x}_i^\top \boldsymbol{\theta}\bigr)^2 = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \ln(\mathbf{y})
$$

Because $\ln y_i - \widehat{\ln y_i} = \ln(y_i / \hat{y}_i) \approx (y_i - \hat{y}_i)/\hat{y}_i$ for moderate errors, OLS on $\ln(y)$ minimizes **approximate relative (percentage) squared error** rather than absolute tỷ VND squared error, preventing a handful of extreme listings from dominating the fit.

---

### 3.3 Multiplicative Form & Back-Transformation to tỷ VND

Exponentiating both sides yields a multiplicative pricing model in the original tỷ VND unit:

$$
y_i = e^{\beta_0} \cdot \text{area}_i^{\beta_1} \cdot (1 + \text{bed}_i)^{\beta_2} \cdot (1 + \text{bath}_i)^{\beta_3} \cdot e^{\beta_4 \text{has\_project}_i} \cdot \left(\prod_{d \in \mathcal{D} \setminus \{d_0\}} e^{\gamma_d \mathbb{I}(\text{district}_i = d)}\right) \cdot e^{\varepsilon_i}
$$

Given $\widehat{\ln y_i} = \mathbf{x}_i^\top \hat{\boldsymbol{\theta}}$, two back-transformation options convert predictions back to tỷ VND (so MAE, RMSE, $R^2$, and MAPE are directly comparable across M1–M5):

1. **Naive Back-Transformation (Conditional Median):**
   $$
   \hat{y}_i^{\text{naive}} = \exp\!\bigl(\widehat{\ln y_i}\bigr)
   $$
   Implemented directly by `sklearn.compose.TransformedTargetRegressor(func=np.log, inverse_func=np.exp)`. Because $\mathbb{E}[e^\varepsilon] > e^{\mathbb{E}[\varepsilon]} = 1$ (Jensen's inequality), $\hat{y}_i^{\text{naive}}$ estimates the conditional **median** price (typically strong on MAE and MAPE) and slightly under-predicts the conditional mean.

2. **Duan's Smearing Estimator (Conditional Mean):**
   $$
   \hat{y}_i^{\text{smear}} = \exp\!\bigl(\widehat{\ln y_i}\bigr) \cdot \hat{\phi}, \qquad \hat{\phi} = \frac{1}{n_{\text{train}}} \sum_{j=1}^{n_{\text{train}}} \exp(e_j), \quad e_j = \ln y_j - \widehat{\ln y_j}
   $$
   The nonparametric smearing factor $\hat{\phi}$ is computed strictly on the training residuals and corrects retransformation bias without assuming $\varepsilon_i$ is exactly Gaussian. **Train-only 5-fold CV selected Duan's Smearing** ($\hat{\phi} \approx 1.0433$, improving CV RMSE from `5.205` → `5.130` tỷ and CV $R^2$ from `0.652` → `0.662`).

### 3.4 Train-Only 5-Fold CV Ablation Summary

All model-design decisions were selected strictly via 5-fold cross-validation on the training split (`n = 89,195`; test set untouched):

| Variant | CV $R^2_{\log}$ | CV MAE (tỷ) | CV RMSE (tỷ) | CV $R^2$ | CV MAPE (%) | $\hat{\phi}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw `area` + M1 OHE + `exp` | `0.5769` | `1.45e+13` | `4.32e+15` | `-2.40e+29` | `1.29e+12%` | `1.0000` |
| `log(area)` + linear rooms + drop dir + `exp` | `0.7458` | `1.899` | `5.233` | `0.6479` | `21.41%` | `1.0000` |
| `log(area)` + linear rooms + drop dir + smearing | `0.7458` | `1.930` | `5.154` | `0.6584` | `22.75%` | `1.0433` |
| `log(area)` + `log1p(rooms)` + drop dir + `exp` | `0.7457` | `1.899` | `5.205` | `0.6517` | `21.41%` | `1.0000` |
| **`log(area)` + `log1p(rooms)` + drop dir + smearing (Selected)** | **`0.7457`** | **`1.931`** | **`5.130`** | **`0.6616`** | **`22.76%`** | **`1.0433`** |
| `log(area)` + `log1p(rooms)` + keep dir + smearing | `0.7468` | `1.927` | `5.108` | `0.6646` | `22.70%` | `1.0431` |

---

## 4. Coefficient Interpretation

Holding all other features fixed (on the unscaled equation):

| Predictor | Specification | Effect on Price $y$ (tỷ VND) |
| --- | --- | --- |
| `ln(area)` | Log–Log | **Elasticity:** a $1\%$ increase in `area` changes price by approximately $\beta_1\%$. ($\beta_1 \approx 1$ implies constant price per m².) |
| `bedroom_count`, `bathroom_count` | Log–Lin ($f(x)=x$) | Adding $+1$ room changes price by exactly $(e^{\beta_j} - 1) \times 100\%$ (approximately $100\beta_j\%$ when $|\beta_j|$ is small). |
| `log1p(bedroom_count)`, `log1p(bathroom_count)` | Log–Log1p ($f(x)=\ln(1+x)$) | A $1\%$ increase in $(1 + \text{rooms})$ changes price by approximately $\beta_j\%$. |
| `district_name` dummy ($d$) | Log–Dummy | Compared to reference district `Nam Từ Liêm`, an apartment in district $d$ is priced $(e^{\gamma_d} - 1) \times 100\%$ higher/lower. |
| `has_project` | Log–Dummy | Having a named project changes price by $(e^{\beta_4} - 1) \times 100\%$ compared to an unnamed listing. |

---

## 5. Diagnostic & Evaluation Alignment

- **Gauss–Markov residual checks (#2–#5)** in `src/post_model_check.py` must be evaluated on the **`log(price_billion)` scale** (where OLS minimizes squared error), which `post_model_check.py` triggers automatically when `build_model()` returns a `TransformedTargetRegressor` with `func=np.log`.
- **Generalization metrics** (MAE, MSE, RMSE, $R^2$, MAPE%) in `src/train_all.py` and `src/post_model_check.py` are computed on the **back-transformed tỷ VND scale** so M2 is compared fairly against M1, M3, M4, and M5 on the exact same test split (`seed=42`).
