"""Model 2 — Log-target OLS (owner: L3-repro).

Fits OLS on log(price_billion) and transforms predictions back to tỷ VND via
Duan's smearing estimator on top of TransformedTargetRegressor(func=np.log,
inverse_func=np.exp), keeping metrics directly comparable with M1-M5 and
preserving automatic log-scale Gauss-Markov diagnostics in src/post_model_check.py.

EDA- and Train-CV-backed design choices (see docs/3. models/M2_log_target.md):
- log(area): boosts Pearson correlation on log(price) from 0.539 -> 0.810 and
  prevents exponential blow-up on extreme-area rows (up to 12,446 m²).
- log1p(bedroom_count, bathroom_count): median-imputed on Train only; dampens
  extreme room typos (>10 rooms, up to 42) and improves 5-fold Train CV RMSE/R².
- district_name: mode reference ("Nam Từ Liêm") + rare grouping (<50 Train rows)
  fixes M1's alphabetical Ba Vì (n=1) VIF=12,165 / leverage=1.0 trap.
- has_project: clean 1-column binary signal (VIF = 1.009).
- house_direction: dropped (44.2% "Không rõ", eta²_log = 0.0057).
- Duan's smearing factor phi = mean(exp(e_train)) corrects Jensen's inequality
  retransformation bias for conditional mean predictions in tỷ VND.
"""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data.loader import BINARY

NAME = "M2 Log-target OLS"
DESCRIPTION = (
    "Log-target OLS with Duan smearing: log(area), median-imputed log1p(rooms), "
    "mode-referenced & rare-grouped district one-hot, has_project (drops house_direction)."
)

AREA_COL = ["area"]
ROOM_COLS = ["bedroom_count", "bathroom_count"]
DISTRICT_COL = ["district_name"]
REFERENCE_DISTRICT = "Nam Từ Liêm"
RARE_DISTRICT_MIN_FREQ = 50


class SmearingLogTargetRegressor(TransformedTargetRegressor):
    """Log-target regressor with nonparametric Duan's smearing back-transformation.

    Subclasses TransformedTargetRegressor with func=np.log so sklearn cloning,
    joblib serialization, and src/post_model_check.py log-scale residual checks
    all work out of the box.
    """

    def __init__(
        self,
        regressor=None,
        func=np.log,
        inverse_func=np.exp,
        check_inverse=True,
    ):
        super().__init__(
            regressor=regressor,
            func=func,
            inverse_func=inverse_func,
            check_inverse=check_inverse,
        )

    def fit(self, X, y, **fit_params):
        super().fit(X, y, **fit_params)
        y_log = np.asarray(self.func(np.asarray(y, dtype=float)), dtype=float)
        y_hat_log = np.asarray(self.regressor_.predict(X), dtype=float)
        # Nonparametric Duan's smearing factor fitted strictly on training residuals
        self.smearing_factor_ = float(np.mean(np.exp(y_log - y_hat_log)))
        return self

    def predict(self, X, **predict_params):
        return np.asarray(super().predict(X, **predict_params), dtype=float) * self.smearing_factor_


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "log_area",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
                    ("scale", StandardScaler()),
                ]),
                AREA_COL,
            ),
            (
                "log1p_rooms",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("scale", StandardScaler()),
                ]),
                ROOM_COLS,
            ),
            (
                "district",
                OneHotEncoder(
                    drop=[REFERENCE_DISTRICT],
                    min_frequency=RARE_DISTRICT_MIN_FREQ,
                    handle_unknown="infrequent_if_exist",
                ),
                DISTRICT_COL,
            ),
            ("bin", "passthrough", BINARY),
        ],
        remainder="drop",
    )


def build_model() -> SmearingLogTargetRegressor:
    pipe = Pipeline([
        ("prep", preprocessor()),
        ("reg", LinearRegression()),
    ])
    return SmearingLogTargetRegressor(regressor=pipe)
