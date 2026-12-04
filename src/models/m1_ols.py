"""Model 1 — OLS baseline (owner: L1-lead).

Reference implementation: copy this file's structure for models 2-5.
Every model file must define NAME, DESCRIPTION and build_model() returning an
unfitted sklearn estimator that takes the raw feature DataFrame from
data.loader.load_split() and predicts price in tỷ VND.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data.loader import BINARY, CATEGORICAL, NUMERIC

NAME = "M1 OLS baseline"
DESCRIPTION = "Plain linear regression: median-imputed, scaled numerics, one-hot categoricals, has_project."


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        # Imputer is fitted on the training split only (inside the pipeline).
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUMERIC),
        # drop="first" avoids the dummy-variable trap so coefficients are interpretable
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])


def build_model():
    return Pipeline([("prep", preprocessor()), ("reg", LinearRegression())])
