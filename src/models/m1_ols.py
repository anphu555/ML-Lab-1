"""Model 1 — OLS baseline (owner: L1-lead).

Reference implementation: copy this file's structure for models 2-5.
Every model file must define NAME, DESCRIPTION and build_model() returning an
unfitted sklearn estimator that takes the raw feature DataFrame from
src.data.load_split() and predicts price in tỷ VND.
"""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import BINARY, CATEGORICAL, NUMERIC

NAME = "M1 OLS baseline"
DESCRIPTION = "Plain linear regression on all features: scaled numerics + one-hot categoricals."


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        # drop="first" avoids the dummy-variable trap so coefficients are interpretable
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])


def build_model():
    return Pipeline([("prep", preprocessor()), ("reg", LinearRegression())])
