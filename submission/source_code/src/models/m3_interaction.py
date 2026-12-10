"""Model 3 — Log-Log OLS với tương tác log(area) × district_name.

Công thức:
    log(price_billion) = b0 + b1 * log(area) + b2 * log1p(bedroom_count)
                         + b3 * log1p(bathroom_count) + sum_k c_k * district_k
                         + sum_k d_k * (log(area) * district_k)
Quy đổi ngược về tỷ đồng khi dự báo:
    price_billion_hat = exp(log_price_hat) * mean(exp(residual_train))  # Duan's Smearing
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.models.abstract import BaseLinearRegressionModel


class _AreaDistrictInteraction(BaseEstimator, TransformerMixin):
    """Thêm các cột log(area) × district dummy vào ma trận đặc trưng đã biến đổi."""

    def __init__(self, n_numeric: int = 3, area_index: int = 0) -> None:
        self.n_numeric = n_numeric
        self.area_index = area_index

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        area = X[:, [self.area_index]]
        districts = X[:, self.n_numeric:]
        return np.hstack([X, area * districts])

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            raise ValueError("input_features is required for get_feature_names_out")
        names = [str(name) for name in input_features]
        area_name = names[self.area_index]
        district_names = names[self.n_numeric:]
        interactions = [f"{area_name} x {name}" for name in district_names]
        return np.asarray(names + interactions, dtype=object)


class M3InteractionModel(BaseLinearRegressionModel):
    name = "M3 Interaction"
    description = "OLS log-log: log(area), log1p(rooms), one-hot district và tương tác log(area) × district."
    use_log_target = True

    def build_preprocessor(self) -> Pipeline:
        base = ColumnTransformer([
            ("log_area", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), ["area"]),
            ("log1p_rooms", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), ["bedroom_count", "bathroom_count"]),
            ("district", OneHotEncoder(
                drop=["Nam Từ Liêm"],
                min_frequency=50,
                handle_unknown="infrequent_if_exist",
            ), ["district_name"]),
        ])
        return Pipeline([
            ("base", base),
            ("interaction", _AreaDistrictInteraction(n_numeric=3, area_index=0)),
        ])
