"""Model 4 — Log-Log OLS kết hợp đa thức bậc 2 theo diện tích và tương tác diện tích - quận.

Công thức:
    log(price_billion) = b0 + b1 * log(area) + b2 * (log(area))^2
                         + b3 * log1p(bedroom_count) + b4 * log1p(bathroom_count)
                         + sum(c_k * district_k) + sum(d_k * log(area) * district_k)
Quy đổi ngược về tỷ đồng khi dự báo:
    price_billion_hat = exp(log_price_hat) * mean(exp(residual_train))  # Duan's Smearing
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

from src.models.abstract import BaseLinearRegressionModel


class _LogAreaDistrictInteraction(BaseEstimator, TransformerMixin):
    """Tạo các đặc trưng tương tác log(area) * district_k theo đúng quy ước."""

    def __init__(self, reference_district: str = "Nam Từ Liêm", min_frequency: int = 50) -> None:
        self.reference_district = reference_district
        self.min_frequency = min_frequency

    @staticmethod
    def _split_columns(X):
        if isinstance(X, pd.DataFrame):
            return X[["area"]], X[["district_name"]]
        X_arr = np.asarray(X, dtype=object)
        return X_arr[:, [0]].astype(float), X_arr[:, [1]]

    def fit(self, X, y=None) -> "_LogAreaDistrictInteraction":
        area_col, district_col = self._split_columns(X)
        self.area_pipe_ = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
        self.district_ohe_ = OneHotEncoder(
            drop=[self.reference_district],
            min_frequency=self.min_frequency,
            handle_unknown="infrequent_if_exist",
            sparse_output=False,
        )
        self.area_pipe_.fit(area_col)
        self.district_ohe_.fit(district_col)
        return self

    def transform(self, X) -> np.ndarray:
        check_is_fitted(self, ["area_pipe_", "district_ohe_"])
        area_col, district_col = self._split_columns(X)
        log_area = self.area_pipe_.transform(area_col)
        district_oh = self.district_ohe_.transform(district_col)
        return log_area * district_oh

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, ["district_ohe_"])
        district_names = self.district_ohe_.get_feature_names_out(["district_name"])
        return np.asarray(district_names, dtype=object)


class M4PolynomialModel(BaseLinearRegressionModel):
    name = "M4 Log-Log Polynomial"
    description = (
        "OLS thang log-log kết hợp đa thức bậc 2 theo diện tích và tương tác log(area) x district_name: "
        "log(area), (log(area))^2, log1p(rooms), one-hot district_name và log(area) * district_name."
    )
    use_log_target = True  # Tự động lấy log(price_billion) khi fit và Duan's Smearing khi predict

    def build_preprocessor(self) -> ColumnTransformer:
        return ColumnTransformer([
            # log(area) và (log(area))^2: giảm hình phễu và bắt hiệu ứng phi tuyến bậc 2 theo diện tích
            ("log_area", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scale", StandardScaler()),
            ]), ["area"]),
            # log1p(rooms) = log(1 + x): an toàn nếu số phòng = 0 (căn studio)
            ("log1p_rooms", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), ["bedroom_count", "bathroom_count"]),
            # One-Hot district_name: lấy Nam Từ Liêm làm gốc, gom huyện < 50 tin trên Train
            ("district", OneHotEncoder(
                drop=["Nam Từ Liêm"],
                min_frequency=50,
                handle_unknown="infrequent_if_exist",
            ), ["district_name"]),
            # Tương tác log(area) * district_k: cho phép độ co giãn theo diện tích thay đổi theo từng quận
            ("area_x_district", _LogAreaDistrictInteraction(
                reference_district="Nam Từ Liêm",
                min_frequency=50,
            ), ["area", "district_name"]),
        ])
