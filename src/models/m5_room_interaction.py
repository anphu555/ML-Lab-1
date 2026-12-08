"""Model 5 — Log-Log OLS với tương tác đầy đủ giữa diện tích, phòng ngủ, phòng tắm và quận.

Công thức:
    log(price_billion) = b0
                         + b1 * log(area) + b2 * log1p(bedroom_count) + b3 * log1p(bathroom_count)
                         + b4 * (log(area))^2
                         + b5 * (log1p(bedroom_count))^2 + b6 * (log1p(bathroom_count))^2
                         + b7 * log(area) * log1p(bedroom_count)
                         + b8 * log(area) * log1p(bathroom_count)
                         + b9 * log1p(bedroom_count) * log1p(bathroom_count)
                         + sum(c_k * district_k)
                         + sum(d_k * log(area) * district_k)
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


class M5RoomInteractionModel(BaseLinearRegressionModel):
    name = "M5 Log-Log Area-Room Interaction"
    description = (
        "OLS thang log-log mở rộng từ M4 với đa thức bậc 2 và tương tác đầy đủ giữa "
        "log(area), log1p(bedroom_count), log1p(bathroom_count), kết hợp one-hot district_name "
        "và tương tác log(area) * district_name."
    )
    use_log_target = True  # Tự động lấy log(price_billion) khi fit và Duan's Smearing khi predict

    def build_preprocessor(self) -> ColumnTransformer:
        # Bước 1 cho nhóm biến số: impute median trên Train, rồi lấy log(area) và log1p(số phòng)
        numeric_log = ColumnTransformer([
            ("log_area", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
            ]), ["area"]),
            ("log1p_rooms", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ]), ["bedroom_count", "bathroom_count"]),
        ])

        return ColumnTransformer([
            # Bậc 2 + tương tác chéo cho cả 3 biến số:
            # log(area), log1p(bed), log1p(bath), bình phương của chúng,
            # và các cặp tương tác area x bed, area x bath, bed x bath
            ("num_poly", Pipeline([
                ("log_transform", numeric_log),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scale", StandardScaler()),
            ]), ["area", "bedroom_count", "bathroom_count"]),
            # One-Hot district_name: lấy Nam Từ Liêm làm gốc, gom huyện < 50 tin trên Train
            ("district", OneHotEncoder(
                drop=["Nam Từ Liêm"],
                min_frequency=50,
                handle_unknown="infrequent_if_exist",
            ), ["district_name"]),
            # Tương tác log(area) * district_k: cho phép độ dốc diện tích - giá thay đổi theo quận
            ("area_x_district", _LogAreaDistrictInteraction(
                reference_district="Nam Từ Liêm",
                min_frequency=50,
            ), ["area", "district_name"]),
        ])
