"""Model 2 — Log-Log OLS (biến đổi log cho target và biến số).

Công thức:
    log(price_billion) = b0 + b1 * log(area) + b2 * log1p(bedroom_count)
                         + b3 * log1p(bathroom_count) + sum(c_k * district_k)
Quy đổi ngược về tỷ đồng khi dự báo:
    price_billion_hat = exp(log_price_hat) * mean(exp(residual_train))  # Duan's Smearing
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.models.abstract import BaseLinearRegressionModel


class M2LogLogModel(BaseLinearRegressionModel):
    name = "M2 Log-Log"
    description = "OLS thang log-log: log(area), log1p(rooms), one-hot district_name."
    use_log_target = True  # Tự động lấy log(price_billion) khi fit và Duan's Smearing khi predict

    def build_preprocessor(self) -> ColumnTransformer:
        return ColumnTransformer([
            # log(area): giảm hình phễu, đưa quan hệ area - price về tuyến tính
            ("log_area", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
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
        ])


# Tương thích với script train_all.py
NAME = M2LogLogModel.name
DESCRIPTION = M2LogLogModel.description
build_model = M2LogLogModel
