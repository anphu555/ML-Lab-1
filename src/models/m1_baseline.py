"""Model 1 — Baseline OLS (thang gốc, cộng tính).

Công thức:
    price_billion = b0 + b1 * area + b2 * bedroom_count + b3 * bathroom_count + sum(c_k * district_k)
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data.loader import CATEGORICAL, NUMERIC
from src.models.abstract import BaseLinearRegressionModel


class M1BaselineModel(BaseLinearRegressionModel):
    name = "M1 Baseline"
    description = "OLS thang gốc: area, bedroom_count, bathroom_count và one-hot district_name."
    use_log_target = False  # Giữ nguyên biến mục tiêu price_billion (tỷ VND)

    def build_preprocessor(self) -> ColumnTransformer:
        return ColumnTransformer([
            # Biến số (area, bedroom_count, bathroom_count): impute median trên Train rồi chuẩn hóa
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            # Biến quận (district_name): One-Hot, lấy Nam Từ Liêm làm gốc, gom huyện < 50 tin
            ("district", OneHotEncoder(
                drop=["Nam Từ Liêm"],
                min_frequency=50,
                handle_unknown="infrequent_if_exist",
            ), CATEGORICAL),
        ])


# Tương thích với script train_all.py
NAME = M1BaselineModel.name
DESCRIPTION = M1BaselineModel.description
build_model = M1BaselineModel
