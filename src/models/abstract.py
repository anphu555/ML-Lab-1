"""Abstract base class cho các mô hình Linear Regression dự đoán giá chung cư Hà Nội (M1 - M5)."""
from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from data.loader import FEATURES
from src.evaluate import regression_metrics


class BaseLinearRegressionModel(ABC):
    name: str = ""
    description: str = ""
    features: tuple[str, ...] = tuple(FEATURES)
    use_log_target: bool = False  # True cho M2 - M5 (tự động log(y) khi fit và Duan's Smearing khi predict)

    def __init__(self) -> None:
        self.pipeline_: Pipeline | None = None  # Lưu Pipeline("prep", "reg") sau khi fit
        self.smearing_factor_: float = 1.0      # Hệ số hiệu chỉnh Duan's Smearing cho log-target

    @abstractmethod
    def build_preprocessor(self):
        """Model con cài đặt hàm này để biến đổi đặc trưng (scale, log, poly, interaction, one-hot...)."""

    def build_regressor(self):
        """Mặc định dùng OLS (LinearRegression); M4/M5 có thể override bằng Ridge hoặc Lasso."""
        return LinearRegression()

    def fit(self, X: pd.DataFrame, y) -> "BaseLinearRegressionModel":
        # Ghép preprocessor + regressor thành 1 pipeline duy nhất (chỉ fit trên Train)
        X_in = X[list(self.features)]
        y_arr = np.asarray(y, dtype=float)
        y_train = np.log(y_arr) if self.use_log_target else y_arr

        self.pipeline_ = Pipeline([
            ("prep", self.build_preprocessor()),
            ("reg", self.build_regressor()),
        ])
        self.pipeline_.fit(X_in, y_train)

        # Tính hệ số Duan's Smearing trên phần dư tập Train nếu dùng log(y)
        if self.use_log_target:
            resid = y_train - self.pipeline_.predict(X_in)
            self.smearing_factor_ = float(np.mean(np.exp(resid)))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # Dự đoán giá (tỷ VND); tự quy đổi ngược từ thang log nếu use_log_target=True
        if self.pipeline_ is None:
            raise RuntimeError(f"Model '{self.name}' chưa được fit.")
        preds = np.asarray(self.pipeline_.predict(X[list(self.features)]), dtype=float)
        return np.exp(preds) * self.smearing_factor_ if self.use_log_target else preds

    def predict_one(self, area: float, bedroom_count, bathroom_count, district_name: str) -> float:
        # Tiện ích cho app: dự đoán nhanh giá (tỷ VND) cho 1 căn hộ từ input người dùng
        row = pd.DataFrame([{
            "area": area,
            "bedroom_count": bedroom_count,
            "bathroom_count": bathroom_count,
            "district_name": district_name,
        }])
        return float(self.predict(row)[0])

    def get_coefficients(self) -> pd.Series:
        # Trích xuất hệ số hồi quy gắn tên đặc trưng (dùng để giải thích model & vẽ chart trên app)
        if self.pipeline_ is None:
            raise RuntimeError(f"Model '{self.name}' chưa được fit.")
        names = self.pipeline_.named_steps["prep"].get_feature_names_out()
        coefs = self.pipeline_.named_steps["reg"].coef_
        return pd.Series(coefs, index=names).sort_values(key=abs, ascending=False)

    def evaluate(self, X: pd.DataFrame, y) -> dict[str, float]:
        # Tính bộ chỉ số chuẩn (MAE, MSE, RMSE, R2, MAPE_%) theo đơn vị tỷ VND
        return regression_metrics(np.asarray(y, dtype=float), self.predict(X))

    def save(self, path: str | Path) -> Path:
        # Lưu model đã fit ra file .joblib để app tải lại
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "BaseLinearRegressionModel":
        # Tải lại model từ file .joblib
        return joblib.load(Path(path))
