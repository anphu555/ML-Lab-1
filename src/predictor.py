"""Tầng dịch vụ dự đoán cho ứng dụng Streamlit, giao tiếp hoàn toàn qua BaseLinearRegressionModel."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from data.loader import CLEAN, load_clean
from src.models.abstract import BaseLinearRegressionModel

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "src" / "weights"
METRICS_PATH = ROOT / "src" / "metrics.csv"

# Danh sách chuẩn 26 quận/huyện Hà Nội xuất hiện trong tập dữ liệu huấn luyện (đã sắp xếp).
HANOI_DISTRICTS: tuple[str, ...] = (
    "Ba Vì",
    "Ba Đình",
    "Bắc Từ Liêm",
    "Chương Mỹ",
    "Cầu Giấy",
    "Gia Lâm",
    "Hai Bà Trưng",
    "Hoài Đức",
    "Hoàn Kiếm",
    "Hoàng Mai",
    "Hà Đông",
    "Long Biên",
    "Mê Linh",
    "Nam Từ Liêm",
    "Quốc Oai",
    "Sóc Sơn",
    "Sơn Tây",
    "Thanh Oai",
    "Thanh Trì",
    "Thanh Xuân",
    "Thường Tín",
    "Thạch Thất",
    "Tây Hồ",
    "Đan Phượng",
    "Đông Anh",
    "Đống Đa",
)

# Các huyện có < 50 tin trên tập Train nên OneHotEncoder gộp vào nhóm infrequent/Other.
INFREQUENT_DISTRICTS: frozenset[str] = frozenset(
    {"Ba Vì", "Mê Linh", "Quốc Oai", "Sóc Sơn", "Sơn Tây", "Thường Tín"}
)

REFERENCE_DISTRICT = "Nam Từ Liêm"

# Miền hợp lệ khớp với bước tiền xử lý trong data/preprocess.py
AREA_MIN = 15.0
AREA_MAX = 500.0
ROOM_MIN = 1
ROOM_MAX = 10


@dataclass(frozen=True)
class ModelSpec:
    """Siêu dữ liệu định danh một mô hình được hỗ trợ trong ứng dụng."""

    module: str
    display_name: str
    short_label: str
    formula_summary: str

    @property
    def weight_path(self) -> Path:
        return WEIGHTS_DIR / f"{self.module}.joblib"


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        module="m1_baseline",
        display_name="M1 Baseline",
        short_label="M1 — Baseline OLS",
        formula_summary=(
            "price = b₀ + b₁·area + b₂·bedroom + b₃·bathroom\n"
            "      + Σ cₖ·districtₖ"
        ),
    ),
    ModelSpec(
        module="m2_log_log",
        display_name="M2 Log-Log",
        short_label="M2 — Log-Log OLS",
        formula_summary=(
            "log(price) = b₀ + b₁·log(area)\n"
            "           + b₂·log1p(bedroom) + b₃·log1p(bathroom)\n"
            "           + Σ cₖ·districtₖ"
        ),
    ),
    ModelSpec(
        module="m3_interaction",
        display_name="M3 Interaction",
        short_label="M3 — Log-Log + Area×District",
        formula_summary=(
            "log(price) = b₀ + b₁·log(area)\n"
            "           + b₂·log1p(bedroom) + b₃·log1p(bathroom)\n"
            "           + Σ cₖ·districtₖ\n"
            "           + Σ dₖ·(log(area) × districtₖ)"
        ),
    ),
    ModelSpec(
        module="m4_polynomial",
        display_name="M4 Log-Log Polynomial",
        short_label="M4 — Log-Log Polynomial",
        formula_summary=(
            "log(price) = b₀ + b₁·log(area) + b₂·(log(area))²\n"
            "           + b₃·log1p(bedroom) + b₄·log1p(bathroom)\n"
            "           + Σ cₖ·districtₖ\n"
            "           + Σ dₖ·(log(area) × districtₖ)"
        ),
    ),
    ModelSpec(
        module="m5_room_interaction",
        display_name="M5 Log-Log Area-Room Interaction",
        short_label="M5 — Log-Log Area-Room Interaction",
        formula_summary=(
            "log(price) = b₀ + b₁·log(area)\n"
            "           + b₂·log1p(bedroom) + b₃·log1p(bathroom)\n"
            "           + b₄·(log(area))² + b₅·(log1p(bedroom))²\n"
            "           + b₆·(log1p(bathroom))²\n"
            "           + b₇·log(area)·log1p(bedroom)\n"
            "           + b₈·log(area)·log1p(bathroom)\n"
            "           + b₉·log1p(bedroom)·log1p(bathroom)\n"
            "           + Σ cₖ·districtₖ\n"
            "           + Σ dₖ·(log(area) × districtₖ)"
        ),
    ),
)

MODEL_SPECS_BY_MODULE: dict[str, ModelSpec] = {spec.module: spec for spec in MODEL_SPECS}


@dataclass(frozen=True)
class PredictionResult:
    """Kết quả dự đoán cho 1 căn hộ từ một BaseLinearRegressionModel."""

    model_name: str
    module: str
    price_billion: float
    unit_price_million_per_m2: float
    is_non_positive: bool


def load_metrics(path: Path = METRICS_PATH) -> pd.DataFrame:
    """Đọc bảng đánh giá Train/Test của 5 mô hình từ src/metrics.csv."""
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy bảng chỉ số tại {path}.")
    return pd.read_csv(path)


def load_model(module: str, weights_dir: Path = WEIGHTS_DIR) -> BaseLinearRegressionModel:
    """Tải 1 mô hình từ file .joblib thông qua BaseLinearRegressionModel.load()."""
    weight_path = weights_dir / f"{module}.joblib"
    if not weight_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file weight tại {weight_path}.")

    model = BaseLinearRegressionModel.load(weight_path)
    if not isinstance(model, BaseLinearRegressionModel):
        raise TypeError(
            f"Weight '{weight_path.name}' không kế thừa BaseLinearRegressionModel "
            f"(nhận được {type(model).__name__})."
        )
    return model


def load_all_models(weights_dir: Path = WEIGHTS_DIR) -> dict[str, BaseLinearRegressionModel]:
    """Tải toàn bộ 5 mô hình (M1–M5) dưới dạng ánh xạ module -> BaseLinearRegressionModel."""
    return {spec.module: load_model(spec.module, weights_dir=weights_dir) for spec in MODEL_SPECS}


def get_available_districts(model: BaseLinearRegressionModel | None = None) -> list[str]:
    """Lấy danh sách 26 quận/huyện Hà Nội từ bộ mã hóa của model (fallback về HANOI_DISTRICTS)."""
    if model is not None and model.pipeline_ is not None:
        prep = model.pipeline_.named_steps.get("prep")
        ohe = None
        if hasattr(prep, "named_transformers_"):
            ohe = prep.named_transformers_.get("district")
        elif hasattr(prep, "named_steps") and "base" in prep.named_steps:
            base = prep.named_steps["base"]
            if hasattr(base, "named_transformers_"):
                ohe = base.named_transformers_.get("district")
        if ohe is not None and hasattr(ohe, "categories_") and len(ohe.categories_) > 0:
            return sorted(str(d) for d in ohe.categories_[0])
    return list(HANOI_DISTRICTS)


def load_market_data_optional() -> pd.DataFrame | None:
    """Đọc tập dữ liệu sạch nếu có sẵn trên máy (trả về None nếu chưa tải dataset)."""
    if not CLEAN.exists():
        return None
    return load_clean()


def predict_single(
    model: BaseLinearRegressionModel,
    module: str,
    area: float,
    bedroom_count: int | float | None,
    bathroom_count: int | float | None,
    district_name: str,
) -> PredictionResult:
    """Dự đoán giá 1 căn hộ thông qua giao diện đa hình BaseLinearRegressionModel.predict_one()."""
    if area <= 0:
        raise ValueError("Diện tích (area) phải lớn hơn 0.")
    price = float(
        model.predict_one(
            area=float(area),
            bedroom_count=bedroom_count,
            bathroom_count=bathroom_count,
            district_name=district_name,
        )
    )
    unit_price = price * 1000.0 / float(area)
    return PredictionResult(
        model_name=model.name or MODEL_SPECS_BY_MODULE.get(module, MODEL_SPECS[0]).display_name,
        module=module,
        price_billion=price,
        unit_price_million_per_m2=unit_price,
        is_non_positive=price <= 0.0,
    )


def predict_all_models(
    models: Mapping[str, BaseLinearRegressionModel],
    area: float,
    bedroom_count: int | float | None,
    bathroom_count: int | float | None,
    district_name: str,
) -> pd.DataFrame:
    """Chạy dự đoán song song trên cả 5 mô hình để so sánh trực tiếp cho cùng một căn hộ."""
    rows = []
    for spec in MODEL_SPECS:
        model = models.get(spec.module)
        if model is None:
            continue
        res = predict_single(
            model=model,
            module=spec.module,
            area=area,
            bedroom_count=bedroom_count,
            bathroom_count=bathroom_count,
            district_name=district_name,
        )
        rows.append(
            {
                "module": spec.module,
                "model": res.model_name,
                "short_label": spec.short_label,
                "price_billion": res.price_billion,
                "unit_price_million": res.unit_price_million_per_m2,
                "use_log_target": model.use_log_target,
            }
        )
    return pd.DataFrame(rows)


def build_area_sensitivity_curve(
    model: BaseLinearRegressionModel,
    district_name: str,
    bedroom_count: int | float | None,
    bathroom_count: int | float | None,
    area_min: float = 20.0,
    area_max: float = 300.0,
    n_points: int = 80,
) -> pd.DataFrame:
    """Tạo đường cong độ nhạy (What-If): giá dự đoán khi thay đổi diện tích, giữ nguyên các biến khác."""
    areas = np.linspace(area_min, area_max, n_points)
    X_grid = pd.DataFrame(
        {
            "area": areas,
            "bedroom_count": [bedroom_count] * n_points,
            "bathroom_count": [bathroom_count] * n_points,
            "district_name": [district_name] * n_points,
        }
    )
    preds = np.asarray(model.predict(X_grid), dtype=float)
    return pd.DataFrame(
        {
            "area": areas,
            "predicted_price_billion": preds,
            "predicted_unit_price_million": preds * 1000.0 / areas,
        }
    )


def _format_district_token(token: str) -> str:
    if token == "infrequent_sklearn":
        return "Nhóm khác (<50 tin)"
    return token


def _format_atomic_term(term: str) -> str:
    mapping = {
        "num__area": "Diện tích (area)",
        "num__bedroom_count": "Số phòng ngủ",
        "num__bathroom_count": "Số phòng tắm",
        "log_area__area": "log(area)",
        "log_area__area^2": "(log(area))²",
        "log1p_rooms__bedroom_count": "log1p(Phòng ngủ)",
        "log1p_rooms__bedroom_count^2": "(log1p(Phòng ngủ))²",
        "log1p_rooms__bathroom_count": "log1p(Phòng tắm)",
        "log1p_rooms__bathroom_count^2": "(log1p(Phòng tắm))²",
    }
    if term in mapping:
        return mapping[term]
    if term.endswith("^2") and term[:-2] in mapping:
        return f"({mapping[term[:-2]]})²"
    return term


def format_feature_name(raw_name: str) -> str:
    """Chuyển tên đặc trưng nội bộ của scikit-learn sang nhãn tiếng Việt dễ đọc."""
    name = str(raw_name)

    # Tương tác diện tích × quận ở M3: "log_area__area x district__district_name_<Quận>"
    if " x district__district_name_" in name:
        district = _format_district_token(name.split("district__district_name_", 1)[1])
        return f"log(area) × {district}"

    # Tương tác diện tích × quận ở M4/M5: "area_x_district__district_name_<Quận>"
    if name.startswith("area_x_district__district_name_"):
        district = _format_district_token(name.removeprefix("area_x_district__district_name_"))
        return f"log(area) × {district}"

    # Biến giả quận: "district__district_name_<Quận>"
    if name.startswith("district__district_name_"):
        district = _format_district_token(name.removeprefix("district__district_name_"))
        return f"Quận/Huyện: {district}"

    # Đa thức & tương tác biến số ở M5: "num_poly__..."
    if name.startswith("num_poly__"):
        inner = name.removeprefix("num_poly__")
        parts = inner.split(" ")
        if len(parts) == 2:
            return f"{_format_atomic_term(parts[0])} × {_format_atomic_term(parts[1])}"
        return _format_atomic_term(inner)

    return _format_atomic_term(name)


def get_top_coefficients(model: BaseLinearRegressionModel, top_n: int = 15) -> pd.DataFrame:
    """Trích xuất top N hệ số có độ lớn lớn nhất từ BaseLinearRegressionModel.get_coefficients()."""
    coefs = model.get_coefficients()
    top = coefs.head(top_n)
    return pd.DataFrame(
        {
            "raw_feature": top.index,
            "feature": [format_feature_name(name) for name in top.index],
            "coefficient": top.to_numpy(dtype=float),
            "direction": ["Tăng giá (+)" if v >= 0 else "Giảm giá (-)" for v in top.to_numpy(dtype=float)],
        }
    )


def parse_area_input(
    raw: str,
    min_val: float = AREA_MIN,
    max_val: float = AREA_MAX,
) -> tuple[float | None, str | None]:
    """Chuyển chuỗi diện tích hỗ trợ cả dấu chấm (75.5) và dấu phẩy (75,5).

    Trả về `(value, error_message)`. Nếu hợp lệ, `error_message` là `None`.
    """
    text = str(raw).strip().replace(",", ".")
    if not text:
        return None, f"Vui lòng nhập diện tích từ {min_val:g} đến {max_val:g} m²."
    try:
        val = float(text)
    except ValueError:
        return None, "Giá trị không hợp lệ. Vui lòng nhập số (ví dụ: 75.5 hoặc 75,5)."
    if not np.isfinite(val):
        return None, "Giá trị không hợp lệ."
    if val < min_val or val > max_val:
        return None, f"Diện tích cần nằm trong khoảng {min_val:g} – {max_val:g} m²."
    return val, None
