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
SEGMENT_RESIDUALS_PATH = ROOT / "src" / "segment_residuals.csv"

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
# Ngưỡng cảnh báo ngoại suy (dưới p0.1 ≈ 22 m² và trên p99 = 300 m² trên tập sạch)
EXTRAPOLATION_AREA_MIN = 20.0
EXTRAPOLATION_AREA_MAX = 300.0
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


@dataclass(frozen=True)
class UncertaintyBand:
    """Dải bất định tham khảo (±20% và phân vị phần dư P10–P90 theo phân khúc giá trên tập Test)."""

    segment: str
    n_samples: int
    seg_mae: float
    within_20pct: float
    pct20_low: float | None
    pct20_high: float | None
    p10_low: float
    p90_high: float
    method: str  # "multiplicative" (M2–M5) hoặc "additive" (M1)


@dataclass(frozen=True)
class InputWarning:
    """Cảnh báo miền dữ liệu / ngoại suy cho tổ hợp đầu vào hiện tại."""

    code: str
    title: str
    message: str


def load_metrics(path: Path = METRICS_PATH) -> pd.DataFrame:
    """Đọc bảng đánh giá Train/Test của 5 mô hình từ src/metrics.csv."""
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy bảng chỉ số tại {path}.")
    return pd.read_csv(path)


def load_segment_residuals(path: Path = SEGMENT_RESIDUALS_PATH) -> pd.DataFrame:
    """Đọc bảng thống kê phần dư thực nghiệm theo 5 phân khúc giá trên tập Test."""
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy bảng phần dư theo phân khúc tại {path}.")
    return pd.read_csv(path)


def compute_uncertainty_band(
    module: str,
    price_billion: float,
    use_log_target: bool,
    segment_residuals_df: pd.DataFrame,
) -> UncertaintyBand:
    """Tính dải ±20% và khoảng phân vị phần dư thực nghiệm 80% (P10–P90) theo phân khúc giá."""
    sub = segment_residuals_df[segment_residuals_df["module"] == module]
    if sub.empty:
        raise ValueError(f"Không tìm thấy thống kê phần dư cho mô hình '{module}'.")

    price = float(price_billion)
    matched = sub[(sub["min_price"] <= price) & (price < sub["max_price"])]
    if matched.empty:
        # Dự phòng cho biên số thực cực trị
        matched = sub.iloc[[0]] if price < float(sub["min_price"].min()) else sub.iloc[[-1]]
    row = matched.iloc[0]

    pct20_low = price * 0.8 if price > 0.0 else None
    pct20_high = price * 1.2 if price > 0.0 else None

    if use_log_target and price > 0.0:
        p10_low = max(0.0, price * float(row["ratio_q10"]))
        p90_high = max(p10_low, price * float(row["ratio_q90"]))
        method = "multiplicative"
    else:
        p10_low = max(0.0, price + float(row["add_q10"]))
        p90_high = max(p10_low, price + float(row["add_q90"]))
        method = "additive"

    return UncertaintyBand(
        segment=str(row["segment"]),
        n_samples=int(row["n_samples"]),
        seg_mae=float(row["seg_MAE"]),
        within_20pct=float(row["within_20pct_%"]),
        pct20_low=pct20_low,
        pct20_high=pct20_high,
        p10_low=p10_low,
        p90_high=p90_high,
        method=method,
    )


def get_input_warnings(
    area: float,
    district_name: str,
    is_non_positive: bool = False,
) -> list[InputWarning]:
    """Trả về danh sách cảnh báo ngoại suy diện tích, quận thuộc nhóm Other và giá không dương."""
    warnings: list[InputWarning] = []

    if is_non_positive:
        warnings.append(
            InputWarning(
                code="non_positive_price",
                title="Giá dự đoán ≤ 0 (M1 Baseline)",
                message=(
                    "Mô hình thang gốc **M1 Baseline** dự đoán giá ≤ 0 cho căn hộ diện tích nhỏ ở khu vực "
                    "giá thấp. Đây là hạn chế tự nhiên của OLS cộng tính không ràng buộc; hãy thử chuyển sang "
                    "**M2 – M5** (dùng log-target + Duan's Smearing) để đảm bảo giá luôn dương."
                ),
            )
        )

    area_val = float(area)
    if area_val < EXTRAPOLATION_AREA_MIN:
        warnings.append(
            InputWarning(
                code="extrapolation_low_area",
                title=f"Cảnh báo ngoại suy — Diện tích rất nhỏ (< {EXTRAPOLATION_AREA_MIN:g} m²)",
                message=(
                    f"Diện tích **{area_val:.1f} m²** nằm dưới ngưỡng **{EXTRAPOLATION_AREA_MIN:g} m²** "
                    "(chỉ chiếm **0.055%** dữ liệu sạch, dưới phân vị 0.1%). Dự đoán mang tính ngoại suy "
                    "ở biên dưới nên độ tin cậy thấp hơn đáng kể."
                ),
            )
        )
    elif area_val > EXTRAPOLATION_AREA_MAX:
        warnings.append(
            InputWarning(
                code="extrapolation_high_area",
                title=f"Cảnh báo ngoại suy — Diện tích siêu lớn (> {EXTRAPOLATION_AREA_MAX:g} m²)",
                message=(
                    f"Diện tích **{area_val:.1f} m²** vượt ngưỡng **{EXTRAPOLATION_AREA_MAX:g} m²** "
                    "(phân vị 99% của dữ liệu, top 1% căn hộ siêu sang/penthouse). Các mô hình đa thức và "
                    "tương tác (**M3 – M5**) có thể ngoại suy mạnh tại vùng này và phương sai sai số rất lớn."
                ),
            )
        )

    if district_name in INFREQUENT_DISTRICTS:
        other_list = ", ".join(sorted(INFREQUENT_DISTRICTS))
        warnings.append(
            InputWarning(
                code="infrequent_district",
                title=f"Cảnh báo quận ít dữ liệu — Nhóm Other ({district_name})",
                message=(
                    f"**{district_name}** có dưới 50 tin trên tập Train nên One-Hot Encoding gộp chung với "
                    f"5 huyện khác ({other_list}) vào nhóm **`Other`**. Mô hình dùng chung một hệ số cho cả "
                    "6 địa bàn này, nên độ phân tách giá theo địa phương bị hạn chế và độ bất định cao hơn."
                ),
            )
        )

    return warnings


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


def build_room_sensitivity(
    model: BaseLinearRegressionModel,
    district_name: str,
    area: float,
    bedroom_count: int | float | None,
    bathroom_count: int | float | None,
    max_rooms: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tạo bảng độ nhạy giá dự đoán khi thay đổi số phòng ngủ hoặc số phòng tắm tại input hiện tại."""
    base_price = float(
        model.predict_one(
            area=float(area),
            bedroom_count=bedroom_count,
            bathroom_count=bathroom_count,
            district_name=district_name,
        )
    )

    bed_hi = min(ROOM_MAX, max(max_rooms, int(bedroom_count) if bedroom_count is not None else max_rooms))
    bath_hi = min(ROOM_MAX, max(max_rooms, int(bathroom_count) if bathroom_count is not None else max_rooms))
    bed_vals = list(range(ROOM_MIN, bed_hi + 1))
    bath_vals = list(range(ROOM_MIN, bath_hi + 1))

    X_bed = pd.DataFrame(
        {
            "area": [float(area)] * len(bed_vals),
            "bedroom_count": bed_vals,
            "bathroom_count": [bathroom_count] * len(bed_vals),
            "district_name": [district_name] * len(bed_vals),
        }
    )
    bed_preds = np.asarray(model.predict(X_bed), dtype=float)
    bed_df = pd.DataFrame(
        {
            "rooms": bed_vals,
            "predicted_price_billion": bed_preds,
            "delta_vs_current": bed_preds - base_price,
            "pct_vs_current": np.where(base_price > 0, (bed_preds - base_price) / base_price * 100.0, np.nan),
            "is_current": [bedroom_count is not None and r == int(bedroom_count) for r in bed_vals],
        }
    )

    X_bath = pd.DataFrame(
        {
            "area": [float(area)] * len(bath_vals),
            "bedroom_count": [bedroom_count] * len(bath_vals),
            "bathroom_count": bath_vals,
            "district_name": [district_name] * len(bath_vals),
        }
    )
    bath_preds = np.asarray(model.predict(X_bath), dtype=float)
    bath_df = pd.DataFrame(
        {
            "rooms": bath_vals,
            "predicted_price_billion": bath_preds,
            "delta_vs_current": bath_preds - base_price,
            "pct_vs_current": np.where(base_price > 0, (bath_preds - base_price) / base_price * 100.0, np.nan),
            "is_current": [bathroom_count is not None and r == int(bathroom_count) for r in bath_vals],
        }
    )

    return bed_df, bath_df


def build_district_comparison(
    model: BaseLinearRegressionModel,
    area: float,
    bedroom_count: int | float | None,
    bathroom_count: int | float | None,
    current_district: str,
    collapse_infrequent: bool = True,
) -> pd.DataFrame:
    """So sánh giá dự đoán giữa các quận/huyện Hà Nội cho đúng căn hộ đang nhập."""
    all_districts = get_available_districts(model)
    if collapse_infrequent:
        main_districts = [d for d in all_districts if d not in INFREQUENT_DISTRICTS]
        # Đại diện duy nhất cho 6 huyện gộp nhóm Other (vì model trả về đúng cùng 1 giá trị)
        other_rep = current_district if current_district in INFREQUENT_DISTRICTS else sorted(INFREQUENT_DISTRICTS)[0]
        target_districts = main_districts + [other_rep]
    else:
        target_districts = all_districts

    X_grid = pd.DataFrame(
        {
            "area": [float(area)] * len(target_districts),
            "bedroom_count": [bedroom_count] * len(target_districts),
            "bathroom_count": [bathroom_count] * len(target_districts),
            "district_name": target_districts,
        }
    )
    preds = np.asarray(model.predict(X_grid), dtype=float)

    current_price = float(
        model.predict_one(
            area=float(area),
            bedroom_count=bedroom_count,
            bathroom_count=bathroom_count,
            district_name=current_district,
        )
    )

    labels = []
    is_selected = []
    is_other = []
    for d in target_districts:
        in_other = d in INFREQUENT_DISTRICTS
        is_other.append(in_other)
        if collapse_infrequent and in_other:
            if current_district in INFREQUENT_DISTRICTS:
                labels.append(f"{current_district} (Nhóm Other)")
                is_selected.append(True)
            else:
                labels.append("Nhóm Other (6 huyện <50 tin)")
                is_selected.append(False)
        else:
            labels.append(d)
            is_selected.append(d == current_district)

    df = pd.DataFrame(
        {
            "district": target_districts,
            "label": labels,
            "predicted_price_billion": preds,
            "unit_price_million": preds * 1000.0 / float(area),
            "delta_vs_current": preds - current_price,
            "is_selected": is_selected,
            "is_other": is_other,
        }
    )
    return df.sort_values("predicted_price_billion", ascending=False).reset_index(drop=True)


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
