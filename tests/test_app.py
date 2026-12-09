"""Unit tests cho tầng dự đoán (src/predictor.py) và hàm dựng biểu đồ của ứng dụng Streamlit (src/app.py)."""
import numpy as np

from src.models.abstract import BaseLinearRegressionModel
from src.predictor import (
    HANOI_DISTRICTS,
    MODEL_SPECS,
    build_area_sensitivity_curve,
    format_feature_name,
    get_available_districts,
    get_top_coefficients,
    load_all_models,
    load_metrics,
    parse_area_input,
    predict_all_models,
    predict_single,
)


def test_load_all_five_models_as_abstract_subclasses():
    models = load_all_models()
    assert len(models) == 5
    assert set(models.keys()) == {spec.module for spec in MODEL_SPECS}
    for module, model in models.items():
        assert isinstance(model, BaseLinearRegressionModel), f"{module} must inherit BaseLinearRegressionModel"
        assert model.pipeline_ is not None


def test_metrics_csv_covers_all_five_models():
    metrics_df = load_metrics()
    assert set(metrics_df["module"]) == {spec.module for spec in MODEL_SPECS}
    required_cols = {"model", "module", "train_R2", "test_R2", "test_MAE", "test_RMSE", "test_MAPE_%"}
    assert required_cols.issubset(metrics_df.columns)


def test_all_26_districts_supported_across_all_5_models():
    models = load_all_models()
    districts = get_available_districts(models["m1_baseline"])
    assert len(districts) == 26
    assert districts == list(HANOI_DISTRICTS)

    for module, model in models.items():
        for district in districts:
            res = predict_single(
                model=model,
                module=module,
                area=80.0,
                bedroom_count=2,
                bathroom_count=2,
                district_name=district,
            )
            assert np.isfinite(res.price_billion)
            assert np.isfinite(res.unit_price_million_per_m2)
            if model.use_log_target:
                assert res.price_billion > 0.0
                assert res.is_non_positive is False


def test_m1_non_positive_flag_and_m2_to_m5_always_positive():
    models = load_all_models()
    res_m1 = predict_single(
        model=models["m1_baseline"],
        module="m1_baseline",
        area=20.0,
        bedroom_count=1,
        bathroom_count=1,
        district_name="Thanh Oai",
    )
    assert res_m1.is_non_positive is True

    for mod in ("m2_log_log", "m3_interaction", "m4_polynomial", "m5_room_interaction"):
        res = predict_single(
            model=models[mod],
            module=mod,
            area=20.0,
            bedroom_count=1,
            bathroom_count=1,
            district_name="Thanh Oai",
        )
        assert res.price_billion > 0.0
        assert res.is_non_positive is False


def test_predict_all_models_and_missing_rooms_imputation():
    models = load_all_models()
    df_known = predict_all_models(models, area=75.0, bedroom_count=2, bathroom_count=2, district_name="Cầu Giấy")
    assert len(df_known) == 5
    assert np.all(np.isfinite(df_known["price_billion"].to_numpy()))

    df_missing = predict_all_models(models, area=75.0, bedroom_count=None, bathroom_count=None, district_name="Nam Từ Liêm")
    assert len(df_missing) == 5
    assert np.all(np.isfinite(df_missing["price_billion"].to_numpy()))


def test_area_sensitivity_curve_and_coefficient_formatting():
    models = load_all_models()
    for module, model in models.items():
        curve = build_area_sensitivity_curve(
            model=model,
            district_name="Cầu Giấy",
            bedroom_count=2,
            bathroom_count=2,
            area_min=20.0,
            area_max=200.0,
            n_points=20,
        )
        assert len(curve) == 20
        assert np.all(np.isfinite(curve["predicted_price_billion"].to_numpy()))

        top_df = get_top_coefficients(model, top_n=10)
        assert len(top_df) == 10
        for label in top_df["feature"]:
            assert "district__district_name_" not in label
            assert "area_x_district__" not in label
            assert "num_poly__" not in label
            assert "infrequent_sklearn" not in label


def test_format_feature_name_examples():
    assert format_feature_name("district__district_name_Hoàn Kiếm") == "Quận/Huyện: Hoàn Kiếm"
    assert format_feature_name("district__district_name_infrequent_sklearn") == "Quận/Huyện: Nhóm khác (<50 tin)"
    assert format_feature_name("log_area__area x district__district_name_Tây Hồ") == "log(area) × Tây Hồ"
    assert format_feature_name("area_x_district__district_name_Cầu Giấy") == "log(area) × Cầu Giấy"
    assert format_feature_name("num_poly__log_area__area^2") == "(log(area))²"
    assert (
        format_feature_name("num_poly__log_area__area log1p_rooms__bedroom_count")
        == "log(area) × log1p(Phòng ngủ)"
    )


def test_parse_area_input_accepts_dot_and_comma():
    val_dot, err_dot = parse_area_input("75.5")
    assert val_dot == 75.5 and err_dot is None

    val_comma, err_comma = parse_area_input(" 75,5 ")
    assert val_comma == 75.5 and err_comma is None

    val_two_dec, err_two_dec = parse_area_input("120,25")
    assert val_two_dec == 120.25 and err_two_dec is None

    val_bad, err_bad = parse_area_input("abc")
    assert val_bad is None and err_bad is not None

    val_oob, err_oob = parse_area_input("600,5")
    assert val_oob is None and err_oob is not None
