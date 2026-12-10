"""Unit tests cho tầng dự đoán (src/predictor.py) và hàm dựng biểu đồ của ứng dụng Streamlit (src/app.py)."""
import numpy as np

from src.app import (
    render_district_comparison_figure,
    render_model_predictions_chart,
    render_room_sensitivity_figure,
)
from src.models.abstract import BaseLinearRegressionModel
from src.predictor import (
    HANOI_DISTRICTS,
    INFREQUENT_DISTRICTS,
    MODEL_SPECS,
    build_area_sensitivity_curve,
    build_district_comparison,
    build_room_sensitivity,
    compute_uncertainty_band,
    format_feature_name,
    get_available_districts,
    get_input_warnings,
    get_top_coefficients,
    load_all_models,
    load_metrics,
    load_segment_residuals,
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


def test_segment_residuals_and_uncertainty_bands():
    seg_df = load_segment_residuals()
    assert len(seg_df) == 25
    assert set(seg_df["module"]) == {spec.module for spec in MODEL_SPECS}
    required_cols = {
        "module",
        "segment",
        "min_price",
        "max_price",
        "n_samples",
        "seg_MAE",
        "within_20pct_%",
        "ratio_q10",
        "ratio_q90",
        "add_q10",
        "add_q90",
    }
    assert required_cols.issubset(seg_df.columns)

    # Log-target model (M4) across representative segments
    for price, expected_seg in (
        (2.0, "< 3 tỷ"),
        (4.5, "3 – 6 tỷ"),
        (8.0, "6 – 10 tỷ"),
        (15.0, "10 – 20 tỷ"),
        (35.0, "> 20 tỷ"),
    ):
        band = compute_uncertainty_band("m4_polynomial", price, True, seg_df)
        assert band.segment == expected_seg
        assert band.method == "multiplicative"
        assert np.isclose(band.pct20_low, price * 0.8)
        assert np.isclose(band.pct20_high, price * 1.2)
        assert 0.0 <= band.p10_low <= band.p90_high

    # Additive model (M1) handles non-positive prediction safely
    band_m1_neg = compute_uncertainty_band("m1_baseline", -2.0, False, seg_df)
    assert band_m1_neg.segment == "< 3 tỷ"
    assert band_m1_neg.method == "additive"
    assert band_m1_neg.pct20_low is None and band_m1_neg.pct20_high is None
    assert 0.0 <= band_m1_neg.p10_low <= band_m1_neg.p90_high


def test_input_warnings_for_extrapolation_and_other_districts():
    # Normal interior input: no warnings
    assert get_input_warnings(area=75.0, district_name="Cầu Giấy", is_non_positive=False) == []
    assert get_input_warnings(area=20.0, district_name="Cầu Giấy", is_non_positive=False) == []
    assert get_input_warnings(area=300.0, district_name="Cầu Giấy", is_non_positive=False) == []

    # Low area extrapolation + Other district + non-positive price
    warns_low = get_input_warnings(area=18.5, district_name="Ba Vì", is_non_positive=True)
    codes_low = {w.code for w in warns_low}
    assert codes_low == {"non_positive_price", "extrapolation_low_area", "infrequent_district"}

    # High area extrapolation
    warns_high = get_input_warnings(area=350.0, district_name="Hoàn Kiếm", is_non_positive=False)
    assert [w.code for w in warns_high] == ["extrapolation_high_area"]

    # Every infrequent district triggers infrequent_district warning
    for d in INFREQUENT_DISTRICTS:
        codes = {w.code for w in get_input_warnings(area=80.0, district_name=d)}
        assert "infrequent_district" in codes


def test_room_sensitivity_and_district_comparison_and_figures():
    models = load_all_models()
    m4 = models["m4_polynomial"]

    bed_df, bath_df = build_room_sensitivity(
        model=m4,
        district_name="Cầu Giấy",
        area=80.0,
        bedroom_count=2,
        bathroom_count=2,
    )
    assert len(bed_df) == 6 and len(bath_df) == 6
    assert np.all(np.isfinite(bed_df["predicted_price_billion"]))
    assert np.all(np.isfinite(bath_df["predicted_price_billion"]))
    assert np.isclose(float(bed_df.loc[bed_df["is_current"], "delta_vs_current"].iloc[0]), 0.0)
    assert np.isclose(float(bath_df.loc[bath_df["is_current"], "delta_vs_current"].iloc[0]), 0.0)

    # Extended room count (> 6) and missing rooms (None)
    bed_ext, _ = build_room_sensitivity(m4, "Cầu Giấy", 150.0, bedroom_count=8, bathroom_count=3)
    assert bed_ext["rooms"].max() == 8
    bed_none, bath_none = build_room_sensitivity(m4, "Nam Từ Liêm", 75.0, bedroom_count=None, bathroom_count=None)
    assert not bed_none["is_current"].any() and not bath_none["is_current"].any()

    # District comparison (collapsed Other group: 20 main + 1 Other = 21)
    dist_cg = build_district_comparison(m4, 80.0, 2, 2, current_district="Cầu Giấy", collapse_infrequent=True)
    assert len(dist_cg) == 21
    assert dist_cg["predicted_price_billion"].is_monotonic_decreasing
    assert int(dist_cg["is_selected"].sum()) == 1
    assert np.isclose(float(dist_cg.loc[dist_cg["is_selected"], "delta_vs_current"].iloc[0]), 0.0)

    # District comparison when selecting an Other district
    dist_bv = build_district_comparison(m4, 80.0, 2, 2, current_district="Ba Vì", collapse_infrequent=True)
    assert len(dist_bv) == 21
    sel_row = dist_bv[dist_bv["is_selected"]].iloc[0]
    assert "Ba Vì" in sel_row["label"] and "Other" in sel_row["label"]

    # Full 26 districts mode
    dist_all = build_district_comparison(m4, 80.0, 2, 2, current_district="Cầu Giấy", collapse_infrequent=False)
    assert len(dist_all) == 26

    # Smoke-test Plotly figure builders
    all_preds = predict_all_models(models, 80.0, 2, 2, "Cầu Giấy")
    assert len(render_model_predictions_chart(all_preds, "m4_polynomial").data) == 1
    assert len(render_room_sensitivity_figure(bed_df, bath_df, 2, 2).data) >= 2
    assert len(render_district_comparison_figure(dist_cg).data) == 1
