import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor

from data.loader import FEATURES
from src.models.m2_log_target import (
    DESCRIPTION,
    NAME,
    REFERENCE_DISTRICT,
    SmearingLogTargetRegressor,
    build_model,
)
from src.post_model_check import extract_design_and_scale


def _synthetic_dataset(n: int = 240, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    # Include REFERENCE_DISTRICT (>=50 rows), another frequent district (>=50 rows),
    # and two rare districts (<50 rows) so min_frequency=50 triggers infrequent grouping.
    districts = (
        [REFERENCE_DISTRICT] * 100
        + ["Cầu Giấy"] * 90
        + ["Hà Đông"] * 45
        + ["Ba Vì"] * 3
        + ["Sơn Tây"] * 2
    )
    assert len(districts) == n
    directions = rng.choice(["Đông", "Tây", "Nam", "Bắc", "Không rõ"], size=n)
    area = rng.uniform(35.0, 200.0, size=n)
    beds = rng.integers(1, 5, size=n).astype(float)
    baths = rng.integers(1, 4, size=n).astype(float)
    beds[rng.random(n) < 0.1] = np.nan
    baths[rng.random(n) < 0.15] = np.nan
    has_project = rng.integers(0, 2, size=n)

    district_bonus = np.where(np.array(districts) == "Cầu Giấy", 0.2, 0.0)
    log_price = (
        -2.5
        + 1.0 * np.log(area)
        + 0.12 * np.log1p(np.nan_to_num(beds, nan=2.0))
        + 0.10 * np.log1p(np.nan_to_num(baths, nan=2.0))
        + 0.08 * has_project
        + district_bonus
        + rng.normal(0.0, 0.15, size=n)
    )
    X = pd.DataFrame({
        "area": area,
        "bedroom_count": beds,
        "bathroom_count": baths,
        "district_name": districts,
        "house_direction": directions,
        "has_project": has_project,
    })[FEATURES]
    y = pd.Series(np.exp(log_price), name="price_billion")
    return X, y


def test_metadata_and_estimator_contract():
    assert isinstance(NAME, str) and NAME
    assert isinstance(DESCRIPTION, str) and DESCRIPTION != "TODO"

    model = build_model()
    assert isinstance(model, SmearingLogTargetRegressor)
    assert isinstance(model, TransformedTargetRegressor)
    assert model.func is np.log
    assert model.inverse_func is np.exp

    cloned = clone(model)
    assert isinstance(cloned, SmearingLogTargetRegressor)


def test_fit_predict_handles_missing_unseen_and_extreme_area():
    X, y = _synthetic_dataset()
    model = build_model().fit(X, y)

    assert hasattr(model, "smearing_factor_")
    assert model.smearing_factor_ >= 1.0

    X_new = pd.DataFrame([
        {
            "area": 80.0,
            "bedroom_count": np.nan,
            "bathroom_count": np.nan,
            "district_name": "Quận Mới Chưa Thấy",
            "house_direction": "Đông Nam",
            "has_project": 1,
        },
        {
            "area": 10_000.0,
            "bedroom_count": 3.0,
            "bathroom_count": 2.0,
            "district_name": REFERENCE_DISTRICT,
            "house_direction": "Không rõ",
            "has_project": 0,
        },
    ])[FEATURES]
    preds = model.predict(X_new)
    assert preds.shape == (2,)
    assert np.all(np.isfinite(preds))
    assert np.all(preds > 0)
    # Power-law scaling keeps extreme 10,000 m² bounded (well below 1e5 tỷ)
    assert preds[1] < 1e5


def test_house_direction_is_dropped():
    X, y = _synthetic_dataset()
    model = build_model().fit(X, y)

    row_a = X.iloc[[0]].copy()
    row_b = X.iloc[[0]].copy()
    row_a["house_direction"] = "Đông"
    row_b["house_direction"] = "Tây Nam"

    np.testing.assert_allclose(model.predict(row_a), model.predict(row_b))


def test_smearing_matches_manual_duan_factor():
    X, y = _synthetic_dataset()
    model = build_model().fit(X, y)

    log_pred = model.regressor_.predict(X)
    expected_phi = float(np.mean(np.exp(np.log(y.to_numpy()) - log_pred)))
    np.testing.assert_allclose(model.smearing_factor_, expected_phi)
    np.testing.assert_allclose(model.predict(X), np.exp(log_pred) * expected_phi)


def test_joblib_roundtrip_and_post_model_check_compat(tmp_path):
    X, y = _synthetic_dataset()
    model = build_model().fit(X, y)

    out = tmp_path / "m2_log_target.joblib"
    joblib.dump(model, out)
    reloaded = joblib.load(out)
    np.testing.assert_allclose(reloaded.predict(X.iloc[:10]), model.predict(X.iloc[:10]))

    X_mat, y_diag, y_hat_diag, scale_name = extract_design_and_scale(reloaded, X, y, force_log=False)
    assert scale_name == "log(price_billion)"
    assert X_mat is not None and X_mat.shape[0] == len(X)
    assert np.all(np.isfinite(X_mat))
    np.testing.assert_allclose(y_diag, np.log(y.to_numpy()))
    assert y_hat_diag.shape == (len(X),)
