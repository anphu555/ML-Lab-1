import numpy as np
import pandas as pd

from data.loader import FEATURES
from src.models.abstract import BaseLinearRegressionModel
from src.models.m1_baseline import M1BaselineModel
from src.models.m2_log_log import M2LogLogModel
from src.models.m3_interaction import M3InteractionModel
from src.models.m5_room_interaction import M5RoomInteractionModel


def _synthetic_dataset(n: int = 240, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    districts = (
        ["Nam Từ Liêm"] * 100
        + ["Cầu Giấy"] * 90
        + ["Hà Đông"] * 45
        + ["Ba Vì"] * 3
        + ["Sơn Tây"] * 2
    )
    assert len(districts) == n
    area = rng.uniform(35.0, 200.0, size=n)
    beds = rng.integers(1, 5, size=n).astype(float)
    baths = rng.integers(1, 4, size=n).astype(float)
    beds[rng.random(n) < 0.1] = np.nan
    baths[rng.random(n) < 0.15] = np.nan

    district_bonus = np.where(np.array(districts) == "Cầu Giấy", 0.2, 0.0)
    log_price = (
        -2.5
        + 1.0 * np.log(area)
        + 0.12 * np.log1p(np.nan_to_num(beds, nan=2.0))
        + 0.10 * np.log1p(np.nan_to_num(baths, nan=2.0))
        + district_bonus
        + rng.normal(0.0, 0.15, size=n)
    )
    X = pd.DataFrame({
        "area": area,
        "bedroom_count": beds,
        "bathroom_count": baths,
        "district_name": districts,
    })[FEATURES]
    y = pd.Series(np.exp(log_price), name="price_billion")
    return X, y


def test_m1_and_m2_inherit_abstract_and_fit_predict(tmp_path):
    X, y = _synthetic_dataset()
    X_new = pd.DataFrame([
        {
            "area": 80.0,
            "bedroom_count": np.nan,
            "bathroom_count": np.nan,
            "district_name": "Quận Mới Chưa Thấy",
        },
        {
            "area": 150.0,
            "bedroom_count": 3.0,
            "bathroom_count": 2.0,
            "district_name": "Nam Từ Liêm",
        },
    ])[FEATURES]

    for cls in (M1BaselineModel, M2LogLogModel, M3InteractionModel, M5RoomInteractionModel):
        model = cls()
        assert isinstance(model, BaseLinearRegressionModel)
        model.fit(X, y)

        preds = model.predict(X_new)
        assert preds.shape == (2,)
        assert np.all(np.isfinite(preds))

        one_pred = model.predict_one(
            area=75.0, bedroom_count=2, bathroom_count=2, district_name="Cầu Giấy"
        )
        assert isinstance(one_pred, float) and np.isfinite(one_pred)

        metrics = model.evaluate(X, y)
        assert set(metrics.keys()) == {"MAE", "MSE", "RMSE", "R2", "MAPE_%"}

        coefs = model.get_coefficients()
        assert len(coefs) > 0 and np.all(np.isfinite(coefs.to_numpy()))

        out = model.save(tmp_path / f"{cls.__name__}.joblib")
        reloaded = BaseLinearRegressionModel.load(out)
        np.testing.assert_allclose(reloaded.predict(X.iloc[:10]), model.predict(X.iloc[:10]))


def test_m2_duan_smearing_matches_manual_calculation():
    X, y = _synthetic_dataset()
    model = M2LogLogModel().fit(X, y)

    log_pred = model.pipeline_.predict(X[list(model.features)])
    expected_phi = float(np.mean(np.exp(np.log(y.to_numpy()) - log_pred)))
    assert model.smearing_factor_ >= 1.0
    np.testing.assert_allclose(model.smearing_factor_, expected_phi)
    np.testing.assert_allclose(model.predict(X), np.exp(log_pred) * expected_phi)


def test_m3_adds_area_district_interaction_terms():
    X, y = _synthetic_dataset()
    model = M3InteractionModel().fit(X, y)

    coefs = model.get_coefficients()
    district_terms = [name for name in coefs.index if name.startswith("district__")]
    interaction_terms = [name for name in coefs.index if " x " in name]

    assert model.use_log_target is True
    assert len(district_terms) > 0
    assert len(interaction_terms) == len(district_terms)
    assert all("log_area__area" in name for name in interaction_terms)
    assert model.smearing_factor_ >= 1.0


def test_m5_adds_area_room_and_district_interactions():
    X, y = _synthetic_dataset()
    model = M5RoomInteractionModel().fit(X, y)

    coefs = model.get_coefficients()
    num_poly_terms = [name for name in coefs.index if name.startswith("num_poly__")]
    district_terms = [name for name in coefs.index if name.startswith("district__")]
    area_district_terms = [name for name in coefs.index if name.startswith("area_x_district__")]

    assert model.use_log_target is True
    # 3 bậc 1 + 3 bình phương + 3 cặp tương tác (area-bed, area-bath, bed-bath) = 9
    assert len(num_poly_terms) == 9
    assert any("log_area__area log1p_rooms__bedroom_count" in name for name in num_poly_terms)
    assert any("log_area__area log1p_rooms__bathroom_count" in name for name in num_poly_terms)
    assert any("log1p_rooms__bedroom_count log1p_rooms__bathroom_count" in name for name in num_poly_terms)
    assert len(area_district_terms) == len(district_terms)
    assert model.smearing_factor_ >= 1.0
