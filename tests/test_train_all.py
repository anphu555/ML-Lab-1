import pandas as pd
import pytest

from src.train_all import MODEL_MODULES, merge_metrics, parse_args


def test_parse_args_default_and_single_model():
    assert parse_args([]).model == "all"
    assert parse_args(["--model", "m2_log_target"]).model == "m2_log_target"
    with pytest.raises(SystemExit):
        parse_args(["--model", "unknown_model"])


def test_merge_metrics_updates_single_row_and_keeps_order():
    existing = pd.DataFrame([
        {"model": "M1 OLS baseline", "module": "m1_ols", "test_R2": 0.59},
        {"model": "M2 Log-target OLS", "module": "m2_log_target", "test_R2": 0.60},
    ])
    updated = merge_metrics(
        existing,
        [{"model": "M2 Log-target OLS", "module": "m2_log_target", "test_R2": 0.622}],
    )
    assert list(updated["module"]) == ["m1_ols", "m2_log_target"]
    assert updated.loc[updated["module"] == "m1_ols", "test_R2"].item() == pytest.approx(0.59)
    assert updated.loc[updated["module"] == "m2_log_target", "test_R2"].item() == pytest.approx(0.622)


def test_merge_metrics_inserts_new_row_in_canonical_order():
    existing = pd.DataFrame([
        {"model": "M2 Log-target OLS", "module": "m2_log_target", "test_R2": 0.622},
    ])
    updated = merge_metrics(
        existing,
        [{"model": "M1 OLS baseline", "module": "m1_ols", "test_R2": 0.592}],
    )
    assert list(updated["module"]) == MODEL_MODULES[:2]
