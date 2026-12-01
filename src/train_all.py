"""Train every implemented model on the shared split, save it, and write a comparison table.

Usage:  python -m src.train_all
Outputs: results/metrics.csv, results/models/<module>.joblib
"""
import importlib
import time

import joblib
import pandas as pd

from src.data import ROOT, load_split
from src.evaluate import regression_metrics

MODEL_MODULES = ["m1_ols", "m2_log_target", "m3_poly", "m4_ridge", "m5_lasso"]
OUT = ROOT / "results"


def main() -> None:
    X_train, X_test, y_train, y_test = load_split()
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    rows = []
    for mod_name in MODEL_MODULES:
        mod = importlib.import_module(f"src.models.{mod_name}")
        try:
            model = mod.build_model()
        except NotImplementedError as e:
            print(f"skip {mod_name}: {e}")
            continue
        t0 = time.time()
        model.fit(X_train, y_train)
        fit_s = time.time() - t0
        row = {"model": mod.NAME, "module": mod_name, "fit_seconds": round(fit_s, 2)}
        row |= {f"train_{k}": v for k, v in regression_metrics(y_train, model.predict(X_train)).items()}
        row |= {f"test_{k}": v for k, v in regression_metrics(y_test, model.predict(X_test)).items()}
        rows.append(row)
        joblib.dump(model, OUT / "models" / f"{mod_name}.joblib")
        print(f"trained {mod.NAME}: test R2={row['test_R2']:.3f} RMSE={row['test_RMSE']:.3f} tỷ")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
