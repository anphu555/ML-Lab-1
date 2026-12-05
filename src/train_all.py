"""Train implemented models on the shared split, save weights, and update metrics.csv.

Usage:
    python -m src.train_all                        # train all implemented models
    python -m src.train_all --model m2_log_target  # train one model & update its row
Outputs: src/metrics.csv, src/weights/<module>.joblib
"""
import argparse
import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from data.loader import load_split
from src.evaluate import regression_metrics

MODEL_MODULES = ["m1_ols", "m2_log_target", "m3_poly", "m4_ridge", "m5_lasso"]
SRC_DIR = ROOT / "src"
WEIGHTS_DIR = SRC_DIR / "weights"
METRICS_PATH = SRC_DIR / "metrics.csv"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one or all implemented models and update src/metrics.csv."
    )
    parser.add_argument(
        "--model",
        default="all",
        choices=["all", *MODEL_MODULES],
        help="Model module to train (default: all).",
    )
    return parser.parse_args(argv)


def merge_metrics(existing: pd.DataFrame | None, new_rows: list[dict]) -> pd.DataFrame:
    """Replace matching module rows in existing metrics and sort in canonical order."""
    new_df = pd.DataFrame(new_rows)
    if existing is not None and not existing.empty:
        kept = existing[~existing["module"].isin(new_df["module"])]
        table = pd.concat([kept, new_df], ignore_index=True)
    else:
        table = new_df
    order = {name: i for i, name in enumerate(MODEL_MODULES)}
    table = table.sort_values(
        by="module",
        key=lambda s: s.map(lambda m: order.get(m, len(order))),
        kind="stable",
    ).reset_index(drop=True)
    return table


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    targets = MODEL_MODULES if args.model == "all" else [args.model]

    X_train, X_test, y_train, y_test = load_split()
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for mod_name in targets:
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
        joblib.dump(model, WEIGHTS_DIR / f"{mod_name}.joblib")
        print(f"trained {mod.NAME}: test R2={row['test_R2']:.3f} RMSE={row['test_RMSE']:.3f} tỷ")

    if not rows:
        print("no models trained; metrics.csv unchanged.")
        return

    existing: pd.DataFrame | None = None
    if args.model != "all" and Path(METRICS_PATH).exists():
        existing = pd.read_csv(METRICS_PATH)

    table = merge_metrics(existing, rows)
    table.to_csv(METRICS_PATH, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
