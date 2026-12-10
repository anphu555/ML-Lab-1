"""Shared metrics. All models are scored in the same unit (tỷ VND) on the same test set."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
        # MAPE is easy to explain to app users ("off by X% on average").
        "MAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
    }
