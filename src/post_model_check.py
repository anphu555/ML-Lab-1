"""Kiểm định mô hình SAU KHI huấn luyện Linear Regression (đọc từ Parquet/CSV).

Nguồn dữ liệu mặc định:
    dataset/processed/vietnam_real_estates_clean.csv

Chức năng:
    1. Đọc trực tiếp file dữ liệu, parse `published_at` (nếu có) và chia
       Train/Test (80/20, seed=42) mà không phụ thuộc vào `data/loader.py`.
    2. Tải mô hình đã lưu ở `src/weights/<module>.joblib` (hoặc fit mới với `--refit`).
    3. Kiểm định các giả định Gauss-Markov (#2-#5) trên phần dư của tập Train:
       - Tuyến tính (Residuals vs Fitted + LOWESS)
       - Phương sai đồng nhất (Scale-Location, Breusch-Pagan, tỷ lệ std qua 10 deciles)
       - Sai số độc lập theo thời gian (Durbin-Watson theo `published_at`, residual drift theo tháng)
       - Không tương quan giữa X và sai số (Residuals vs từng feature)
       - Phân phối chuẩn của phần dư (Q-Q plot, Skewness, Excess Kurtosis, Jarque-Bera)
    4. Tính điểm đòn bẩy (Leverage h_ii), khoảng cách Cook (Cook's Distance), Adjusted R^2, AIC, BIC.
    5. Đánh giá tổng quát hóa (MAE, RMSE, R^2, MAPE) trên Train/Test và cắt lát sai số theo phân khúc giá.

Cách chạy:
    python -m src.post_model_check --model m1_ols
    python -m src.post_model_check --model all --data dataset/processed/vietnam_real_estates_clean.csv
    python -m src.post_model_check --model m2_log_target --refit
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse, stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson


# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN VÀ DANH SÁCH BIẾN
# ==============================================================================
DEFAULT_DATA = ROOT / "dataset" / "processed" / "vietnam_real_estates_clean.csv"
FIG_DIR = ROOT / "eda" / "output" / "figures" / "post_model"
MODEL_DIR = ROOT / "src" / "weights"
OUT_DIR = ROOT / "eda" / "output"

SEED = 42
TEST_SIZE = 0.2
TARGET = "price_billion"
MODEL_FEATURES = [
    "area",
    "bedroom_count",
    "bathroom_count",
    "district_name",
]
ALL_MODEL_MODULES = ["m1_ols", "m2_log_target", "m3_poly", "m4_ridge", "m5_lasso"]

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False


# ==============================================================================
# BƯỚC 0: ĐỌC DỮ LIỆU TRỰC TIẾP VÀ CHIA TRAIN/TEST
# ==============================================================================
def load_split_from_data(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đọc trực tiếp Parquet/CSV, tạo các cột cần thiết và chia Train/Test (80/20, seed=42)."""
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại: {data_path}")

    print(f"[Bước 0] Đọc trực tiếp dữ liệu: {data_path} ...")
    if data_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path, low_memory=False)
    if "published_at" in df.columns:
        df["published_at"] = pd.to_datetime(df["published_at"], format="mixed", errors="coerce")
    if TARGET not in df.columns and "price" in df.columns:
        df[TARGET] = df["price"] / 1e9

    train_idx, test_idx = train_test_split(df.index, test_size=TEST_SIZE, random_state=SEED)
    df_train = df.loc[train_idx].copy()
    df_test = df.loc[test_idx].copy()
    print(f"  -> Đã tải {len(df):,} dòng (Train = {len(df_train):,}, Test = {len(df_test):,}).")
    return df_train, df_test


def compute_metrics_billion(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    """Tính 5 chỉ số chuẩn (MAE, MSE, RMSE, R^2, MAPE %) theo đơn vị tỷ VND."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_t, y_p))
    return {
        "MAE": round(float(mean_absolute_error(y_t, y_p)), 4),
        "MSE": round(mse, 4),
        "RMSE": round(float(np.sqrt(mse)), 4),
        "R2": round(float(r2_score(y_t, y_p)), 4),
        "MAPE_%": round(float(np.mean(np.abs((y_t - y_p) / y_t)) * 100.0), 4),
    }


def save_figure(fig: plt.Figure, filename: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ==============================================================================
# CÁC HÀM TRÍCH XUẤT MÔ HÌNH, LEVERAGE VÀ COOK'S DISTANCE
# ==============================================================================
def load_or_fit_model(mod_name: str, X_train: pd.DataFrame, y_train: pd.Series, refit: bool):
    """Tải model đã lưu từ `src/weights/<mod_name>.joblib`, hoặc fit mới từ `src/models/`."""
    mod = importlib.import_module(f"src.models.{mod_name}")
    joblib_path = MODEL_DIR / f"{mod_name}.joblib"
    if not refit and joblib_path.exists():
        model = joblib.load(joblib_path)
        source = str(joblib_path)
    else:
        model = mod.build_model()
        model.fit(X_train, y_train)
        source = "fit mới trên tập Train"
    return mod, model, source


def extract_design_and_scale(model, X_train: pd.DataFrame, y_train: pd.Series, force_log: bool):
    """Tách ma trận thiết kế X sau tiền xử lý và xác định thang kiểm định phần dư.

    Lưu ý quan trọng:
        Nếu model là M2 dùng `TransformedTargetRegressor(func=np.log)` thì các giả định
        Gauss-Markov phải kiểm tra trên thang `log(y)` (nơi OLS tối thiểu hóa sai số bình phương),
        không phải thang tỷ VND gốc.
    """
    est = model
    scale_name = "raw (price_billion)"
    y_diag = y_train.to_numpy(dtype=float)

    if isinstance(model, TransformedTargetRegressor):
        est = model.regressor_
        if model.func is np.log or force_log:
            scale_name = "log(price_billion)"
            y_diag = np.log(y_diag)
        elif model.func is not None:
            scale_name = "transformed_target"
            y_diag = np.asarray(model.func(y_diag), dtype=float)
        y_hat_diag = np.asarray(est.predict(X_train), dtype=float)
    elif force_log:
        scale_name = "log(price_billion)"
        y_diag = np.log(y_diag)
        y_hat_diag = np.log(np.clip(model.predict(X_train), 1e-6, None))
    else:
        y_hat_diag = np.asarray(model.predict(X_train), dtype=float)

    # Lấy ma trận X sau bước tiền xử lý (ColumnTransformer / Scaler / OHE)
    X_mat = None
    if isinstance(est, Pipeline) and len(est.steps) >= 2:
        X_trans = est[:-1].transform(X_train)
        if sparse.issparse(X_trans):
            if X_trans.shape[1] <= 300:  # Tránh tràn RAM nếu pipeline đa thức quá rộng
                X_mat = X_trans.toarray().astype(float)
        else:
            X_mat = np.asarray(X_trans, dtype=float)
    return X_mat, y_diag, y_hat_diag, scale_name


def compute_leverage_and_cooks(X_mat: np.ndarray, resid: np.ndarray) -> dict:
    """Tính chính xác đòn bẩy h_ii và Cook's Distance D_i bằng phân rã SVD thu gọn.

    Vì n ≈ 89.000 nên KHÔNG được tạo ma trận chiếu H = X(X^T X)^(-1)X^T kích thước n x n
    (sẽ tốn hàng trăm GB RAM). Thay vào đó dùng phân rã SVD: X_c = U S V^T, khi đó
    đường chéo của ma trận chiếu chính là h_ii = sum_k (U_{ik}^2), chạy chưa tới 1 giây!
    """
    n = X_mat.shape[0]
    X_with_const = np.column_stack([np.ones(n, dtype=float), X_mat])

    # Phân rã SVD thu gọn (an toàn ngay cả khi ma trận gần suy biến)
    u, s, _ = np.linalg.svd(X_with_const, full_matrices=False)
    tol = np.finfo(float).eps * max(X_with_const.shape) * s[0]
    rank = int(np.sum(s > tol))
    u_r = u[:, :rank]

    # Đòn bẩy h_ii nằm trong đoạn [0, 1]
    h = np.sum(u_r ** 2, axis=1)

    # Phần dư chuẩn hóa (internally studentized residual) và Cook's Distance
    dof = max(n - rank, 1)
    mse = float(np.sum(resid ** 2) / dof)
    one_minus_h = np.clip(1.0 - h, 1e-12, None)
    std_resid = resid / np.sqrt(mse * one_minus_h)
    cooks_d = (resid ** 2 / (rank * mse)) * (h / (one_minus_h ** 2))
    # Với điểm đơn lẻ có h_ii = 1 (vd. quận chỉ có 1 mẫu), Cook's D không xác định (vô cực)
    cooks_d = np.where(h >= 1.0 - 1e-10, np.inf, cooks_d)

    return {
        "rank": rank,
        "mse": mse,
        "leverage": h,
        "std_resid": std_resid,
        "cooks_d": cooks_d,
        "cond_number": float(s[0] / s[rank - 1]) if rank > 0 else np.nan,
    }


# ==============================================================================
# HÀM CHẨN ĐOÁN CHÍNH CHO 1 MÔ HÌNH
# ==============================================================================
def diagnose_model(
    mod_name: str,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    data_path: Path,
    refit: bool = False,
    force_log: bool = False,
) -> dict:
    X_train, y_train = df_train[MODEL_FEATURES], df_train[TARGET]
    X_test, y_test = df_test[MODEL_FEATURES], df_test[TARGET]

    mod, model, source = load_or_fit_model(mod_name, X_train, y_train, refit=refit)
    print(f"\n=== Kiểm định sau model: {mod.NAME} ({mod_name} | nguồn: {source}) ===")

    # 1. Đánh giá sai số dự báo trên Train & Test (cùng đơn vị tỷ VND)
    pred_train = np.asarray(model.predict(X_train), dtype=float)
    pred_test = np.asarray(model.predict(X_test), dtype=float)
    train_metrics = compute_metrics_billion(y_train, pred_train)
    test_metrics = compute_metrics_billion(y_test, pred_test)

    # 2. Tính phần dư trên thang kiểm định (raw hoặc log)
    X_mat, y_diag, y_hat_diag, scale_name = extract_design_and_scale(model, X_train, y_train, force_log)
    resid = y_diag - y_hat_diag
    n = len(resid)

    # 3. Giả định GM #5: Phần dư phân phối chuẩn (Skew, Kurtosis, Jarque-Bera)
    z_simple = (resid - resid.mean()) / (resid.std(ddof=1) + 1e-12)
    jb_stat, jb_p = stats.jarque_bera(resid)
    normality = {
        "resid_mean": round(float(resid.mean()), 6),
        "resid_std": round(float(resid.std(ddof=1)), 4),
        "resid_skew": round(float(pd.Series(resid).skew()), 4),
        "resid_excess_kurtosis": round(float(pd.Series(resid).kurt()), 4),
        "jarque_bera_stat": round(float(jb_stat), 2),
        "jarque_bera_p": float(jb_p),
        "pct_abs_z_gt_3": round(float(100.0 * np.mean(np.abs(z_simple) > 3.0)), 3),
    }

    # 4. Giả định GM #2: Phương sai đồng nhất (tỷ lệ độ phân tán phần dư qua 10 deciles Fitted)
    fitted_deciles = pd.qcut(pd.Series(y_hat_diag), q=10, duplicates="drop")
    dec_std = pd.Series(resid).groupby(fitted_deciles, observed=True).std()
    dec_iqr = pd.Series(resid).groupby(fitted_deciles, observed=True).apply(
        lambda s: float(s.quantile(0.75) - s.quantile(0.25))
    )
    homo = {
        "resid_std_max_over_min_across_fitted_deciles": round(float(dec_std.max() / dec_std.min()), 2),
        "resid_iqr_max_over_min_across_fitted_deciles": round(float(dec_iqr.max() / dec_iqr.min()), 2),
    }

    # 5. Giả định GM #3: Độc lập giữa các sai số (Durbin-Watson theo thời gian nếu còn `published_at`)
    has_time = "published_at" in df_train.columns and df_train["published_at"].notna().any()
    if has_time:
        valid_time = df_train["published_at"].notna().to_numpy()
        ts_valid = df_train.loc[valid_time, "published_at"]
        resid_valid = resid[valid_time]
        time_order = np.argsort(ts_valid.to_numpy())
        dw_time = float(durbin_watson(resid_valid[time_order]))
        months_arr = ts_valid.dt.to_period("M").astype(str).to_numpy()
        monthly_resid = (
            pd.DataFrame({"month": months_arr, "resid": resid_valid})
            .groupby("month")["resid"]
            .agg(["count", "mean", "median", "std"])
            .sort_index()
        )
        autocorr = {
            "durbin_watson_time_ordered": round(dw_time, 4),
            "monthly_mean_resid_min": round(float(monthly_resid["mean"].min()), 4),
            "monthly_mean_resid_max": round(float(monthly_resid["mean"].max()), 4),
            "monthly_resid": [
                {"month": str(idx), **{k: round(float(v), 4) for k, v in row.items()}}
                for idx, row in monthly_resid.iterrows()
            ],
        }
    else:
        dw_time = float(durbin_watson(resid))
        monthly_resid = pd.DataFrame()
        autocorr = {
            "durbin_watson_time_ordered": round(dw_time, 4),
            "monthly_mean_resid_min": None,
            "monthly_mean_resid_max": None,
            "monthly_resid": [],
        }

    # 6. Giả định GM #4: Không có tương quan giữa biến đầu vào X và sai số
    gm4_items = [
        ("area", df_train["area"]),
        ("bedroom_count", df_train["bedroom_count"]),
        ("bathroom_count", df_train["bathroom_count"]),
    ]
    if has_time:
        start_date = df_train["published_at"].min()
        gm4_items.append(
            ("days_since_start", (df_train["published_at"] - start_date).dt.total_seconds() / 86400.0)
        )
    gm4_corrs = {}
    for col, s in gm4_items:
        valid = s.notna().to_numpy()
        gm4_corrs[col] = {
            "pearson": round(float(np.corrcoef(s.to_numpy()[valid], resid[valid])[0, 1]), 5),
            "spearman": round(float(stats.spearmanr(s.to_numpy()[valid], resid[valid]).statistic), 5),
        }

    # 7. Breusch-Pagan, Leverage, Cook's Distance, Adjusted R^2, AIC, BIC
    influence_summary = {}
    top_influential = []
    lev_arr = None
    std_resid_arr = z_simple

    if X_mat is not None:
        X_with_const = np.column_stack([np.ones(n, dtype=float), X_mat])
        bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(resid, X_with_const)
        homo["breusch_pagan_lm"] = round(float(bp_lm), 2)
        homo["breusch_pagan_lm_p"] = float(bp_lm_p)
        homo["breusch_pagan_f"] = round(float(bp_f), 2)
        homo["breusch_pagan_f_p"] = float(bp_f_p)

        lc = compute_leverage_and_cooks(X_mat, resid)
        rank = lc["rank"]
        lev_arr = lc["leverage"]
        std_resid_arr = lc["std_resid"]
        cooks_arr = lc["cooks_d"]

        # Ngưỡng tiêu chuẩn từ sách giáo khoa: leverage > 2p/n, Cook's D > 4/n và > 1.0
        lev_thr_2 = 2.0 * rank / n
        lev_thr_3 = 3.0 * rank / n
        cooks_thr = 4.0 / n

        rss = float(np.sum(resid ** 2))
        sst = float(np.sum((y_diag - y_diag.mean()) ** 2))
        r2_diag = 1.0 - rss / sst
        adj_r2_diag = 1.0 - (1.0 - r2_diag) * (n - 1) / max(n - rank, 1)
        log_lik = -0.5 * n * (np.log(2 * np.pi * rss / n) + 1.0)
        aic = float(2 * rank - 2 * log_lik)
        bic = float(np.log(n) * rank - 2 * log_lik)

        # Lấy Top 10 điểm ảnh hưởng mạnh nhất (Cook's D hữu hạn lớn nhất)
        finite_cooks = np.where(np.isfinite(cooks_arr), cooks_arr, -1.0)
        for pos in np.argsort(finite_cooks)[::-1][:10]:
            row = df_train.iloc[pos]
            proj_or_ward = (
                row["project_name"] if pd.notna(row.get("project_name"))
                else (
                    row["ward_name"] if pd.notna(row.get("ward_name"))
                    else "-"
                )
            )
            top_influential.append({
                "district_name": str(row["district_name"]),
                "area": round(float(row["area"]), 1),
                "bedroom_count": None if pd.isna(row["bedroom_count"]) else int(row["bedroom_count"]),
                "bathroom_count": None if pd.isna(row["bathroom_count"]) else int(row["bathroom_count"]),
                "actual_price_billion": round(float(row[TARGET]), 2),
                "pred_price_billion": round(float(pred_train[pos]), 2),
                "leverage": round(float(lev_arr[pos]), 5),
                "cooks_d": round(float(cooks_arr[pos]), 4) if np.isfinite(cooks_arr[pos]) else None,
                "name": str(proj_or_ward)[:65],
            })

        influence_summary = {
            "design_cols": int(X_mat.shape[1]),
            "rank_with_intercept": rank,
            "condition_number": round(lc["cond_number"], 2),
            "r2_diag_scale": round(r2_diag, 4),
            "adj_r2_diag_scale": round(adj_r2_diag, 4),
            "aic_diag_scale": round(aic, 1),
            "bic_diag_scale": round(bic, 1),
            "leverage_threshold_2p_over_n": round(lev_thr_2, 6),
            "n_high_leverage_gt_2p_over_n": int(np.sum(lev_arr > lev_thr_2)),
            "n_high_leverage_gt_3p_over_n": int(np.sum(lev_arr > lev_thr_3)),
            "n_singleton_leverage_eq_1": int(np.sum(lev_arr >= 1.0 - 1e-10)),
            "cooks_threshold_4_over_n": round(cooks_thr, 7),
            "n_cooks_gt_4_over_n": int(np.sum(cooks_arr > cooks_thr)),
            "n_cooks_gt_0_5": int(np.sum(np.isfinite(cooks_arr) & (cooks_arr > 0.5))),
            "n_cooks_gt_1_0": int(np.sum(np.isfinite(cooks_arr) & (cooks_arr > 1.0))),
            "max_finite_cooks_d": round(float(finite_cooks.max()), 4),
        }

    # 8. Phân tích sai số theo phân khúc giá trên tập Test (đơn vị tỷ VND)
    test_eval = df_test.copy()
    test_eval["pred"] = pred_test
    test_eval["err"] = test_eval[TARGET] - test_eval["pred"]
    test_eval["abs_err"] = test_eval["err"].abs()
    test_eval["ape_pct"] = test_eval["abs_err"] / test_eval[TARGET] * 100.0

    price_bins = [0, 4, 7, 12, 25, np.inf]
    price_labels = ["<4 tỷ", "4–7 tỷ", "7–12 tỷ", "12–25 tỷ", ">25 tỷ"]
    test_eval["price_bucket"] = pd.cut(test_eval[TARGET], bins=price_bins, labels=price_labels)
    slice_price = []
    for lbl, g in test_eval.groupby("price_bucket", observed=True):
        slice_price.append({
            "bucket": str(lbl),
            "count": int(len(g)),
            "MAE": round(float(g["abs_err"].mean()), 3),
            "RMSE": round(float(np.sqrt((g["err"] ** 2).mean())), 3),
            "MAPE_%": round(float(g["ape_pct"].mean()), 2),
            "bias_mean_err": round(float(g["err"].mean()), 3),
        })

    # --- VẼ 2 BỘ BIỂU ĐỒ CHẨN ĐOÁN PHẦN DƯ ---
    rng = np.random.default_rng(SEED)
    samp_idx = rng.choice(n, size=min(15_000, n), replace=False)

    # Bộ 1: 4 biểu đồ chẩn đoán chuẩn OLS (Residuals vs Fitted, Scale-Location, Q-Q, Leverage)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    yh_s = y_hat_diag[samp_idx]
    re_s = resid[samp_idx]
    lo_x, hi_x = np.quantile(yh_s, [0.002, 0.995])
    lo_y, hi_y = np.quantile(re_s, [0.002, 0.998])
    m_zoom = (yh_s >= lo_x) & (yh_s <= hi_x) & (re_s >= lo_y) & (re_s <= hi_y)

    # (1) Residuals vs Fitted
    axes[0, 0].scatter(yh_s[m_zoom], re_s[m_zoom], s=5, alpha=0.22, color="#4C72B0", rasterized=True)
    axes[0, 0].axhline(0.0, color="black", ls="--", lw=1.2)
    lw_rf = lowess(re_s[m_zoom], yh_s[m_zoom], frac=0.25, return_sorted=True)
    axes[0, 0].plot(lw_rf[:, 0], lw_rf[:, 1], color="crimson", lw=2.2, label="Đường LOWESS")
    axes[0, 0].set_title(f"1. Residuals vs Fitted ({scale_name})")
    axes[0, 0].set_xlabel("Giá trị dự báo (Fitted)")
    axes[0, 0].set_ylabel("Phần dư (Residuals)")
    axes[0, 0].legend()

    # (2) Scale-Location
    sr_s = np.sqrt(np.abs(std_resid_arr[samp_idx]))
    sr_hi = np.quantile(sr_s, 0.995)
    m_sl = (yh_s >= lo_x) & (yh_s <= hi_x) & (sr_s <= sr_hi)
    axes[0, 1].scatter(yh_s[m_sl], sr_s[m_sl], s=5, alpha=0.22, color="#55A868", rasterized=True)
    lw_sl = lowess(sr_s[m_sl], yh_s[m_sl], frac=0.25, return_sorted=True)
    axes[0, 1].plot(lw_sl[:, 0], lw_sl[:, 1], color="crimson", lw=2.2, label="Đường LOWESS")
    axes[0, 1].set_title(
        f"2. Scale–Location (Phương sai đồng nhất)\nstd max/min qua 10 deciles = {homo['resid_std_max_over_min_across_fitted_deciles']}x"
    )
    axes[0, 1].set_xlabel("Giá trị dự báo (Fitted)")
    axes[0, 1].set_ylabel("√|Phần dư chuẩn hóa|")
    axes[0, 1].legend()

    # (3) Normal Q-Q Plot
    z_samp = np.clip(std_resid_arr[samp_idx], -10, 10)
    (osm, osr), _ = stats.probplot(z_samp, dist="norm")
    axes[1, 0].scatter(osm, osr, s=6, alpha=0.35, color="#8172B2", rasterized=True)
    axes[1, 0].plot(osm, osm, color="crimson", ls="--", lw=1.8, label="Đường chuẩn (y = x)")
    axes[1, 0].set_ylim(-6, 6)
    axes[1, 0].set_title(
        f"3. Normal Q–Q Plot (cắt ±6σ)\nskew={normality['resid_skew']:.2f}, excess kurt={normality['resid_excess_kurtosis']:.1f}"
    )
    axes[1, 0].set_xlabel("Phân vị lý thuyết (Normal)")
    axes[1, 0].set_ylabel("Phần dư chuẩn hóa")
    axes[1, 0].legend()

    # (4) Residuals vs Leverage
    if lev_arr is not None:
        h_s = lev_arr[samp_idx]
        z_s = std_resid_arr[samp_idx]
        h_cap = min(np.quantile(h_s, 0.999) * 1.2, 0.5)
        m_lv = (h_s <= h_cap) & (np.abs(z_s) <= 15)
        axes[1, 1].scatter(h_s[m_lv], z_s[m_lv], s=6, alpha=0.25, color="#C44E52", rasterized=True)
        axes[1, 1].axhline(0.0, color="black", ls="--", lw=1.0)
        axes[1, 1].axhline(3.0, color="orange", ls=":", lw=1.2)
        axes[1, 1].axhline(-3.0, color="orange", ls=":", lw=1.2)
        axes[1, 1].axvline(influence_summary["leverage_threshold_2p_over_n"], color="navy", ls="--", lw=1.2, label="Ngưỡng 2p/n")
        axes[1, 1].set_title(
            f"4. Residuals vs Leverage\nCook's D > 1: {influence_summary['n_cooks_gt_1_0']} điểm | max D = {influence_summary['max_finite_cooks_d']:.2f}"
        )
        axes[1, 1].set_xlabel("Điểm đòn bẩy (Leverage $h_{ii}$)")
        axes[1, 1].set_ylabel("Phần dư chuẩn hóa")
        axes[1, 1].legend()
    else:
        axes[1, 1].text(0.5, 0.5, "Ma trận X quá rộng để tính SVD trực tiếp", ha="center", va="center")
        axes[1, 1].set_axis_off()

    fig.suptitle(f"Chẩn đoán sau model — {mod.NAME} ({mod_name})", fontsize=13, y=1.01)
    plt.tight_layout()
    diag_fig = save_figure(fig, f"{mod_name}_diagnostics.png")

    # Bộ 2: Phần dư theo Diện tích, Quận và Thời gian (GM #3 & #4)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    area_s = df_train["area"].to_numpy()[samp_idx]
    m_a = (area_s <= 350) & (re_s >= lo_y) & (re_s <= hi_y)
    axes[0].scatter(area_s[m_a], re_s[m_a], s=5, alpha=0.2, color="#4C72B0", rasterized=True)
    axes[0].axhline(0.0, color="black", ls="--", lw=1.0)
    lw_a = lowess(re_s[m_a], area_s[m_a], frac=0.25, return_sorted=True)
    axes[0].plot(lw_a[:, 0], lw_a[:, 1], color="crimson", lw=2.2)
    axes[0].set_title(f"Phần dư vs Diện tích (≤350 m²)\nSpearman ρ = {gm4_corrs['area']['spearman']:+.3f}")
    axes[0].set_xlabel("Diện tích (m²)")
    axes[0].set_ylabel(f"Phần dư ({scale_name})")

    top10_tr = df_train["district_name"].value_counts().head(10).index.tolist()
    tmp_d = pd.DataFrame({"district": df_train["district_name"].to_numpy(), "resid": resid})
    tmp_d = tmp_d[tmp_d["district"].isin(top10_tr)]
    sns.boxplot(data=tmp_d, y="district", x="resid", order=top10_tr, showfliers=False, ax=axes[1], color="#55A868")
    axes[1].axvline(0.0, color="crimson", ls="--", lw=1.2)
    axes[1].set_title("Phần dư tại Top 10 quận nhiều tin nhất")
    axes[1].set_xlabel(f"Phần dư ({scale_name})")
    axes[1].set_ylabel("")

    if not monthly_resid.empty:
        axes[2].plot(monthly_resid.index, monthly_resid["mean"], marker="o", lw=2.2, color="crimson", label="Mean phần dư")
        axes[2].plot(monthly_resid.index, monthly_resid["median"], marker="s", lw=1.8, color="#4C72B0", label="Median phần dư")
        axes[2].axhline(0.0, color="black", ls="--", lw=1.0)
        axes[2].tick_params(axis="x", rotation=40)
        axes[2].set_title(f"Trôi phần dư theo thời gian\nDurbin–Watson = {dw_time:.3f}")
        axes[2].set_ylabel(f"Phần dư ({scale_name})")
        axes[2].legend(fontsize=8)
    else:
        tmp_bed = pd.DataFrame({
            "bedroom_count": df_train["bedroom_count"].fillna(-1).astype(int).astype(str).to_numpy(),
            "resid": resid,
        })
        tmp_bed["bedroom_count"] = tmp_bed["bedroom_count"].replace("-1", "NaN")
        bed_order = [str(k) for k in range(1, 6) if str(k) in set(tmp_bed["bedroom_count"])]
        if "NaN" in set(tmp_bed["bedroom_count"]):
            bed_order.append("NaN")
        sns.boxplot(data=tmp_bed, x="bedroom_count", y="resid", order=bed_order, showfliers=False, ax=axes[2], color="#8172B2")
        axes[2].axhline(0.0, color="crimson", ls="--", lw=1.2)
        axes[2].set_title(f"Phần dư theo số phòng ngủ\nDurbin–Watson = {dw_time:.3f}")
        axes[2].set_xlabel("bedroom_count")
        axes[2].set_ylabel(f"Phần dư ({scale_name})")

    plt.tight_layout()
    feat_fig = save_figure(fig, f"{mod_name}_resid_vs_features.png")

    def _rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return str(p)

    result = {
        "data_path": _rel(data_path),
        "module": mod_name,
        "model_name": mod.NAME,
        "description": getattr(mod, "DESCRIPTION", ""),
        "diagnostic_scale": scale_name,
        "train_metrics_billion": train_metrics,
        "test_metrics_billion": test_metrics,
        "normality_gm5": normality,
        "homoscedasticity_gm2": homo,
        "autocorrelation_gm3": autocorr,
        "feature_resid_corr_gm4": gm4_corrs,
        "influence_and_inference": influence_summary,
        "top_10_influential_train": top_influential,
        "test_slice_by_price": slice_price,
        "figures": [_rel(diag_fig), _rel(feat_fig)],
    }

    (OUT_DIR / f"post_model_{mod_name}_metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_post_report(result, OUT_DIR / f"post_model_{mod_name}_report.md")
    print(
        f"  -> Train R2={train_metrics['R2']:.4f} RMSE={train_metrics['RMSE']:.3f} | "
        f"Test R2={test_metrics['R2']:.4f} RMSE={test_metrics['RMSE']:.3f} MAE={test_metrics['MAE']:.3f} tỷ"
    )
    return result


def write_post_report(res: dict, out_path: Path) -> None:
    """Xuất báo cáo chẩn đoán hậu mô hình dạng Markdown tiếng Việt."""
    tr = res["train_metrics_billion"]
    te = res["test_metrics_billion"]
    gm2 = res["homoscedasticity_gm2"]
    gm3 = res["autocorrelation_gm3"]
    gm5 = res["normality_gm5"]
    inf = res["influence_and_inference"]

    lines = [
        f"# Báo Cáo Kiểm Định Sau Khi Có Model — {res['model_name']} (`{res['module']}`)\n",
        f"- **File dữ liệu nguồn:** `{res['data_path']}`",
        f"- **Mô tả model:** {res['description']}",
        f"- **Thang kiểm định phần dư:** `{res['diagnostic_scale']}`\n",
        "## 1. Đánh giá Tổng quát hóa (Đơn vị: tỷ VND)\n",
        "| Tập | MAE (tỷ) | RMSE (tỷ) | $R^2$ | MAPE (%) |",
        "|---|---:|---:|---:|---:|",
        f"| **Train** | {tr['MAE']:.3f} | {tr['RMSE']:.3f} | {tr['R2']:.4f} | {tr['MAPE_%']:.2f}% |",
        f"| **Test** | {te['MAE']:.3f} | {te['RMSE']:.3f} | {te['R2']:.4f} | {te['MAPE_%']:.2f}% |\n",
        "## 2. Kiểm định Giả định Gauss–Markov (#2–#5) trên Train\n",
        "| Giả định | Chỉ số kiểm định | Kết quả |",
        "|---|---|---|",
        f"| **GM #2: Phương sai đồng nhất** | Tỷ lệ `std(e)` qua 10 deciles Fitted; Breusch–Pagan | **{gm2['resid_std_max_over_min_across_fitted_deciles']}x** (IQR: {gm2['resid_iqr_max_over_min_across_fitted_deciles']}x); BP LM={gm2.get('breusch_pagan_lm', 'N/A')} (p={gm2.get('breusch_pagan_lm_p', 0):.2e}) |",
        (
            f"| **GM #3: Độc lập / Thời gian** | Durbin–Watson (sắp theo `published_at`); Biên độ mean resid tháng | DW = **{gm3['durbin_watson_time_ordered']:.4f}**; mean tháng ∈ `[{gm3['monthly_mean_resid_min']:+.3f}, {gm3['monthly_mean_resid_max']:+.3f}]` |"
            if gm3["monthly_mean_resid_min"] is not None
            else f"| **GM #3: Độc lập** | Durbin–Watson (theo thứ tự dòng; `published_at` đã bỏ ở EDA 2) | DW = **{gm3['durbin_watson_time_ordered']:.4f}** |"
        ),
        (
            f"| **GM #4: $Cov(x_j, \\epsilon)=0$** | Spearman(area, e) / Spearman(days, e) | area: `{res['feature_resid_corr_gm4']['area']['spearman']:+.4f}`, time: `{res['feature_resid_corr_gm4']['days_since_start']['spearman']:+.4f}` |"
            if "days_since_start" in res["feature_resid_corr_gm4"]
            else f"| **GM #4: $Cov(x_j, \\epsilon)=0$** | Spearman(area, e) / Spearman(bedroom_count, e) | area: `{res['feature_resid_corr_gm4']['area']['spearman']:+.4f}`, bedroom: `{res['feature_resid_corr_gm4']['bedroom_count']['spearman']:+.4f}` |"
        ),
        f"| **GM #5: Phần dư chuẩn** | Skewness, Excess Kurtosis, Jarque–Bera, % $\\|z\\| > 3$ | skew=**{gm5['resid_skew']:.3f}**, kurt=**{gm5['resid_excess_kurtosis']:.2f}**, JB p={gm5['jarque_bera_p']:.2e}, `|z|>3`: **{gm5['pct_abs_z_gt_3']}%** |\n",
    ]

    if inf:
        lines.extend([
            "## 3. Suy diễn, Leverage & Cook's Distance\n",
            f"- **Adjusted $R^2$:** `{inf['adj_r2_diag_scale']:.4f}` | **AIC:** `{inf['aic_diag_scale']:,.1f}` | **BIC:** `{inf['bic_diag_scale']:,.1f}` | **Condition #:** `{inf['condition_number']:.2f}`",
            f"- **High Leverage** ($h_{{ii}} > 2p/n = {inf['leverage_threshold_2p_over_n']:.5f}$): **{inf['n_high_leverage_gt_2p_over_n']:,}** dòng (trong đó **{inf['n_singleton_leverage_eq_1']}** dòng có $h_{{ii}} = 1.0$).",
            f"- **Cook's Distance:** $D_i > 4/n$: **{inf['n_cooks_gt_4_over_n']:,}** dòng | $D_i > 0.5$: **{inf['n_cooks_gt_0_5']}** | $D_i > 1.0$: **{inf['n_cooks_gt_1_0']}** | Max finite $D_i$ = **{inf['max_finite_cooks_d']:.4f}**.\n",
            "### Top 10 điểm ảnh hưởng mạnh nhất (Cook's Distance cao nhất trên Train)\n",
            "| Quận | DT (m²) | PN | WC | Giá thực (tỷ) | Dự báo (tỷ) | Leverage | Cook's D | Dự án / Phường |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for pt in res["top_10_influential_train"]:
            bed = "-" if pt["bedroom_count"] is None else str(pt["bedroom_count"])
            bath = "-" if pt["bathroom_count"] is None else str(pt["bathroom_count"])
            cd = "∞" if pt["cooks_d"] is None else f"{pt['cooks_d']:.4f}"
            lines.append(
                f"| {pt['district_name']} | {pt['area']:.1f} | {bed} | {bath} | "
                f"{pt['actual_price_billion']:.2f} | {pt['pred_price_billion']:.2f} | "
                f"{pt['leverage']:.5f} | {cd} | {pt['name']} |"
            )

    lines.extend([
        "\n## 4. Phân tích Sai số theo Phân khúc Giá (Test — tỷ VND)\n",
        "| Khoảng giá | Số mẫu | MAE (tỷ) | RMSE (tỷ) | MAPE (%) | Bias (mean $y - \\hat{y}$) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for sl in res["test_slice_by_price"]:
        lines.append(
            f"| {sl['bucket']} | {sl['count']:,} | {sl['MAE']:.3f} | {sl['RMSE']:.3f} | "
            f"{sl['MAPE_%']:.2f}% | {sl['bias_mean_err']:+.3f} |"
        )

    lines.extend([
        "\n## 5. Biểu đồ đã sinh\n",
        f"- `eda/output/figures/post_model/{res['module']}_diagnostics.png`",
        f"- `eda/output/figures/post_model/{res['module']}_resid_vs_features.png`\n",
    ])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kiểm định phần dư và đánh giá mô hình sau khi train (đọc trực tiếp từ Parquet/CSV)."
    )
    parser.add_argument(
        "--data",
        "--csv",
        dest="data_path",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Đường dẫn tới file Parquet/CSV (mặc định: {DEFAULT_DATA}).",
    )
    parser.add_argument(
        "--model",
        default="m1_ols",
        help="Tên module trong src/models/ (vd: m1_ols, m2_log_target) hoặc 'all'.",
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Huấn luyện lại model trên Train thay vì đọc file .joblib đã lưu.",
    )
    parser.add_argument(
        "--log-scale-diagnostics",
        action="store_true",
        help="Ép kiểm định phần dư trên thang log(price_billion).",
    )
    args = parser.parse_args()

    df_train, df_test = load_split_from_data(args.data_path)
    targets = ALL_MODEL_MODULES if args.model == "all" else [args.model]

    for mod_name in targets:
        try:
            diagnose_model(
                mod_name,
                df_train=df_train,
                df_test=df_test,
                data_path=args.data_path,
                refit=args.refit,
                force_log=args.log_scale_diagnostics,
            )
        except NotImplementedError as exc:
            print(f"Bỏ qua {mod_name} (chưa triển khai): {exc}")


if __name__ == "__main__":
    main()
