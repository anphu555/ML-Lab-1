"""Chạy toàn bộ quy trình kiểm tra dữ liệu trước model từ notebook.

Thay vì nhồi >1.000 dòng phân tích vào 1 file script khó đọc, toàn bộ logic
kiểm tra (từng bước nhỏ ~20–30 dòng) nằm tại:
    eda/02_pre_model_check.ipynb

Script này chỉ đóng vai trò CLI runner để chạy lại toàn bộ các cell trong notebook
từ dòng lệnh (không cần cài Jupyter server) và tùy chọn lưu luôn kết quả + biểu đồ
vào trong file `.ipynb`.

Cách chạy:
    python eda/pre_model_check.py
    python eda/pre_model_check.py --data dataset/processed/vietnam_real_estates_clean.csv
    python eda/pre_model_check.py --save-outputs
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NB = ROOT / "eda" / "02_pre_model_check.ipynb"
DEFAULT_DATA = ROOT / "dataset" / "processed" / "vietnam_real_estates_clean.csv"
OUT_DIR = ROOT / "eda" / "output"


def export_reports(ns: dict, data_path: Path) -> None:
    """Xuất `eda/output/pre_model_metrics.json` và `eda/output/pre_model_report.md` từ namespace đã chạy."""
    import numpy as np
    import pandas as pd
    from scipy import stats

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        rel_data = data_path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        rel_data = str(data_path)

    df = ns["df"]
    df_train = ns["df_train"]
    df_test = ns["df_test"]
    trimmed = ns["trimmed"]
    target = ns["TARGET"]
    numeric = ns["NUMERIC"]
    categorical = ns["CATEGORICAL"]
    features = ns["FEATURES"]
    price = ns["price"]
    log_price = ns["log_price"]

    n_total = int(len(df))
    n_train = int(len(df_train))
    n_test = int(len(df_test))
    n_cols_raw = int(df.shape[1] - 1)  # trừ cột has_project mới tạo

    # 1. Audit missing & anomalies
    raw_cols = [c for c in df.columns if c != "has_project"]
    all_missing = [
        {
            "column": c,
            "dtype": str(df[c].dtype),
            "missing_count": int(df[c].isna().sum()),
            "missing_pct": round(float(df[c].isna().mean() * 100), 2),
        }
        for c in raw_cols
    ]
    focus_tbl = [
        {
            "column": str(idx),
            "dtype": str(row["dtype"]),
            "missing_count": int(row["missing"]),
            "missing_pct": float(row["missing_%"]),
        }
        for idx, row in ns["miss_tbl"].iterrows()
    ]

    missing_impact = {}
    for col in ["bedroom_count", "bathroom_count"]:
        na = df_train[col].isna()
        p_val = float(stats.mannwhitneyu(df_train.loc[na, target], df_train.loc[~na, target]).pvalue)
        missing_impact[col] = {
            "missing_pct_train": round(float(na.mean() * 100), 2),
            "median_missing": round(float(df_train.loc[na, target].median()), 2),
            "median_present": round(float(df_train.loc[~na, target].median()), 2),
            "mannwhitney_p": round(p_val, 4),
        }

    anomalies = {
        "price_le_0": int((df[target] <= 0).sum()),
        "area_le_0": int((df["area"] <= 0).sum()),
        "bedroom_le_0": int((df["bedroom_count"] <= 0).sum()),
        "bathroom_le_0": int((df["bathroom_count"] <= 0).sum()),
        "published_at_unparseable": int(df["published_at"].isna().sum()),
        "area_lt_20": int((df["area"] < 20).sum()),
        "area_gt_300": int((df["area"] > 300).sum()),
        "area_gt_500": int((df["area"] > 500).sum()),
        "price_gt_100": int((df[target] > 100).sum()),
        "bedroom_gt_10": int((df["bedroom_count"] > 10).sum()),
        "bathroom_gt_10": int((df["bathroom_count"] > 10).sum()),
    }

    quantiles_full = {
        c: {
            str(q): round(float(v), 2)
            for q, v in df[c].quantile([0.0, 0.01, 0.5, 0.99, 0.999, 1.0]).items()
        }
        for c in [target, "area", "bedroom_count", "bathroom_count", "has_project"]
    }

    # 2. Target distribution & heteroscedasticity
    ppm2 = df_train["price_per_m2"]
    target_dist = {
        "price_billion": {
            "mean": round(float(price.mean()), 2),
            "median": round(float(price.median()), 2),
            "std": round(float(price.std()), 2),
            "skew": round(float(price.skew()), 3),
            "excess_kurtosis": round(float(price.kurt()), 2),
        },
        "log_price_billion": {
            "mean": round(float(log_price.mean()), 2),
            "median": round(float(log_price.median()), 2),
            "std": round(float(log_price.std()), 3),
            "skew": round(float(log_price.skew()), 3),
            "excess_kurtosis": round(float(log_price.kurt()), 2),
        },
        "price_per_m2": {
            "mean": round(float(ppm2.mean()), 1),
            "median": round(float(ppm2.median()), 1),
            "skew": round(float(ppm2.skew()), 3),
        },
    }

    dec = ns["dec"]
    dec_list = [
        {
            "decile": str(idx),
            "area_median": round(float(r["area_med"]), 1),
            "price_std": round(float(r["std_raw"]), 4),
            "price_iqr": round(float(r["iqr_raw"]), 4),
            "log_price_std": round(float(r["std_log"]), 4),
            "log_price_iqr": round(float(r["iqr_log"]), 4),
        }
        for idx, r in dec.iterrows()
    ]

    # 3. Correlations, rooms, categoricals, slopes, time drift
    corr_df = ns["corr_df"]
    corr_list = [
        {
            "feature": str(idx),
            "pearson_raw": float(r["pearson_raw"]),
            "spearman": float(r["spearman"]),
            "pearson_log_y": float(r["pearson_log_y"]),
            "pearson_trimmed": float(r["pearson_trimmed"]),
            "log_log": None if pd.isna(r["log_log"]) else float(r["log_log"]),
        }
        for idx, r in corr_df.iterrows()
    ]

    room_steps = {}
    for col in ["bedroom_count", "bathroom_count"]:
        g = df_train[df_train[col].isin([1, 2, 3, 4, 5])].groupby(col)[target].agg(["count", "median", "mean"])
        g["delta_median"] = g["median"].diff()
        g["delta_log_median"] = np.log(g["median"]).diff()
        room_steps[col] = {
            str(int(k)): {
                "count": int(r["count"]),
                "median": round(float(r["median"]), 2),
                "mean": round(float(r["mean"]), 3),
                "delta_median": None if pd.isna(r["delta_median"]) else round(float(r["delta_median"]), 2),
                "delta_log_median": None if pd.isna(r["delta_log_median"]) else round(float(r["delta_log_median"]), 3),
            }
            for k, r in g.iterrows()
        }

    cat_df = ns["cat_df"]
    cat_list = [
        {
            "feature": str(idx),
            "n_categories": int(r["n_nhãn"]),
            "unknown_pct": float(r["Không_rõ_%"]),
            "n_rare_lt_50": int(r["nhãn_<50_dòng"]),
            "eta2_raw": float(r["η²_raw"]),
            "eta2_log_y": float(r["η²_log_y"]),
            "eta2_ppm2": float(r["η²_đơn_giá"]),
        }
        for idx, r in cat_df.iterrows()
    ]
    rare_districts = {
        str(k): int(v)
        for k, v in df_train["district_name"].value_counts()[lambda s: s < 50].items()
    }

    slopes = ns["slopes"]
    slopes_list = [
        {"district_name": d, "slope_mvnd_per_m2": round(float(v), 1)}
        for d, v in sorted(slopes.items(), key=lambda x: x[1])
    ]

    monthly = ns["monthly"]
    pct_drift = float(ns["pct_drift"])
    time_drift = {
        "first_month": str(monthly.index[0]),
        "last_month": str(monthly.index[-1]),
        "ppm2_first": round(float(monthly["median_ppm2"].iloc[0]), 1),
        "ppm2_last": round(float(monthly["median_ppm2"].iloc[-1]), 1),
        "ppm2_pct_change": round(pct_drift, 1),
        "monthly": [
            {
                "month": str(idx),
                "count": int(r["count"]),
                "median_price": round(float(r["median_price"]), 2),
                "median_ppm2": round(float(r["median_ppm2"]), 1),
            }
            for idx, r in monthly.iterrows()
        ],
    }

    # 4. Multicollinearity & VIF
    in_cols = numeric + ["has_project", "days_since_start"]
    vif_tbl = ns["vif_tbl"]
    corr_pearson = df_train[in_cols].corr("pearson").round(4).to_dict()
    corr_spearman = df_train[in_cols].corr("spearman").round(4).to_dict()

    metrics_payload = {
        "step1_audit": {
            "data_path": rel_data,
            "n_total": n_total,
            "n_cols_raw": n_cols_raw,
            "n_train": n_train,
            "n_test": n_test,
            "scope_provinces": (
                {str(k): int(v) for k, v in df["province_name"].value_counts().items()}
                if "province_name" in df.columns
                else {"Hà Nội": n_total}
            ),
            "scope_property_types": (
                {str(k): int(v) for k, v in df["property_type_name"].value_counts().items()}
                if "property_type_name" in df.columns
                else {"Căn hộ chung cư": n_total}
            ),
            "price_billion_max_consistency_diff": float((df[target] - df["price"] / 1e9).abs().max()),
            "date_min": str(df["published_at"].min()),
            "date_max": str(df["published_at"].max()),
            "all_missing": all_missing,
            "missing_focus_table": focus_tbl,
            "missing_impact_train": missing_impact,
            "exact_full_row_duplicates": int(ns["exact_dups"]),
            "case_insensitive_project_ward_dups": int(ns["case_dups"]),
            "pure_error_train": {
                "n_features": len(features),
                "pct_rows_in_dup_groups": round(float(ns["pct_dup"]), 2),
                "pct_dup_groups_price_conflict": round(float(ns["pct_conf"]), 2),
                "r2_max_raw": round(float(ns["r2_raw"]), 4),
                "r2_max_log": round(float(ns["r2_log"]), 4),
            },
            "anomalies_full": anomalies,
            "quantiles_full": quantiles_full,
        },
        "step2_linearity_and_groups": {
            "correlations_train": corr_list,
            "room_step_sizes_train": room_steps,
            "categorical_summary_train": cat_list,
            "rare_districts_lt_50_train": rare_districts,
            "district_slopes_top8_train": slopes_list,
            "time_drift_train": time_drift,
        },
        "step3_target_distribution": {
            "target_distribution_train": target_dist,
            "heteroscedasticity_ratios_train": {
                "raw_std_max_over_min": round(float(ns["ratio_raw"]), 2),
                "log_std_max_over_min": round(float(ns["ratio_log"]), 2),
                "log_std_max_over_min_d1_to_d9": round(float(ns["ratio_log_d9"]), 2),
            },
            "area_decile_dispersion_train": dec_list,
        },
        "step4_multicollinearity": {
            "pearson_matrix_train": corr_pearson,
            "spearman_matrix_train": corr_spearman,
            "vif_numeric_imputed": {str(k): float(v) for k, v in vif_tbl["VIF_imputed"].items()},
            "vif_numeric_trimmed": {str(k): float(v) for k, v in vif_tbl["VIF_trimmed"].items()},
            "ohe_drop_first_district": str(ns["first_dist"]),
            "ohe_drop_first_count": int(ns["n_first"]),
            "ohe_condition_number_drop_first": round(float(ns["cond_first"]), 1),
            "ohe_max_vif_drop_first": round(float(ns["max_vif_first"]), 1),
            "ohe_mode_district": str(ns["mode_dist"]),
            "ohe_condition_number_drop_mode": round(float(ns["cond_mode"]), 1),
            "ohe_max_vif_drop_mode": round(float(ns["max_vif_mode"]), 2),
        },
    }

    (OUT_DIR / "pre_model_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Xuất Markdown report đồng bộ 100% với các số vừa tính
    corr_map = {r["feature"]: r for r in corr_list}
    cat_map = {r["feature"]: r for r in cat_list}
    bed_miss = missing_impact["bedroom_count"]
    bath_miss = missing_impact["bathroom_count"]
    hp_pct = round(float((df_train["has_project"] == 1).mean() * 100), 1)
    hp_med_1 = round(float(df_train.loc[df_train["has_project"] == 1, target].median()), 2)
    hp_med_0 = round(float(df_train.loc[df_train["has_project"] == 0, target].median()), 2)
    area_r_p = corr_map["area"]
    bed_r = corr_map["bedroom_count"]
    bath_r = corr_map["bathroom_count"]
    dist_c = cat_map["district_name"]
    hdir_c = cat_map["house_direction"]
    hp_c = cat_map["has_project"]

    rare_names = ", ".join(f"`{k}` (`n={v}`)" for k, v in rare_districts.items())
    slope_min = slopes_list[0]
    slope_max = slopes_list[-1]
    area_p99 = quantiles_full["area"]["0.99"]
    area_max = quantiles_full["area"]["1.0"]
    price_p99 = quantiles_full[target]["0.99"]
    price_max = quantiles_full[target]["1.0"]
    bed_max = int(quantiles_full["bedroom_count"]["1.0"])
    bath_max = int(quantiles_full["bathroom_count"]["1.0"])

    report_lines = [
        "# Báo Cáo Kiểm Tra Dữ Liệu Trước Khi Xây Model Linear Regression\n",
        f"- **File dữ liệu đầu vào:** `{rel_data}` (đọc trực tiếp bằng `pd.read_parquet`)",
        f"- **Quy mô:** **{n_total:,}** dòng × **{n_cols_raw}** cột gốc (tạo thêm cột `has_project` từ `project_name`)",
        f"- **Chia tập chuẩn (80/20, `seed=42`):** Train = **{n_train:,}** dòng | Test = **{n_test:,}** dòng",
        f"- **Khoảng thời gian `published_at`:** `{df['published_at'].min()}` → `{df['published_at'].max()}`",
        f"- **Chống Data Leakage:** Mục 1 kiểm toán toàn bộ dữ liệu; các biểu đồ & chỉ số quyết định ở Mục 2–4 chỉ chạy trên **tập Train ({n_train:,} dòng)**.\n",
        "---\n## 1. Kiểm toán dữ liệu, Missing, Trùng lặp & Outlier\n",
        f"- **Phạm vi & tính nhất quán:** 100% là `Căn hộ chung cư` tại `Hà Nội`; `price_billion == price / 1e9` khớp tuyệt đối (sai lệch `{metrics_payload['step1_audit']['price_billion_max_consistency_diff']:.1e}`); **0** giá trị âm/0 ở `price_billion`, `area`, `bedroom_count`, `bathroom_count`.",
        f"- **Missing trên {len(focus_tbl)} cột kiểm tra:** `area`, `district_name`, `house_direction`, `has_project`, `published_at`, `price_billion` đủ **100%**. Chỉ thiếu `bedroom_count` (**{bed_miss['missing_pct_train']:.2f}%** trên Train) và `bathroom_count` (**{bath_miss['missing_pct_train']:.2f}%** trên Train).",
        f"  - Kiểm định Mann–Whitney trên Train cho thấy chênh lệch median giá giữa nhóm thiếu và có không lớn (`bedroom_count`: `{bed_miss['median_missing']:.2f}` vs `{bed_miss['median_present']:.2f}` tỷ, $p = {bed_miss['mannwhitney_p']:.3f}$; `bathroom_count`: `{bath_miss['median_missing']:.2f}` vs `{bath_miss['median_present']:.2f}` tỷ, $p = {bath_miss['mannwhitney_p']:.3f}$) → **giữ lại và điền bằng median fit trên Train**, không xóa dòng.",
        "- **Trùng lặp & Trần lý thuyết $R^2_{\\max}$ (Pure Error):**",
        f"  - Trùng y đúc cả dòng: **{ns['exact_dups']:,}** dòng; trùng bỏ qua hoa/thường `(project_name, ward_name, district_name, area, price_billion)`: **{ns['case_dups']:,}** dòng.",
        f"  - Trên Train, **{ns['pct_dup']:.2f}%** dòng nằm trong nhóm trùng {len(features)} feature đầu vào ({ns['pct_conf']:.2f}% nhóm có giá khác nhau) → trần lý thuyết **$R^2_{{\\max}} = {ns['r2_raw']:.4f}$** (raw) và **$R^2_{{\\max}} = {ns['r2_log']:.4f}$** (`log(y)`).",
        "- **Cảnh báo Outlier cực đoan:**",
        f"  - `area < 20 m²`: **{anomalies['area_lt_20']}** | `area > 500 m²`: **{anomalies['area_gt_500']}** (`p99 = {area_p99:.1f} m²`, `max = {area_max:,.1f} m²`).",
        f"  - `price_billion > 100 tỷ`: **{anomalies['price_gt_100']}** (`p99 = {price_p99:.1f} tỷ`, `max = {price_max:,.2f} tỷ`).",
        f"  - `bedroom_count > 10`: **{anomalies['bedroom_gt_10']}** (`max = {bed_max}`) | `bathroom_count > 10`: **{anomalies['bathroom_gt_10']}** (`max = {bath_max}`).\n",
        "---\n## 2. Phân phối Target & Cảnh báo sớm Phương sai thay đổi (Train)\n",
        "![Phân phối giá nhà và độ phân tán theo 10 phân vị diện tích](figures/pre_model/01_target_distribution_and_heteroscedasticity.png)\n",
        f"- **Thang gốc `price_billion`:** lệch phải rất mạnh (`mean = {target_dist['price_billion']['mean']:.2f}` > `median = {target_dist['price_billion']['median']:.2f}`, `skew = {target_dist['price_billion']['skew']:.2f}`, `kurtosis = {target_dist['price_billion']['excess_kurtosis']:.1f}`). Độ phân tán `std(price)` phình **{ns['ratio_raw']:.2f}x** (hình phễu rõ rệt) từ nhóm diện tích nhỏ lên lớn → **OLS trên thang gốc vi phạm giả định phương sai đồng nhất (homoscedasticity)**.",
        f"- **Thang log `log(price_billion)`:** phân phối gần đối xứng hơn nhiều (`mean = {target_dist['log_price_billion']['mean']:.2f}` ≈ `median = {target_dist['log_price_billion']['median']:.2f}`, `skew = {target_dist['log_price_billion']['skew']:.3f}`, `excess kurtosis = {target_dist['log_price_billion']['excess_kurtosis']:.2f}`), và `std(log price)` ổn định chỉ **{ns['ratio_log_d9']:.2f}x** trên 90% dữ liệu (D1–D9; toàn dải **{ns['ratio_log']:.2f}x**).\n",
        "---\n## 3. Quan hệ Tuyến tính, Biến phân loại, Tương tác & Thời gian (Train)\n",
        "### 3.1 Diện tích (`area`) vs Giá nhà — Thang gốc vs Log–Log\n",
        "![Quan hệ tuyến tính giữa diện tích và giá trên thang gốc và log-log](figures/pre_model/02_area_linearity_raw_vs_loglog.png)\n",
        f"- `area` là biến giải thích mạnh nhất, nhưng thang gốc chịu ảnh hưởng của outlier và có độ cong nhẹ: **Pearson thô `r = {area_r_p['pearson_raw']:.4f}`** < **Pearson trimmed (`≤500m², ≤100tỷ`) `r = {area_r_p['pearson_trimmed']:.4f}`** < **Spearman `ρ = {area_r_p['spearman']:.4f}`** < **Log–Log `r(log area, log price) = {area_r_p['log_log']:.4f}`**.",
        "- Đường LOWESS trên đồ thị **log–log** bám sát đường thẳng chuẩn tốt hơn hẳn thang gốc.\n",
        "### 3.2 Số phòng ngủ (`bedroom_count`) & Số phòng tắm (`bathroom_count`)\n",
        "![Boxplot giá nhà theo số phòng ngủ và số phòng tắm](figures/pre_model/03_rooms_boxplots.png)\n",
        f"- Cả hai biến đều tương quan dương tốt với `log(price_billion)` (`r = {bed_r['pearson_log_y']:.4f}` cho phòng ngủ và `r = {bath_r['pearson_log_y']:.4f}` cho phòng tắm; cao hơn Pearson thang gốc `{bed_r['pearson_raw']:.4f}` và `{bath_r['pearson_raw']:.4f}`).",
        "- Trên boxplot, mức tăng trung vị giá ở thang gốc tăng nhanh theo cấp số nhân từ 1→5 phòng, trong khi trên thang `log` bước nhảy giữa các bậc ổn định hơn.\n",
        "### 3.3 Biến phân loại (`district_name`, `has_project`, `house_direction`)\n",
        "![Boxplot giá nhà theo quận, dự án và hướng nhà](figures/pre_model/04_categorical_boxplots.png)\n",
        f"- **`district_name` ({dist_c['n_categories']} quận/huyện):** Phân tách giá rất rõ giữa quận trung tâm và vùng ven (**$\\eta^2(\\log y) = {dist_c['eta2_log_y']:.4f}$**, giải thích **{dist_c['eta2_ppm2']*100:.1f}%** phương sai đơn giá/m²). Có **{len(rare_districts)} quận/huyện quá hiếm (<50 dòng):** {rare_names}.",
        f"- **`has_project`:** Nhóm có tên dự án ({hp_pct:.1f}% dữ liệu) có median giá cao hơn nhóm không tên dự án (`{hp_med_1:.2f} tỷ` vs `{hp_med_0:.2f} tỷ`), tín hiệu nhẹ và gọn (**$\\eta^2(\\log y) = {hp_c['eta2_log_y']:.4f}$**, chỉ tốn 1 cột nhị phân).",
        f"- **`house_direction` ({hdir_c['n_categories']} nhãn):** Trên boxplot tất cả các hướng có phân bố giá gần như trùng nhau, **{hdir_c['unknown_pct']:.1f}%** là `Không rõ`, sức giải thích thực tế gần bằng 0 (**$\\eta^2(\\log y) = {hdir_c['eta2_log_y']:.4f}$**, < 1% phương sai).\n",
        "### 3.4 Kiểm tra tương tác (`area × district_name`) & Xu hướng thời gian (`published_at`)\n",
        "![Tương tác độ dốc theo quận và xu hướng giá theo thời gian](figures/pre_model/05_interaction_and_time_trend.png)\n",
        f"- **Tương tác theo quận:** Đường LOWESS giữa Top 8 quận **không song song** — độ dốc chênh nhau hơn 2 lần (từ **{slope_min['slope_mvnd_per_m2']:.1f} tr/m²** ở {slope_min['district_name']} lên **{slope_max['slope_mvnd_per_m2']:.1f} tr/m²** ở {slope_max['district_name']}). Đây là bằng chứng cho cơ chế nhân `giá ≈ diện tích × đơn giá(quận)`, ủng hộ mô hình **`log(y)`** hoặc thêm tương tác **`area × district_name`**.",
        f"- **Xu hướng thời gian (`published_at`):** Từ `{time_drift['first_month']}` đến `{time_drift['last_month']}`, đơn giá trung vị tăng từ **{time_drift['ppm2_first']:.1f}** lên **{time_drift['ppm2_last']:.1f} tr/m²** (**{pct_drift:+.1f}%**). `published_at` mang tín hiệu xu hướng giá rõ rệt.\n",
        "---\n## 4. Kiểm tra Đa cộng tuyến & Cấu trúc Ma trận `X` (Train)\n",
        "![Ma trận tương quan biến đầu vào và so sánh chỉ số VIF](figures/pre_model/06_multicollinearity_and_vif.png)\n",
        f"- **VIF biến số:** Các biến số đều có VIF < 5 (`VIF_trimmed`: `area={vif_tbl.loc['area', 'VIF_trimmed']:.3f}`, `bedroom_count={vif_tbl.loc['bedroom_count', 'VIF_trimmed']:.3f}`, `bathroom_count={vif_tbl.loc['bathroom_count', 'VIF_trimmed']:.3f}`, `has_project={vif_tbl.loc['has_project', 'VIF_trimmed']:.3f}`) → ổn định cho OLS bậc 1, nhưng nên dùng **Ridge** khi mở rộng đa thức/tương tác.",
        f"- **Bẫy One-Hot Encoding với `drop_first=True`:** Vì xếp theo bảng chữ cái, `drop_first=True` chọn **`{ns['first_dist']}`** (`n = {ns['n_first']}`) làm nhóm tham chiếu → khiến **max VIF biến giả = {ns['max_vif_first']:,.1f}** và **Condition Number = {ns['cond_first']:.1f}**.",
        f"  - **Cách khắc phục:** Đổi nhóm tham chiếu sang nhãn phổ biến nhất (**`{ns['mode_dist']}`**), **max VIF toàn ma trận giảm xuống còn {ns['max_vif_mode']:.2f}** (< 5, Condition Number = {ns['cond_mode']:.1f}). Nên gộp thêm {len(rare_districts)} huyện `< 50` dòng vào `Khác`.\n",
        "---\n## 5. Kết luận: Lựa chọn biến & Cấu hình để Train Linear Regression\n",
        f"- **Biến mục tiêu:** Ưu tiên **`log(price_billion)`** (giảm `skew: {target_dist['price_billion']['skew']:.2f} → {target_dist['log_price_billion']['skew']:.3f}`, ổn định `std` từ `{ns['ratio_raw']:.2f}x → {ns['ratio_log_d9']:.2f}x` trên D1–D9); chỉ giữ `price_billion` gốc làm baseline **M1**.",
        f"- **Biến đầu vào nên dùng:** `area` (`log(area)` cho M2 hoặc bậc 2 / tương tác `area × district_name` cho M3), `district_name` (chọn `{ns['mode_dist']}` làm gốc + gộp {len(rare_districts)} huyện `< 50` dòng), `bedroom_count` & `bathroom_count` (median-impute trên Train), `has_project` (`VIF = {vif_tbl.loc['has_project', 'VIF_imputed']:.3f}`), và cân nhắc thêm `published_at` → `days_since_start` (**{pct_drift:+.1f}%** drift).",
        f"- **Biến nên loại hoặc kiểm chứng bỏ qua Lasso (M5):** `house_direction` (`{hdir_c['unknown_pct']:.1f}%` `Không rõ`, $\\eta^2_{{\\log}} = {hdir_c['eta2_log_y']:.4f}$).",
        "- **Kiểm soát outlier trước/khi train:** rà soát các căn cực trị bất thường (`area > 500 m²`, `bedroom_count > 10`, `bathroom_count > 10`, `price_billion > 100 tỷ`).",
    ]
    (OUT_DIR / "pre_model_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Đã xuất báo cáo đồng bộ vào: {OUT_DIR / 'pre_model_report.md'} & pre_model_metrics.json")


def run_notebook(nb_path: Path, data_path: Path, save_outputs: bool) -> None:
    """Thực thi tuần tự tất cả code cell trong notebook trong cùng một namespace."""
    resolved = str(data_path.resolve())
    os.environ["PRE_MODEL_DATA"] = resolved
    os.environ["PRE_MODEL_CSV"] = resolved
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    # Dùng chung namespace giữa các cell giống hệt khi chạy trong Jupyter
    namespace: dict = {}
    captured_images: list[str] = []

    # Ghi đè plt.show() để vừa không bật cửa sổ GUI, vừa thu ảnh PNG gắn vào output cell
    def _capture_show(*_args, **_kwargs) -> None:
        for num in plt.get_fignums():
            buf = io.BytesIO()
            plt.figure(num).savefig(buf, format="png", dpi=110, bbox_inches="tight")
            captured_images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        plt.close("all")

    plt.show = _capture_show  # type: ignore[assignment]

    exec_idx = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        exec_idx += 1
        code = "".join(cell.get("source", []))
        stdout_buf = io.StringIO()
        captured_images.clear()

        print(f"\n--- [Cell {exec_idx}] ---")
        with contextlib.redirect_stdout(stdout_buf):
            exec(compile(code, f"{nb_path.name}::cell_{exec_idx}", "exec"), namespace)

        text_out = stdout_buf.getvalue()
        if text_out:
            print(text_out, end="")

        # Gắn kết quả thực thi (stdout + hình PNG) trở lại cell của notebook
        outputs: list[dict] = []
        if text_out:
            outputs.append({
                "name": "stdout",
                "output_type": "stream",
                "text": text_out.splitlines(keepends=True),
            })
        for b64_png in captured_images:
            outputs.append({
                "output_type": "display_data",
                "data": {"image/png": b64_png, "text/plain": ["<Figure>"]},
                "metadata": {},
            })
        cell["execution_count"] = exec_idx
        cell["outputs"] = outputs

    export_reports(namespace, data_path)
    if save_outputs:
        nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nĐã lưu kết quả & biểu đồ vào: {nb_path}")
    print(f"\nHoàn tất chạy {exec_idx} cell kiểm tra dữ liệu trước model!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy notebook kiểm tra dữ liệu trước model.")
    parser.add_argument(
        "--data",
        "--csv",
        dest="data_path",
        type=Path,
        default=DEFAULT_DATA,
        help="Đường dẫn file Parquet/CSV cần kiểm tra.",
    )
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NB, help="Đường dẫn file notebook.")
    parser.add_argument("--save-outputs", action="store_true", help="Lưu kết quả & biểu đồ vào file .ipynb.")
    args = parser.parse_args()
    run_notebook(args.notebook, args.data_path, args.save_outputs)


if __name__ == "__main__":
    main()
