"""Build the Data/EDA report assets from the canonical model CSV.

Run from the project root: python -m scripts.generate_eda_report_assets
"""
import hashlib
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from data.loader import CLEAN, NUMERIC, SEED, TARGET, TEST_SIZE, load_split

OUT = Path(__file__).resolve().parents[1] / "docs" / "2. eda"
SNAPSHOT_SHA256 = "5d6de2a9e59806ee7b04ae329aed300a650dc733ef3c3962c69764dfe423249f"
DISTRICT = "district_name"
VALUE_COLUMNS = NUMERIC + [TARGET]


def write_table(frame, name, *, index=True):
    frame.to_csv(OUT / "tables" / f"{name}.csv", index=index, float_format="%.6f", lineterminator="\n")


def save_figure(fig, name):
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=150)
    plt.close(fig)


def descriptive_tables(data):
    values = data[VALUE_COLUMNS]
    summary = values.describe().T.rename_axis("variable")
    summary["count"] = summary["count"].astype(int)
    summary["missing_pct"] = values.isna().mean() * 100
    summary["iqr"] = summary["75%"] - summary["25%"]
    summary["skew"] = values.skew()
    write_table(summary, "descriptive")

    # Correlations use available observations for each pair. Export the pairwise n.
    for method in ("pearson", "spearman"):
        write_table(values.corr(method=method).rename_axis("variable"), method)
    available = values.notna().astype(int)
    write_table((available.T @ available).rename_axis("variable"), "correlation_n")

    districts = (
        data.assign(price_million_per_m2=data[TARGET] * 1000 / data["area"])
        .groupby(DISTRICT)
        .agg(listings=(TARGET, "size"), median_price_billion=(TARGET, "median"),
             median_million_per_m2=("price_million_per_m2", "median"))
        .sort_values(["listings", DISTRICT], ascending=[False, True])
    )
    write_table(districts, "districts")
    return districts


def train_diagnostics(train):
    # Mirror median imputation and log transforms in the model's numeric branch.
    numeric = train[NUMERIC].fillna(train[NUMERIC].median())
    transformed = pd.DataFrame({
        "log_area": np.log(numeric["area"]),
        "log1p_bedroom_count": np.log1p(numeric["bedroom_count"]),
        "log1p_bathroom_count": np.log1p(numeric["bathroom_count"]),
    })
    design = np.column_stack([np.ones(len(transformed)), transformed.to_numpy()])
    vif = [variance_inflation_factor(design, i) for i in range(1, design.shape[1])]
    write_table(pd.Series(vif, index=transformed.columns, name="vif").rename_axis("variable"), "vif_train")

    counts = train[DISTRICT].value_counts()
    grouped = train.assign(district_group=train[DISTRICT].where(train[DISTRICT].map(counts) >= 50, "Nhóm hiếm"))
    slopes = []
    for district, rows in grouped.groupby("district_group"):
        x, y = np.log(rows["area"]), np.log(rows[TARGET])
        slope = np.polyfit(x, y, 1)[0] if x.nunique() > 1 else np.nan
        slopes.append((district, len(rows), slope))
    table = pd.DataFrame(slopes, columns=["district_group", "train_listings", "log_log_slope"])
    write_table(table.sort_values(["train_listings", "district_group"], ascending=[False, True]),
                "district_slopes_train", index=False)


def plot_distributions(data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for ax, v, label in zip(axes, [data[TARGET], np.log(data[TARGET])], ["Giá (tỷ VND)", "log(giá theo tỷ VND)"]):
        ax.hist(v, bins=65, color="#267985")
        ax.set(xlabel=label, ylabel="Số tin", title=f"Skew: {v.skew():.2f}")
    save_figure(fig, "01_price_distribution")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    axes[0].hist(data["area"], bins=55, color="#267985")
    axes[0].set(xlabel="Diện tích (m²)", ylabel="Số tin")
    for ax, field, label in zip(axes[1:], NUMERIC[1:], ["Phòng ngủ", "Phòng tắm"]):
        counts = data[field].value_counts().sort_index()
        ax.bar(counts.index, counts, color="#267985")
        ax.set(xlabel=label, xticks=range(1, 11), title=f"Thiếu: {data[field].isna().mean():.2%}")
    save_figure(fig, "02_feature_distributions")


def plot_districts_and_correlations(data, districts):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 8), layout="constrained")
    for ax, field, label in zip(axes, ["listings", "median_million_per_m2"],
                                ["Số tin (thang log)", "Trung vị đơn giá (triệu VND/m²)"]):
        ax.barh(districts.index, districts[field], color="#267985")
        ax.set_xlabel(label)
    axes[0].invert_yaxis()
    axes[0].set_xscale("log")
    save_figure(fig, "03_district_summary")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    labels = ["Diện tích", "Phòng ngủ", "Phòng tắm", "Giá"]
    for ax, method in zip(axes, ["pearson", "spearman"]):
        correlations = data[VALUE_COLUMNS].corr(method=method).to_numpy()
        image = ax.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), yticklabels=labels, title=method.title())
        ax.set_xticklabels(labels, rotation=35, ha="right")
        for i, j in np.ndindex(correlations.shape):
            value = correlations[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white" if abs(value) > .7 else "black")
    fig.colorbar(image, ax=axes, shrink=.7)
    save_figure(fig, "04_correlations")


def plot_area_by_district(train):
    # Show only the six most frequent train districts; fit each line on all its train rows.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for district in train[DISTRICT].value_counts().head(6).index:
        rows = train.loc[train[DISTRICT].eq(district)]
        sample = rows.sample(n=min(len(rows), 350), random_state=SEED)
        points = axes[0].scatter(sample["area"], sample[TARGET], label=district, s=8, alpha=.3)
        color = points.get_facecolor()[0, :3]
        full_x, full_y = np.log(rows["area"]), np.log(rows[TARGET])
        axes[1].scatter(np.log(sample["area"]), np.log(sample[TARGET]), color=color, s=8, alpha=.25)
        if full_x.nunique() > 1:
            x = np.array([full_x.min(), full_x.max()])
            axes[1].plot(x, np.polyval(np.polyfit(full_x, full_y, 1), x), color=color, linewidth=2)
    axes[0].set(xlabel="Diện tích (m²)", ylabel="Giá (tỷ VND)", title="Thang gốc")
    axes[0].legend(ncol=2, fontsize="small")
    axes[1].set(xlabel="log(diện tích)", ylabel="log(giá theo tỷ VND)", title="Thang log–log")
    fig.suptitle("Sáu quận có nhiều tin nhất trên tập train")
    save_figure(fig, "05_area_price_by_district_train")


def main():
    snapshot = CLEAN.read_bytes()
    sha256 = hashlib.sha256(snapshot).hexdigest()
    if sha256 != SNAPSHOT_SHA256:
        raise ValueError(f"Snapshot SHA-256 mismatch: expected {SNAPSHOT_SHA256}, got {sha256}")

    data = pd.read_csv(BytesIO(snapshot), low_memory=False)
    x_train, x_test, y_train, _ = load_split()
    train = x_train.assign(**{TARGET: y_train})
    for folder in ("figures", "tables"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)

    districts = descriptive_tables(data)
    train_diagnostics(train)
    plot_distributions(data)
    plot_districts_and_correlations(data, districts)
    plot_area_by_district(train)
    write_table(pd.DataFrame([{
        "dataset": "dataset/processed/vietnam_real_estates_clean.csv", "sha256": sha256,
        "rows": len(data), "columns": len(data.columns), "districts": len(districts),
        "train_rows": len(train), "test_rows": len(x_test), "seed": SEED, "test_size": TEST_SIZE,
        "log_price_skew": np.log(data[TARGET]).skew(),
    }]), "snapshot", index=False)
    print(f"Generated report assets for {len(data):,} rows (SHA-256: {sha256}).")


if __name__ == "__main__":
    main()
