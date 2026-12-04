"""Hanoi apartment price predictor — Streamlit skeleton (owner: L1-app).

Run:  streamlit run src/app.py   (after `python -m src.train_all`)

Working now: model picker, input form, prediction, metrics panel, one chart.
TODO (L1-app): more charts (price vs area by district, coefficient bar chart,
"what-if" curve when one slider moves), nicer layout, Vietnamese/English labels.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.loader import DIRECTIONS, load_clean  # noqa: E402

st.set_page_config(page_title="Hanoi Apartment Price Predictor", layout="wide")


@st.cache_data
def data():
    return load_clean()


@st.cache_resource
def model(module: str):
    return joblib.load(ROOT / "src" / "weights" / f"{module}.joblib")


metrics = pd.read_csv(ROOT / "src" / "metrics.csv")
df = data()

st.title("Hanoi Apartment Price Predictor")
choice = st.sidebar.selectbox("Model", metrics["model"])
row = metrics[metrics["model"] == choice].iloc[0]
st.sidebar.metric("Test R²", f"{row.test_R2:.3f}")
st.sidebar.metric("Test RMSE (tỷ VND)", f"{row.test_RMSE:.2f}")
st.sidebar.metric("Test MAPE", f"{row['test_MAPE_%']:.1f}%")

left, right = st.columns([1, 2])
with left:
    st.subheader("Apartment details")
    district = st.selectbox("District", sorted(df["district_name"].unique()))
    area = st.slider("Area (m²)", 20, 300, 75)
    beds = st.slider("Bedrooms", 1, 5, 2)
    baths = st.slider("Bathrooms", 1, 5, 2)
    present_dirs = set(df["house_direction"].dropna().unique())
    dirs = [d for d in DIRECTIONS + ["Khác", "Không rõ"] if d in present_dirs] or DIRECTIONS + ["Không rõ"]
    default_idx = dirs.index("Không rõ") if "Không rõ" in dirs else len(dirs) - 1
    house_dir = st.selectbox("House direction", dirs, index=default_idx)
    has_project = st.checkbox("Part of a named project", value=True)
    X = pd.DataFrame([{
        "area": area, "bedroom_count": beds, "bathroom_count": baths,
        "district_name": district, "house_direction": house_dir,
        "has_project": int(has_project),
    }])
    pred = float(model(row.module).predict(X)[0])
    st.metric("Predicted price", f"{pred:.2f} tỷ VND", help=f"≈ {pred * 1000 / area:.1f} triệu/m²")

with right:
    st.subheader(f"Listings in {district}")
    sample = df[df["district_name"] == district].sample(n=min(3000, (df["district_name"] == district).sum()), random_state=0)
    fig = px.scatter(sample, x="area", y="price_billion", opacity=0.3,
                     labels={"area": "Area (m²)", "price_billion": "Price (tỷ VND)"})
    fig.add_scatter(x=[area], y=[pred], mode="markers", marker=dict(size=16, color="red"), name="Your apartment")
    st.plotly_chart(fig, width="stretch")

st.subheader("Model comparison (test set)")
st.dataframe(metrics[["model", "test_MAE", "test_RMSE", "test_R2", "test_MAPE_%"]].round(3), hide_index=True)
