"""Ứng dụng Streamlit dự đoán giá chung cư Hà Nội từ 5 mô hình Linear Regression (M1–M5).

Chạy ứng dụng:
    streamlit run src/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.abstract import BaseLinearRegressionModel  # noqa: E402
from src.predictor import (  # noqa: E402
    AREA_MAX,
    AREA_MIN,
    EXTRAPOLATION_AREA_MAX,
    EXTRAPOLATION_AREA_MIN,
    INFREQUENT_DISTRICTS,
    MODEL_SPECS,
    MODEL_SPECS_BY_MODULE,
    REFERENCE_DISTRICT,
    ROOM_MAX,
    ROOM_MIN,
    build_area_sensitivity_curve,
    build_district_comparison,
    build_room_sensitivity,
    compute_uncertainty_band,
    get_available_districts,
    get_input_warnings,
    get_top_coefficients,
    load_all_models,
    load_market_data_optional,
    load_metrics,
    load_segment_residuals,
    parse_area_input,
    predict_all_models,
    predict_single,
)

st.set_page_config(
    page_title="Dự đoán giá chung cư Hà Nội",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS nhẹ giúp bố cục thoáng, dễ nhìn trên cả giao diện Sáng/Tối và không cắt chữ bằng dấu "..."
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
            max-width: 1380px;
        }
        div[data-testid="stMetric"] {
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 0.7rem 0.85rem;
        }
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] div,
        div[data-testid="stMetricLabel"] p,
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] div,
        div[data-testid="stMetricDelta"],
        div[data-testid="stMetricDelta"] div {
            overflow: visible !important;
            text-overflow: clip !important;
            white-space: normal !important;
            overflow-wrap: break-word !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.55rem !important;
            line-height: 1.25 !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.82rem !important;
            line-height: 1.3 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stMetric"] {
            padding: 0.5rem 0.6rem;
        }
        section[data-testid="stSidebar"] div[data-testid="stMetricLabel"] p {
            font-size: 0.78rem !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
            font-size: 1.12rem !important;
        }
        .app-subtitle {
            color: gray;
            font-size: 0.96rem;
            margin-top: -0.6rem;
            margin-bottom: 1.2rem;
        }
        .formula-box {
            background: rgba(148, 163, 184, 0.09);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            padding: 0.55rem 0.7rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.76rem;
            line-height: 1.48;
            white-space: pre-wrap;
            overflow-wrap: break-word;
            margin-bottom: 0.6rem;
        }
        /* Giữ nguyên giao diện native st.number_input, chỉ đổi vị trí: [-] bên trái, số giữa, [+] bên phải */
        div[data-testid="stNumberInputContainer"] > div:has(> button[data-testid="stNumberInputStepDown"]) {
            display: contents !important;
        }
        div[data-testid="stNumberInputContainer"] button[data-testid="stNumberInputStepDown"] {
            order: 1 !important;
            align-self: stretch !important;
            height: auto !important;
        }
        div[data-testid="stNumberInputContainer"] input[data-testid="stNumberInputField"] {
            order: 2 !important;
            text-align: center !important;
            padding-left: 0.5rem !important;
            padding-right: 0.5rem !important;
        }
        div[data-testid="stNumberInputContainer"] button[data-testid="stNumberInputStepUp"] {
            order: 3 !important;
            align-self: stretch !important;
            height: auto !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_models() -> dict[str, BaseLinearRegressionModel]:
    """Tải và cache 5 mô hình M1–M5 qua lớp trừu tượng BaseLinearRegressionModel."""
    return load_all_models()


@st.cache_data
def get_metrics() -> pd.DataFrame:
    """Đọc bảng đánh giá Train/Test của 5 mô hình."""
    return load_metrics()


@st.cache_data
def get_segment_residuals() -> pd.DataFrame:
    """Đọc bảng phần dư thực nghiệm theo phân khúc giá trên tập Test."""
    return load_segment_residuals()


@st.cache_data
def get_market_data() -> pd.DataFrame | None:
    """Đọc tập dữ liệu sạch nếu đã build trên máy (tùy chọn)."""
    return load_market_data_optional()


def render_sidebar(
    models: dict[str, BaseLinearRegressionModel],
    metrics_df: pd.DataFrame,
) -> tuple[str, BaseLinearRegressionModel, pd.Series]:
    """Hiển thị thanh bên chọn 1 trong 5 mô hình và thông tin đánh giá tương ứng."""
    st.sidebar.header("Chọn mô hình dự đoán")

    best_idx = int(metrics_df["test_R2"].idxmax())
    best_module = str(metrics_df.loc[best_idx, "module"])
    module_options = [spec.module for spec in MODEL_SPECS if spec.module in models]
    default_index = module_options.index(best_module) if best_module in module_options else 0

    selected_module = st.sidebar.selectbox(
        "Mô hình Linear Regression (M1 – M5)",
        options=module_options,
        index=default_index,
        format_func=lambda mod: MODEL_SPECS_BY_MODULE[mod].short_label,
    )

    selected_model = models[selected_module]
    spec = MODEL_SPECS_BY_MODULE[selected_module]
    metric_row = metrics_df[metrics_df["module"] == selected_module].iloc[0]

    if selected_module == best_module:
        st.sidebar.success("Mô hình có Test R² cao nhất hiện tại.")

    st.sidebar.markdown("**Công thức:**")
    st.sidebar.markdown(
        f'<div class="formula-box">{spec.formula_summary}</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption(selected_model.description)

    scale_text = (
        f"Log-Log + Duan's Smearing (φ = {selected_model.smearing_factor_:.4f})"
        if selected_model.use_log_target
        else "Thang gốc (tỷ VND)"
    )
    n_coefs = len(selected_model.get_coefficients())
    st.sidebar.caption(f"Thang mục tiêu: {scale_text}  \nSố hệ số hồi quy: **{n_coefs}**")

    st.sidebar.divider()
    st.sidebar.subheader("Đánh giá trên tập Test (20%)")
    c1, c2 = st.sidebar.columns(2)
    c1.metric("Test R²", f"{metric_row['test_R2']:.4f}")
    c2.metric("Test RMSE", f"{metric_row['test_RMSE']:.2f} tỷ")
    c3, c4 = st.sidebar.columns(2)
    c3.metric("Test MAE", f"{metric_row['test_MAE']:.2f} tỷ")
    c4.metric("Test MAPE", f"{metric_row['test_MAPE_%']:.2f}%")

    st.sidebar.divider()
    st.sidebar.caption(
        f"Quận tham chiếu (One-Hot): **{REFERENCE_DISTRICT}**. "
        f"6 huyện dưới 50 tin trên tập Train ({', '.join(sorted(INFREQUENT_DISTRICTS))}) "
        "được gộp chung vào nhóm Other."
    )

    return selected_module, selected_model, metric_row


def render_model_predictions_chart(
    all_preds: pd.DataFrame,
    selected_module: str,
) -> go.Figure:
    """Vẽ biểu đồ cột ngang so sánh giá dự đoán của 5 mô hình cho căn hộ hiện tại."""
    colors = [
        "#2563EB" if mod == selected_module else "#94A3B8"
        for mod in all_preds["module"]
    ]
    fig = go.Figure(
        go.Bar(
            x=all_preds["price_billion"],
            y=all_preds["short_label"],
            orientation="h",
            marker_color=colors,
            text=[f"{val:.2f} tỷ" for val in all_preds["price_billion"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Giá dự đoán: %{x:.2f} tỷ VND<br>"
                "Đơn giá: %{customdata:.1f} triệu/m²<extra></extra>"
            ),
            customdata=all_preds["unit_price_million"],
        )
    )
    x_min = min(0.0, float(all_preds["price_billion"].min()) * 1.15)
    x_max = max(1.0, float(all_preds["price_billion"].max()) * 1.24)
    fig.update_layout(
        height=230,
        margin=dict(l=10, r=20, t=8, b=10),
        xaxis_title="Giá dự đoán (tỷ VND)",
        yaxis_title="",
        yaxis=dict(autorange="reversed"),
        xaxis=dict(range=[x_min, x_max], zeroline=True, zerolinecolor="rgba(148,163,184,0.5)"),
        showlegend=False,
    )
    return fig


def render_room_sensitivity_figure(
    bed_df: pd.DataFrame,
    bath_df: pd.DataFrame,
    bedrooms: int | None,
    bathrooms: int | None,
) -> go.Figure:
    """Vẽ biểu đồ độ nhạy giá dự đoán khi thay đổi số phòng ngủ hoặc số phòng tắm."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bed_df["rooms"],
            y=bed_df["predicted_price_billion"],
            mode="lines+markers",
            name="Thay đổi phòng ngủ (giữ WC)",
            line=dict(color="#2563EB", width=2.6),
            marker=dict(size=7),
            customdata=bed_df["delta_vs_current"],
            hovertemplate=(
                "<b>%{x} phòng ngủ</b><br>"
                "Giá dự đoán: %{y:.2f} tỷ<br>"
                "Chênh lệch: %{customdata:+.2f} tỷ<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bath_df["rooms"],
            y=bath_df["predicted_price_billion"],
            mode="lines+markers",
            name="Thay đổi phòng tắm (giữ PN)",
            line=dict(color="#10B981", width=2.6, dash="dash"),
            marker=dict(size=7, symbol="square"),
            customdata=bath_df["delta_vs_current"],
            hovertemplate=(
                "<b>%{x} phòng tắm</b><br>"
                "Giá dự đoán: %{y:.2f} tỷ<br>"
                "Chênh lệch: %{customdata:+.2f} tỷ<extra></extra>"
            ),
        )
    )

    cur_bed = bed_df[bed_df["is_current"]]
    if len(cur_bed) > 0 and bedrooms is not None:
        fig.add_trace(
            go.Scatter(
                x=cur_bed["rooms"],
                y=cur_bed["predicted_price_billion"],
                mode="markers",
                name=f"Input hiện tại ({bedrooms} PN)",
                marker=dict(size=14, color="#EF4444", symbol="star", line=dict(width=1.5, color="white")),
                hovertemplate="<b>Hiện tại: %{x} PN</b><br>Giá: %{y:.2f} tỷ<extra></extra>",
            )
        )
    cur_bath = bath_df[bath_df["is_current"]]
    if len(cur_bath) > 0 and bathrooms is not None and bathrooms != bedrooms:
        fig.add_trace(
            go.Scatter(
                x=cur_bath["rooms"],
                y=cur_bath["predicted_price_billion"],
                mode="markers",
                name=f"Input hiện tại ({bathrooms} WC)",
                marker=dict(size=12, color="#F59E0B", symbol="diamond", line=dict(width=1.5, color="white")),
                hovertemplate="<b>Hiện tại: %{x} WC</b><br>Giá: %{y:.2f} tỷ<extra></extra>",
            )
        )

    fig.update_layout(
        xaxis_title="Số phòng",
        yaxis_title="Giá dự đoán (tỷ VND)",
        xaxis=dict(dtick=1),
        height=390,
        margin=dict(l=12, r=16, t=58, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def render_district_comparison_figure(dist_df: pd.DataFrame) -> go.Figure:
    """Vẽ biểu đồ cột ngang so sánh giá dự đoán giữa các quận/huyện tại input hiện tại."""
    colors = [
        "#2563EB" if sel else ("#F59E0B" if other else "#94A3B8")
        for sel, other in zip(dist_df["is_selected"], dist_df["is_other"])
    ]
    fig = go.Figure(
        go.Bar(
            x=dist_df["predicted_price_billion"],
            y=dist_df["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{val:.2f}" for val in dist_df["predicted_price_billion"]],
            textposition="outside",
            cliponaxis=False,
            customdata=list(zip(dist_df["unit_price_million"], dist_df["delta_vs_current"])),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Giá dự đoán: %{x:.2f} tỷ<br>"
                "Đơn giá: %{customdata[0]:.1f} tr/m²<br>"
                "So với quận đang chọn: %{customdata[1]:+.2f} tỷ<extra></extra>"
            ),
        )
    )
    x_min = min(0.0, float(dist_df["predicted_price_billion"].min()) * 1.15)
    x_max = max(1.0, float(dist_df["predicted_price_billion"].max()) * 1.18)
    fig.update_layout(
        xaxis_title="Giá dự đoán (tỷ VND)",
        yaxis_title="",
        yaxis=dict(autorange="reversed"),
        xaxis=dict(range=[x_min, x_max], zeroline=True, zerolinecolor="rgba(148,163,184,0.5)"),
        height=max(420, len(dist_df) * 23),
        margin=dict(l=10, r=24, t=12, b=36),
        showlegend=False,
    )
    return fig


def render_market_and_sensitivity_tab(
    models: dict[str, BaseLinearRegressionModel],
    selected_module: str,
    selected_model: BaseLinearRegressionModel,
    market_df: pd.DataFrame | None,
    district: str,
    area: float,
    bedrooms: int | None,
    bathrooms: int | None,
    predicted_price: float,
) -> None:
    """Tab 1: Biểu đồ phân bố giá thị trường theo quận, độ nhạy diện tích, độ nhạy số phòng và so sánh quận."""
    ctrl1, ctrl2 = st.columns([1.3, 1.0])
    with ctrl1:
        compare_all_curves = st.checkbox(
            "Hiển thị thêm đường cong dự đoán của cả 5 mô hình (M1 – M5)",
            value=False,
        )
    with ctrl2:
        show_uncertainty_band = st.checkbox(
            "Hiển thị dải tham khảo ±20% quanh đường dự đoán",
            value=True,
            disabled=compare_all_curves,
        )

    district_df = (
        market_df[market_df["district_name"] == district]
        if market_df is not None
        else pd.DataFrame()
    )

    if len(district_df) > 0:
        unit_prices = district_df["price_billion"] * 1000.0 / district_df["area"]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Số tin rao trong quận", f"{len(district_df):,}")
        s2.metric("Giá trung vị quận", f"{district_df['price_billion'].median():.2f} tỷ")
        s3.metric("Đơn giá trung vị", f"{unit_prices.median():.1f} triệu/m²")
        s4.metric("Diện tích trung vị", f"{district_df['area'].median():.1f} m²")

    # Xác định miền diện tích cho đường cong What-If bao phủ cả căn hộ đang nhập lẫn tin rao trong quận
    max_curve_area = max(250.0, min(AREA_MAX, area * 1.25))
    if len(district_df) > 0:
        max_curve_area = max(max_curve_area, float(district_df["area"].max()))
    max_curve_area = min(AREA_MAX, max_curve_area)

    fig = go.Figure()

    if len(district_df) > 0:
        sample_n = min(3000, len(district_df))
        sample_df = district_df.sample(n=sample_n, random_state=42)
        fig.add_trace(
            go.Scattergl(
                x=sample_df["area"],
                y=sample_df["price_billion"],
                mode="markers",
                name=f"Tin rao thực tế ({district})",
                marker=dict(size=5, color="#64748B", opacity=0.22),
                hovertemplate="Diện tích: %{x:.1f} m²<br>Giá rao: %{y:.2f} tỷ<extra></extra>",
            )
        )

    if compare_all_curves:
        palette = ["#64748B", "#0EA5E9", "#10B981", "#2563EB", "#8B5CF6"]
        for idx, spec in enumerate(MODEL_SPECS):
            m = models.get(spec.module)
            if m is None:
                continue
            curve = build_area_sensitivity_curve(
                model=m,
                district_name=district,
                bedroom_count=bedrooms,
                bathroom_count=bathrooms,
                area_min=AREA_MIN,
                area_max=max_curve_area,
            )
            is_selected = spec.module == selected_module
            fig.add_trace(
                go.Scatter(
                    x=curve["area"],
                    y=curve["predicted_price_billion"],
                    mode="lines",
                    name=spec.short_label,
                    line=dict(
                        color=palette[idx % len(palette)],
                        width=3.2 if is_selected else 1.8,
                        dash="solid" if is_selected else "dot",
                    ),
                    hovertemplate=f"{spec.short_label}<br>Diện tích: %{{x:.1f}} m²<br>Giá: %{{y:.2f}} tỷ<extra></extra>",
                )
            )
    else:
        curve = build_area_sensitivity_curve(
            model=selected_model,
            district_name=district,
            bedroom_count=bedrooms,
            bathroom_count=bathrooms,
            area_min=AREA_MIN,
            area_max=max_curve_area,
        )
        if show_uncertainty_band:
            upper = curve["predicted_price_billion"].clip(lower=0.0) * 1.2
            lower = curve["predicted_price_billion"].clip(lower=0.0) * 0.8
            fig.add_trace(
                go.Scatter(
                    x=pd.concat([curve["area"], curve["area"][::-1]], ignore_index=True),
                    y=pd.concat([upper, lower[::-1]], ignore_index=True),
                    fill="toself",
                    fillcolor="rgba(37, 99, 235, 0.14)",
                    line=dict(color="rgba(37, 99, 235, 0)"),
                    hoverinfo="skip",
                    name="Dải tham khảo ±20%",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=curve["area"],
                y=curve["predicted_price_billion"],
                mode="lines",
                name=f"Đường dự đoán ({selected_model.name})",
                line=dict(color="#2563EB", width=3),
                hovertemplate="Diện tích: %{x:.1f} m²<br>Giá dự đoán: %{y:.2f} tỷ<extra></extra>",
            )
        )

    # Đánh dấu vùng ngoại suy diện tích (< 20 m² và > 300 m²)
    fig.add_vrect(
        x0=AREA_MIN,
        x1=EXTRAPOLATION_AREA_MIN,
        fillcolor="rgba(245, 158, 11, 0.10)",
        line_width=0,
        annotation_text="<20m²",
        annotation_position="top left",
        annotation_font_size=10,
    )
    if max_curve_area > EXTRAPOLATION_AREA_MAX:
        fig.add_vrect(
            x0=EXTRAPOLATION_AREA_MAX,
            x1=max_curve_area,
            fillcolor="rgba(245, 158, 11, 0.10)",
            line_width=0,
            annotation_text="Vùng ngoại suy (>300 m²)",
            annotation_position="top right",
            annotation_font_size=10,
        )

    fig.add_trace(
        go.Scatter(
            x=[area],
            y=[predicted_price],
            mode="markers",
            name="Căn hộ của bạn",
            marker=dict(size=18, color="#EF4444", symbol="star", line=dict(width=2, color="white")),
            hovertemplate=(
                f"<b>Căn hộ của bạn ({district})</b><br>"
                "Diện tích: %{x:.1f} m²<br>Giá dự đoán: %{y:.2f} tỷ<extra></extra>"
            ),
        )
    )

    rooms_label = (
        "impute median"
        if bedrooms is None or bathrooms is None
        else f"{bedrooms} PN, {bathrooms} WC"
    )
    st.markdown(f"##### Giá theo diện tích tại {district} *(cố định {rooms_label})*")
    fig.update_layout(
        xaxis_title="Diện tích (m²)",
        yaxis_title="Giá bán (tỷ VND)",
        height=440,
        margin=dict(l=15, r=20, t=65 if compare_all_curves else 42, b=45),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    st.plotly_chart(fig, width="stretch")

    if market_df is None:
        st.info(
            "Chưa tìm thấy file dữ liệu thị trường cục bộ (`dataset/processed/vietnam_real_estates_clean.csv`). "
            "Ứng dụng vẫn dự đoán đầy đủ từ file weight `.joblib`; chạy `python data/download_raw.py` và "
            "`python data/preprocess.py` nếu muốn xem thêm điểm tin rao thực tế trên biểu đồ."
        )

    st.divider()
    w_room_col, w_dist_col = st.columns([1.0, 1.25], gap="large")

    with w_room_col:
        with st.container(border=True):
            st.markdown(f"##### Độ nhạy theo số phòng *(cố định {area:.1f} m², {district})*")
            bed_df, bath_df = build_room_sensitivity(
                model=selected_model,
                district_name=district,
                area=area,
                bedroom_count=bedrooms,
                bathroom_count=bathrooms,
            )
            st.plotly_chart(
                render_room_sensitivity_figure(bed_df, bath_df, bedrooms, bathrooms),
                width="stretch",
            )
            if bedrooms is not None and bathrooms is not None:
                notes = []
                next_bed = bed_df[bed_df["rooms"] == bedrooms + 1]
                if len(next_bed) > 0:
                    d_bed = float(next_bed["delta_vs_current"].iloc[0])
                    notes.append(f"+1 PN ({bedrooms}→{bedrooms + 1}): **{d_bed:+.2f} tỷ**")
                next_bath = bath_df[bath_df["rooms"] == bathrooms + 1]
                if len(next_bath) > 0:
                    d_bath = float(next_bath["delta_vs_current"].iloc[0])
                    notes.append(f"+1 WC ({bathrooms}→{bathrooms + 1}): **{d_bath:+.2f} tỷ**")
                if notes:
                    st.caption("Tác động biên tại input hiện tại: " + " · ".join(notes))
            else:
                st.caption(
                    "Đang bật chế độ **Chưa rõ số phòng**: khi thay đổi một loại phòng, loại phòng còn lại "
                    "được pipeline tự impute theo median tập Train."
                )

    with w_dist_col:
        with st.container(border=True):
            st.markdown(f"##### So sánh quận/huyện tại input hiện tại *({area:.1f} m², {rooms_label})*")
            dist_df = build_district_comparison(
                model=selected_model,
                area=area,
                bedroom_count=bedrooms,
                bathroom_count=bathrooms,
                current_district=district,
                collapse_infrequent=True,
            )
            sel_matches = dist_df.index[dist_df["is_selected"]].tolist()
            if sel_matches:
                rank_pos = sel_matches[0] + 1
                st.caption(
                    f"**{district}** xếp hạng **#{rank_pos}/{len(dist_df)}** nhóm địa bàn "
                    f"(xanh: quận đang chọn · cam: nhóm `Other` 6 huyện <50 tin)."
                )
            st.plotly_chart(
                render_district_comparison_figure(dist_df),
                width="stretch",
            )


def render_model_comparison_tab(metrics_df: pd.DataFrame, selected_module: str) -> None:
    """Tab 2: Bảng và biểu đồ so sánh hiệu năng Train/Test của cả 5 mô hình."""
    display_df = metrics_df[
        [
            "model",
            "train_R2",
            "test_R2",
            "test_MAE",
            "test_RMSE",
            "test_MAPE_%",
            "fit_seconds",
        ]
    ].copy()
    display_df.columns = [
        "Mô hình",
        "Train R²",
        "Test R²",
        "Test MAE (tỷ)",
        "Test RMSE (tỷ)",
        "Test MAPE (%)",
        "Thời gian fit (s)",
    ]
    st.dataframe(
        display_df.style.format(
            {
                "Train R²": "{:.4f}",
                "Test R²": "{:.4f}",
                "Test MAE (tỷ)": "{:.4f}",
                "Test RMSE (tỷ)": "{:.4f}",
                "Test MAPE (%)": "{:.2f}%",
                "Thời gian fit (s)": "{:.3f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    colors = [
        "#2563EB" if mod == selected_module else "#94A3B8"
        for mod in metrics_df["module"]
    ]
    short_x_labels = [
        MODEL_SPECS_BY_MODULE[mod].short_label.split(" — ", 1)[0]
        if mod in MODEL_SPECS_BY_MODULE
        else name
        for mod, name in zip(metrics_df["module"], metrics_df["model"])
    ]

    with c1:
        st.markdown("##### Test R² *(càng cao càng tốt)*")
        fig_r2 = go.Figure(
            go.Bar(
                x=short_x_labels,
                y=metrics_df["test_R2"],
                marker_color=colors,
                text=[f"{v:.4f}" for v in metrics_df["test_R2"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{customdata}</b><br>Test R²: %{y:.4f}<extra></extra>",
                customdata=metrics_df["model"],
            )
        )
        fig_r2.update_layout(
            yaxis_title="R²",
            yaxis=dict(range=[0.5, max(0.66, float(metrics_df["test_R2"].max()) * 1.08)]),
            height=340,
            margin=dict(l=15, r=15, t=35, b=35),
        )
        st.plotly_chart(fig_r2, width="stretch")

    with c2:
        st.markdown("##### Sai số trên tập Test *(càng thấp càng tốt)*")
        fig_err = go.Figure()
        fig_err.add_trace(
            go.Bar(
                name="Test RMSE (tỷ)",
                x=short_x_labels,
                y=metrics_df["test_RMSE"],
                marker_color="#2563EB",
                text=[f"{v:.2f}" for v in metrics_df["test_RMSE"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{customdata}</b><br>Test RMSE: %{y:.2f} tỷ<extra></extra>",
                customdata=metrics_df["model"],
            )
        )
        fig_err.add_trace(
            go.Bar(
                name="Test MAE (tỷ)",
                x=short_x_labels,
                y=metrics_df["test_MAE"],
                marker_color="#38BDF8",
                text=[f"{v:.2f}" for v in metrics_df["test_MAE"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{customdata}</b><br>Test MAE: %{y:.2f} tỷ<extra></extra>",
                customdata=metrics_df["model"],
            )
        )
        fig_err.update_layout(
            yaxis_title="Sai số (tỷ VND)",
            barmode="group",
            yaxis=dict(range=[0, float(metrics_df["test_RMSE"].max()) * 1.2]),
            height=340,
            margin=dict(l=15, r=15, t=42, b=35),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.03,
                xanchor="left",
                x=0,
                bgcolor="rgba(0,0,0,0)",
            ),
        )
        st.plotly_chart(fig_err, width="stretch")


def render_coefficients_tab(selected_model: BaseLinearRegressionModel) -> None:
    """Tab 3: Trực quan hóa hệ số hồi quy trích xuất từ BaseLinearRegressionModel.get_coefficients()."""
    total_coefs = len(selected_model.get_coefficients())
    max_top = min(30, total_coefs)
    default_top = min(15, max_top)

    top_n = st.slider(
        "Số lượng đặc trưng có hệ số lớn nhất hiển thị",
        min_value=min(5, max_top),
        max_value=max_top,
        value=default_top,
        step=1,
    )
    coef_df = get_top_coefficients(selected_model, top_n=top_n)

    st.markdown(f"##### Top {top_n} hệ số tác động mạnh nhất — {selected_model.name}")
    fig = px.bar(
        coef_df,
        x="coefficient",
        y="feature",
        color="direction",
        orientation="h",
        color_discrete_map={"Tăng giá (+)": "#2563EB", "Giảm giá (-)": "#EF4444"},
        labels={"coefficient": "Giá trị hệ số hồi quy", "feature": "", "direction": ""},
    )
    fig.update_layout(
        height=max(360, top_n * 28),
        margin=dict(l=10, r=25, t=42, b=35),
        yaxis=dict(autorange="reversed"),
        xaxis=dict(zeroline=True, zerolinecolor="rgba(148,163,184,0.5)"),
        legend=dict(
            orientation="h",
            title_text="",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    st.plotly_chart(fig, width="stretch")

    if selected_model.use_log_target:
        st.caption(
            "Cách đọc hệ số: mô hình dùng biến mục tiêu **log(price_billion)** và chuẩn hóa StandardScaler "
            "cho biến số. Với biến giả quận/huyện, hệ số $c_k$ nghĩa là giá dự đoán gấp $e^{c_k}$ lần so với "
            f"quận tham chiếu **{REFERENCE_DISTRICT}** (khi giữ nguyên các yếu tố khác)."
        )
    else:
        st.caption(
            "Cách đọc hệ số: mô hình M1 ở **thang gốc (tỷ VND)**, các biến số được chuẩn hóa StandardScaler. "
            f"Hệ số quận/huyện là mức chênh lệch trực tiếp (tỷ VND) so với quận tham chiếu **{REFERENCE_DISTRICT}**."
        )


def _init_area_state(default: float = 75.0) -> None:
    """Khởi tạo trạng thái đồng bộ giữa thanh trượt và ô nhập trực tiếp diện tích (hỗ trợ cả '.' và ',')."""
    if "area_value" not in st.session_state:
        st.session_state["area_value"] = default
    if "area_slider" not in st.session_state:
        st.session_state["area_slider"] = default
    if "area_input_text" not in st.session_state:
        st.session_state["area_input_text"] = f"{default:.1f}"
    if "area_error" not in st.session_state:
        st.session_state["area_error"] = None


def _sync_area_from_slider() -> None:
    val = float(st.session_state["area_slider"])
    st.session_state["area_value"] = val
    st.session_state["area_input_text"] = f"{val:.1f}"
    st.session_state["area_error"] = None


def _sync_area_from_input() -> None:
    val, err = parse_area_input(st.session_state["area_input_text"])
    if err is not None or val is None:
        st.session_state["area_error"] = err
        return
    st.session_state["area_value"] = val
    st.session_state["area_slider"] = round(val, 1)
    st.session_state["area_error"] = None


def main() -> None:
    models = get_models()
    metrics_df = get_metrics()
    segment_residuals_df = get_segment_residuals()
    market_df = get_market_data()

    selected_module, selected_model, metric_row = render_sidebar(models, metrics_df)

    st.title("Dự đoán giá chung cư Hà Nội")
    st.markdown(
        '<p class="app-subtitle">'
        "Ứng dụng minh họa 5 mô hình Linear Regression (M1 – M5) tải từ file weight thông qua "
        "lớp trừu tượng <code>BaseLinearRegressionModel</code>."
        "</p>",
        unsafe_allow_html=True,
    )

    districts = get_available_districts(selected_model)
    default_district_idx = districts.index("Cầu Giấy") if "Cầu Giấy" in districts else 0

    left_col, right_col = st.columns([1.0, 1.45], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("Thông tin căn hộ")
            district = st.selectbox(
                "Quận / Huyện (26 quận, huyện Hà Nội)",
                options=districts,
                index=default_district_idx,
            )
            if district in INFREQUENT_DISTRICTS:
                st.caption(
                    f":orange[⚠ **{district}** thuộc nhóm `Other` (<50 tin Train) — dùng chung hệ số với 5 huyện ngoại thành khác.]"
                )
            elif district == REFERENCE_DISTRICT:
                st.caption(f"**{REFERENCE_DISTRICT}** là quận tham chiếu (baseline) trong One-Hot Encoding.")

            _init_area_state(default=75.0)
            a_slider_col, a_input_col = st.columns([2.0, 1.0], vertical_alignment="bottom")
            with a_slider_col:
                st.slider(
                    "Diện tích (m²)",
                    min_value=float(AREA_MIN),
                    max_value=float(AREA_MAX),
                    step=0.1,
                    key="area_slider",
                    on_change=_sync_area_from_slider,
                    help=(
                        "Kéo thanh trượt hoặc điền thẳng số vào ô bên cạnh (hỗ trợ cả 75.5 và 75,5; "
                        "miền hợp lệ 15 – 500 m², miền dữ liệu dày đặc 20 – 300 m²)."
                    ),
                )
            with a_input_col:
                st.text_input(
                    "Nhập m²",
                    key="area_input_text",
                    on_change=_sync_area_from_input,
                    placeholder="vd: 75,5",
                )
            if st.session_state.get("area_error"):
                st.caption(f":red[{st.session_state['area_error']}]")
            area = float(st.session_state["area_value"])
            if area < EXTRAPOLATION_AREA_MIN or area > EXTRAPOLATION_AREA_MAX:
                st.caption(
                    f":orange[⚠ Diện tích {area:.1f} m² nằm ngoài vùng dữ liệu phổ biến "
                    f"({EXTRAPOLATION_AREA_MIN:g} – {EXTRAPOLATION_AREA_MAX:g} m²) — xem cảnh báo ngoại suy bên phải.]"
                )

            unknown_rooms = st.checkbox(
                "Chưa rõ số phòng (để pipeline tự impute median tập Train)",
                value=False,
            )

            r1, r2 = st.columns(2)
            with r1:
                bedroom_input = st.number_input(
                    "Số phòng ngủ",
                    min_value=ROOM_MIN,
                    max_value=ROOM_MAX,
                    value=2,
                    step=1,
                    disabled=unknown_rooms,
                )
            with r2:
                bathroom_input = st.number_input(
                    "Số phòng tắm",
                    min_value=ROOM_MIN,
                    max_value=ROOM_MAX,
                    value=2,
                    step=1,
                    disabled=unknown_rooms,
                )

            bedrooms: int | None = None if unknown_rooms else int(bedroom_input)
            bathrooms: int | None = None if unknown_rooms else int(bathroom_input)

    prediction = predict_single(
        model=selected_model,
        module=selected_module,
        area=area,
        bedroom_count=bedrooms,
        bathroom_count=bathrooms,
        district_name=district,
    )
    uncertainty = compute_uncertainty_band(
        module=selected_module,
        price_billion=prediction.price_billion,
        use_log_target=selected_model.use_log_target,
        segment_residuals_df=segment_residuals_df,
    )
    input_warnings = get_input_warnings(
        area=area,
        district_name=district,
        is_non_positive=prediction.is_non_positive,
    )
    all_preds = predict_all_models(
        models=models,
        area=area,
        bedroom_count=bedrooms,
        bathroom_count=bathrooms,
        district_name=district,
    )

    with right_col:
        with st.container(border=True):
            st.subheader(f"Kết quả dự đoán — {selected_model.name}")

            district_delta = None
            if market_df is not None:
                d_sub = market_df[market_df["district_name"] == district]
                if len(d_sub) > 0:
                    med = float(d_sub["price_billion"].median())
                    diff = prediction.price_billion - med
                    district_delta = f"{diff:+.2f} tỷ vs trung vị quận"

            k1, k2, k3 = st.columns(3)
            k1.metric(
                "Giá dự đoán",
                f"{prediction.price_billion:.2f} tỷ",
                delta=district_delta,
                delta_color="off",
            )
            k2.metric(
                "Đơn giá ước tính",
                f"{prediction.unit_price_million_per_m2:.1f} tr/m²",
            )
            if uncertainty.pct20_low is not None and uncertainty.pct20_high is not None:
                pct20_text = f"{uncertainty.pct20_low:.2f} – {uncertainty.pct20_high:.2f} tỷ"
                pct20_delta = f"{uncertainty.within_20pct:.1f}% tin Test phân khúc khớp ±20%"
            else:
                pct20_text = "Không xác định"
                pct20_delta = "Giá dự đoán ≤ 0"
            k3.metric(
                "Dải tham khảo (±20%)",
                pct20_text,
                delta=pct20_delta,
                delta_color="off",
                help=(
                    "Dải tỷ lệ ±20% quanh giá dự đoán (phù hợp đặc tính sai số tỷ lệ theo phân khúc giá, "
                    "thay cho việc gắn ± Test MAE cố định cho mọi căn hộ)."
                ),
            )

            u1, u2 = st.columns(2)
            band_method_note = (
                "nhân theo tỷ số thực tế/dự đoán"
                if uncertainty.method == "multiplicative"
                else "cộng theo phần dư thực tế − dự đoán"
            )
            u1.metric(
                "Khoảng phần dư 80% (P10 – P90)",
                f"{uncertainty.p10_low:.2f} – {uncertainty.p90_high:.2f} tỷ",
                delta=f"Phân khúc {uncertainty.segment} (n = {uncertainty.n_samples:,} tin Test)",
                delta_color="off",
                help=(
                    "Khoảng phân vị 10% – 90% của phần dư thực nghiệm trên tập Test trong cùng phân khúc giá "
                    f"({band_method_note}). Khoảng 80% căn hộ thực tế cùng phân khúc nằm trong dải này."
                ),
            )
            u2.metric(
                f"MAE phân khúc ({uncertainty.segment})",
                f"{uncertainty.seg_mae:.2f} tỷ",
                delta=f"Test MAE toàn tập: {metric_row['test_MAE']:.2f} tỷ (chỉ số chung)",
                delta_color="off",
                help=(
                    "MAE tính riêng cho phân khúc giá hiện tại trên tập Test. "
                    "Test MAE toàn tập là sai số trung bình chung trên cả 22,281 căn Test, "
                    "không phải dải ± cố định cho từng căn hộ đơn lẻ."
                ),
            )

            for warn in input_warnings:
                st.warning(f"**{warn.title}** — {warn.message}")

            st.caption("So sánh dự đoán của cả 5 mô hình cho cùng căn hộ đang chọn (màu xanh là mô hình hiện tại):")
            st.plotly_chart(
                render_model_predictions_chart(all_preds, selected_module),
                width="stretch",
            )

    st.divider()
    tab_market, tab_compare, tab_coefs = st.tabs(
        [
            "Phân tích độ nhạy & Thị trường",
            "So sánh hiệu năng M1 – M5",
            "Hệ số hồi quy (Giải thích mô hình)",
        ]
    )

    with tab_market:
        render_market_and_sensitivity_tab(
            models=models,
            selected_module=selected_module,
            selected_model=selected_model,
            market_df=market_df,
            district=district,
            area=area,
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            predicted_price=prediction.price_billion,
        )

    with tab_compare:
        render_model_comparison_tab(metrics_df, selected_module)

    with tab_coefs:
        render_coefficients_tab(selected_model)


if __name__ == "__main__":
    main()
