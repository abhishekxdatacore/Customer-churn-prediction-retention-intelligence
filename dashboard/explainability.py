"""PAGE 7: Explainable AI (SHAP Global & Individual Interpretations)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from dashboard.ui_utils import (
    apply_plotly_theme,
    render_insight,
    render_kpi_card,
    render_page_header,
    render_recommendation_card,
    render_risk_badge,
    render_section_title,
)
from src.prediction import predict_single_customer
from src.retention import RETENTION_DISCLAIMER


def render_explainability_page(
    df: pd.DataFrame,
    pipeline: Any | None,
    metadata: dict[str, Any] | None,
    shap_summary: dict[str, Any] | None,
    low_max: float,
    high_min: float,
    decision_threshold: float,
) -> None:
    """Render global SHAP importance, interactive beeswarm plot, and customer-level explorer."""
    render_page_header(
        "Explainable AI — SHAP Model Interpretation",
        "Understand global churn drivers and inspect exact positive/negative feature contributions for any customer.",
    )

    if not shap_summary:
        st.error(
            "SHAP global summary artifact not found. Run `python -m src.model_training` to compute it."
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("SHAP Explainer", shap_summary.get("explainer_type", "N/A"), "Native model attribution", "blue")
    with c2:
        model_name = metadata.get("best_model_name", "Unknown") if metadata else "Unknown"
        render_kpi_card("Explained Model", model_name, "Consistent pipeline output", "cyan")
    with c3:
        render_kpi_card("Samples Analyzed", f"{shap_summary.get('samples_analyzed', 0):,}", "Hold-out test subset", "green")
    with c4:
        render_kpi_card("Base Value", f"{shap_summary.get('base_value', 0.0):.4f}", "Expected model output", "indigo")

    render_insight(shap_summary.get("note", ""))

    # Global charts
    col_l, col_r = st.columns(2)
    with col_l:
        grp_df = pd.DataFrame(shap_summary.get("grouped_importance", [])).head(12).iloc[::-1]
        if not grp_df.empty:
            fig_grp = px.bar(
                grp_df,
                x="total_mean_abs_shap",
                y="feature_group",
                orientation="h",
                color="total_mean_abs_shap",
                color_continuous_scale=["#1E40AF", "#06B6D4"],
            )
            fig_grp.update_layout(coloraxis_showscale=False)
            fig_grp.update_xaxes(title="Aggregated Mean |SHAP Value|")
            fig_grp.update_yaxes(title="")
            st.plotly_chart(
                apply_plotly_theme(fig_grp, height=420, title="Global Importance (Grouped Business Features)"),
                width="stretch",
            )

    with col_r:
        feat_df = pd.DataFrame(shap_summary.get("feature_importance", [])).head(15).iloc[::-1]
        if not feat_df.empty:
            fig_feat = go.Figure(
                go.Bar(
                    x=feat_df["mean_abs_shap"],
                    y=feat_df["label"],
                    orientation="h",
                    marker_color=[
                        config.THEME["danger"] if v > 0 else config.THEME["accent_cyan"]
                        for v in feat_df["mean_shap"]
                    ],
                    hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
                )
            )
            fig_feat.update_xaxes(title="Mean |SHAP Value|")
            fig_feat.update_yaxes(title="")
            st.plotly_chart(
                apply_plotly_theme(
                    fig_feat,
                    height=420,
                    title="Top 15 Encoded Features (Red=Avg Risk ↑, Cyan=Avg Risk ↓)",
                ),
                width="stretch",
            )

    # Interactive SHAP Beeswarm Summary Plot
    beeswarm = shap_summary.get("beeswarm_data", [])
    if beeswarm:
        render_section_title("SHAP Summary Plot (Feature Value vs Churn Impact)")
        bw_df = pd.DataFrame(beeswarm)
        # Preserve top-to-bottom importance ordering
        order = [f["label"] for f in shap_summary.get("feature_importance", [])[:15]]
        order = [o for o in order if o in bw_df["feature"].unique()]
        rng = np.random.default_rng(42)
        y_pos = {name: len(order) - 1 - idx for idx, name in enumerate(order)}
        bw_df["y_jitter"] = bw_df["feature"].map(y_pos) + rng.uniform(-0.26, 0.26, size=len(bw_df))

        fig_bw = go.Figure(
            data=go.Scattergl(
                x=bw_df["shap_value"],
                y=bw_df["y_jitter"],
                mode="markers",
                marker=dict(
                    size=5.5,
                    opacity=0.72,
                    color=bw_df["normalized_feature_value"],
                    colorscale=[[0, "#06B6D4"], [0.5, "#6366F1"], [1, "#EF4444"]],
                    colorbar=dict(title="Feature<br>Value", tickvals=[0, 1], ticktext=["Low", "High"]),
                ),
                customdata=np.stack([bw_df["feature"], bw_df["normalized_feature_value"]], axis=-1),
                hovertemplate="<b>%{customdata[0]}</b><br>SHAP: %{x:+.4f}<br>Norm. Value: %{customdata[1]:.2f}<extra></extra>",
            )
        )
        fig_bw.add_vline(x=0, line_color="#94A3B8", line_dash="dash", line_width=1.2)
        fig_bw.update_yaxes(
            tickvals=list(range(len(order))),
            ticktext=list(reversed(order)),
            title="",
        )
        fig_bw.update_xaxes(title="SHAP Value (Impact on Churn Prediction: Left = Retain, Right = Churn)")
        st.plotly_chart(
            apply_plotly_theme(fig_bw, height=490, title="Interactive SHAP Summary Beeswarm"),
            width="stretch",
        )

    # Individual Customer Explorer
    render_section_title("Individual Customer Explanation Explorer")
    if pipeline is None:
        st.warning("Load a trained model to inspect individual customer SHAP explanations.")
        return

    cust_ids = df["customerID"].astype(str).tolist()
    col_pick, col_info = st.columns([1.2, 2.0])
    with col_pick:
        selected_id = st.selectbox("Select Customer ID from Dataset", cust_ids[:300])
        explain_btn = st.button("Explain Selected Customer", type="primary")
    with col_info:
        row = df[df["customerID"].astype(str) == selected_id].iloc[0]
        actual = str(row.get("Churn", "N/A"))
        st.caption(
            f"**Contract:** {row['Contract']} | **Internet:** {row['InternetService']} | "
            f"**Tenure:** {int(row['tenure'])} mo | **Monthly:** ${float(row['MonthlyCharges']):.2f} | "
            f"**Actual Churn:** {actual}"
        )

    if explain_btn or selected_id:
        customer_dict = {col: row[col] for col in config.REQUIRED_INPUT_COLUMNS}
        result = predict_single_customer(
            customer_data=customer_dict,
            pipeline=pipeline,
            metadata=metadata,
            low_max=low_max,
            high_min=high_min,
            decision_threshold=decision_threshold,
            include_shap=True,
        )
        shap_exp = result.get("shap_explanation") or {}
        st.markdown(
            f"**Predicted Churn Probability:** **{result['churn_probability_pct']:.1f}%** &nbsp; "
            f"{render_risk_badge(result['risk_tier'])} &nbsp; | &nbsp; "
            f"**Actual Label:** `{actual}`",
            unsafe_allow_html=True,
        )
        if shap_exp.get("narrative"):
            render_insight(
                shap_exp["narrative"].replace("**", "<b>", 1).replace("**", "</b>", 1).replace("**", "<b>", 1).replace("**", "</b>", 1)
            )

        if shap_exp.get("top_contributions"):
            contrib = list(reversed(shap_exp["top_contributions"]))
            fig_local = go.Figure(
                go.Bar(
                    x=[c["shap_value"] for c in contrib],
                    y=[c["label"] for c in contrib],
                    orientation="h",
                    marker_color=[
                        config.THEME["danger"] if c["shap_value"] > 0 else config.THEME["success"]
                        for c in contrib
                    ],
                    text=[f"{c['shap_value']:+.3f}" for c in contrib],
                    textposition="outside",
                )
            )
            fig_local.add_vline(x=0, line_color="#94A3B8", line_width=1.2)
            fig_local.update_xaxes(title="SHAP Contribution (Red = Churn Risk ↑, Green = Retain ↑)")
            fig_local.update_yaxes(title="")
            st.plotly_chart(
                apply_plotly_theme(fig_local, height=340, title=f"Local Explanation — Customer {selected_id}"),
                width="stretch",
            )

        if result.get("recommendations"):
            with st.expander("View Customer-Specific Retention Recommendations", expanded=False):
                for rec in result["recommendations"][:3]:
                    render_recommendation_card(rec)

    st.markdown(f'<div class="disclaimer-bar">{RETENTION_DISCLAIMER}</div>', unsafe_allow_html=True)
