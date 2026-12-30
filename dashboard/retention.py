"""PAGE 5: Customer Retention Intelligence."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from dashboard.ui_utils import (
    apply_plotly_theme,
    render_insight,
    render_kpi_card,
    render_page_header,
    render_section_title,
)
from src.prediction import classify_risk_tier
from src.retention import (
    RETENTION_DISCLAIMER,
    build_segment_retention_summary,
    summarize_primary_action,
)


def _score_customer_base(
    df: pd.DataFrame,
    pipeline: Any,
    low_max: float,
    high_min: float,
) -> pd.DataFrame:
    scored = df.copy()
    probs = np.clip(pipeline.predict_proba(df[config.REQUIRED_INPUT_COLUMNS])[:, 1], 0.0, 1.0)
    scored["churn_probability"] = np.round(probs, 4)
    scored["churn_probability_pct"] = np.round(probs * 100, 1)
    scored["risk_tier"] = [classify_risk_tier(float(p), low_max, high_min) for p in probs]
    scored["monthly_rev_at_risk"] = np.round(
        pd.to_numeric(scored["MonthlyCharges"], errors="coerce").fillna(0.0) * probs, 2
    )
    return scored


def render_retention_page(
    df: pd.DataFrame,
    pipeline: Any | None,
    low_max: float,
    high_min: float,
) -> None:
    """Render high-risk customer identification, segment revenue exposure, and downloadable reports."""
    render_page_header(
        "Customer Retention Intelligence Center",
        "Prioritize high-risk segments, quantify expected monthly revenue at risk, and export actionable outreach lists.",
    )

    if pipeline is None:
        st.error("Trained model not loaded. Run `python -m src.model_training` first.")
        return

    scored_df = _score_customer_base(df, pipeline, low_max, high_min)

    high_df = scored_df[scored_df["risk_tier"] == "High Risk"]
    med_df = scored_df[scored_df["risk_tier"] == "Medium Risk"]
    low_df = scored_df[scored_df["risk_tier"] == "Low Risk"]
    expected_rev_risk = float(scored_df["monthly_rev_at_risk"].sum())
    high_risk_mrr = float(pd.to_numeric(high_df["MonthlyCharges"], errors="coerce").sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card(
            "High-Risk Customers",
            f"{len(high_df):,}",
            f"{len(high_df)/len(scored_df)*100:.1f}% of base (≥{high_min:.0%})",
            "red",
            config.THEME["danger"],
        )
    with c2:
        render_kpi_card(
            "Medium-Risk Customers",
            f"{len(med_df):,}",
            f"{len(med_df)/len(scored_df)*100:.1f}% of base",
            "amber",
        )
    with c3:
        render_kpi_card(
            "Low-Risk Customers",
            f"{len(low_df):,}",
            f"{len(low_df)/len(scored_df)*100:.1f}% of base (<{low_max:.0%})",
            "green",
        )
    with c4:
        render_kpi_card(
            "High-Risk MRR Exposure",
            f"${high_risk_mrr:,.0f}",
            f"~${high_risk_mrr*12:,.0f} annualized",
            "indigo",
        )
    with c5:
        render_kpi_card(
            "Expected Monthly Risk",
            f"${expected_rev_risk:,.0f}",
            "Σ (MonthlyCharges × Churn Prob)",
            "cyan",
        )

    # Risk Tier Visualizations
    col_l, col_r = st.columns(2)
    with col_l:
        tier_counts = (
            scored_df["risk_tier"]
            .value_counts()
            .reindex(["High Risk", "Medium Risk", "Low Risk"])
            .fillna(0)
            .reset_index()
        )
        tier_counts.columns = ["Risk Tier", "Customers"]
        fig_tier = px.bar(
            tier_counts,
            x="Risk Tier",
            y="Customers",
            color="Risk Tier",
            text=tier_counts["Customers"].map(lambda v: f"{int(v):,}"),
            color_discrete_map={
                "High Risk": config.THEME["danger"],
                "Medium Risk": config.THEME["warning"],
                "Low Risk": config.THEME["success"],
            },
        )
        fig_tier.update_traces(textposition="outside")
        fig_tier.update_layout(showlegend=False)
        fig_tier.update_yaxes(range=[0, tier_counts["Customers"].max() * 1.2])
        st.plotly_chart(
            apply_plotly_theme(fig_tier, height=340, title="Customer Base by Predicted Risk Tier"),
            width="stretch",
        )

    with col_r:
        sample_sc = scored_df.sample(n=min(1200, len(scored_df)), random_state=42)
        fig_sc = px.scatter(
            sample_sc,
            x="tenure",
            y="MonthlyCharges",
            color="risk_tier",
            opacity=0.65,
            hover_data=["customerID", "Contract", "InternetService", "churn_probability_pct"],
            color_discrete_map={
                "High Risk": config.THEME["danger"],
                "Medium Risk": config.THEME["warning"],
                "Low Risk": config.THEME["success"],
            },
        )
        fig_sc.update_xaxes(title="Tenure (Months)")
        fig_sc.update_yaxes(title="Monthly Charges ($)")
        st.plotly_chart(
            apply_plotly_theme(fig_sc, height=340, title="Risk Landscape: Tenure vs Monthly Charges"),
            width="stretch",
        )

    # Segment Summary
    render_section_title("Segment-Level Retention Exposure (Contract × Internet Service)")
    seg_df = build_segment_retention_summary(scored_df)
    st.dataframe(seg_df, width="stretch", hide_index=True)

    if not seg_df.empty:
        top_seg = seg_df.iloc[0]
        render_insight(
            f"<b>Highest Exposure Segment:</b> <b>{top_seg['Contract']} + {top_seg['InternetService']}</b> "
            f"accounts for <b>${top_seg['Expected_Monthly_Rev_At_Risk']:,.0f}/month</b> in probability-weighted "
            f"revenue at risk across <b>{int(top_seg['Customers']):,}</b> customers "
            f"(avg churn probability: <b>{top_seg['Avg_Churn_Prob_%']:.1f}%</b>)."
        )

    # Priority Outreach Queue
    render_section_title("Priority High-Risk Retention Outreach Queue")
    f1, f2, f3 = st.columns(3)
    with f1:
        tier_filter = st.multiselect(
            "Risk Tiers",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk"],
        )
    with f2:
        contract_filter = st.multiselect(
            "Contract Filter",
            options=sorted(scored_df["Contract"].unique().tolist()),
            default=sorted(scored_df["Contract"].unique().tolist()),
        )
    with f3:
        top_n = st.slider("Max Customers in Queue", 20, 500, 100, step=20)

    queue_df = scored_df[
        scored_df["risk_tier"].isin(tier_filter) & scored_df["Contract"].isin(contract_filter)
    ].sort_values("monthly_rev_at_risk", ascending=False)

    export_df = queue_df.head(top_n).copy()
    export_df["recommended_action"] = [
        summarize_primary_action(row, float(row["churn_probability"]), str(row["risk_tier"]))
        for _, row in export_df.iterrows()
    ]

    display_cols = [
        "customerID",
        "risk_tier",
        "churn_probability_pct",
        "Contract",
        "InternetService",
        "tenure",
        "MonthlyCharges",
        "monthly_rev_at_risk",
        "PaymentMethod",
        "recommended_action",
    ]
    st.dataframe(
        export_df[[c for c in display_cols if c in export_df.columns]].rename(
            columns={
                "customerID": "Customer ID",
                "risk_tier": "Risk Tier",
                "churn_probability_pct": "Churn Prob (%)",
                "MonthlyCharges": "Monthly ($)",
                "monthly_rev_at_risk": "Rev at Risk ($)",
                "recommended_action": "Top Recommended Action",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    csv_bytes = export_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download Retention Report CSV ({len(export_df):,} prioritized accounts)",
        data=csv_bytes,
        file_name="retention_priority_report.csv",
        mime="text/csv",
        type="primary",
    )

    st.markdown(f'<div class="disclaimer-bar">{RETENTION_DISCLAIMER}</div>', unsafe_allow_html=True)
