"""PAGE 1: Executive Dashboard."""

from __future__ import annotations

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
    render_section_title,
)
from database.db import get_database_stats


def render_overview_page(
    df: pd.DataFrame,
    model_metadata: dict | None = None,
) -> None:
    """Render the executive KPI summary and churn segmentation overview."""
    render_page_header(
        "Executive Churn Intelligence Dashboard",
        "Real-time overview of customer retention, revenue exposure, segmentation patterns, and model readiness.",
    )

    total = len(df)
    churned = int((df["Churn"] == "Yes").sum()) if "Churn" in df.columns else 0
    retained = total - churned
    churn_rate = (churned / total * 100) if total > 0 else 0.0
    avg_monthly = float(pd.to_numeric(df["MonthlyCharges"], errors="coerce").mean())
    avg_tenure = float(pd.to_numeric(df["tenure"], errors="coerce").mean())
    monthly_rev_lost = (
        float(pd.to_numeric(df.loc[df["Churn"] == "Yes", "MonthlyCharges"], errors="coerce").sum())
        if "Churn" in df.columns
        else 0.0
    )

    # Top KPI row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Total Customers", f"{total:,}", "Active IBM Telco base", "blue")
    with c2:
        render_kpi_card(
            "Churned Customers",
            f"{churned:,}",
            f"{churn_rate:.1f}% of total base",
            "red",
            config.THEME["danger"],
        )
    with c3:
        render_kpi_card(
            "Retained Customers",
            f"{retained:,}",
            f"{100 - churn_rate:.1f}% retention rate",
            "green",
            config.THEME["success"],
        )
    with c4:
        render_kpi_card("Overall Churn Rate", f"{churn_rate:.2f}%", "Class imbalance ~1 : 2.77", "amber")
    with c5:
        render_kpi_card("Avg Monthly Charge", f"${avg_monthly:.2f}", f"Avg tenure: {avg_tenure:.1f} mo", "cyan")
    with c6:
        render_kpi_card(
            "Monthly Rev. Churned",
            f"${monthly_rev_lost:,.0f}",
            f"~${monthly_rev_lost * 12:,.0f} annualized",
            "indigo",
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    # Primary charts row
    col_l, col_r = st.columns([1.0, 1.45])
    with col_l:
        counts = df["Churn"].value_counts().reindex(["No", "Yes"]).fillna(0)
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=["Retained (No)", "Churned (Yes)"],
                    values=[int(counts.get("No", 0)), int(counts.get("Yes", 0))],
                    hole=0.60,
                    marker=dict(colors=[config.THEME["success"], config.THEME["danger"]]),
                    textinfo="label+percent",
                    hovertemplate="%{label}: <b>%{value:,}</b> customers (%{percent})<extra></extra>",
                )
            ]
        )
        fig_donut.add_annotation(
            text=f"<b>{churn_rate:.1f}%</b><br><span style='font-size:11px'>Churn</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20, color=config.THEME["text_primary"]),
        )
        st.plotly_chart(
            apply_plotly_theme(fig_donut, height=355, title="Overall Churn Distribution"),
            width="stretch",
        )

    with col_r:
        contract_summary = (
            df.groupby("Contract", as_index=False)
            .agg(
                Customers=("Churn", "count"),
                Churned=("Churn_binary", "sum"),
            )
            .assign(ChurnRate=lambda d: (d["Churned"] / d["Customers"] * 100).round(1))
            .sort_values("ChurnRate", ascending=False)
        )
        fig_contract = px.bar(
            contract_summary,
            x="Contract",
            y="ChurnRate",
            color="Contract",
            text=contract_summary.apply(
                lambda r: f"{r['ChurnRate']:.1f}%  (n={int(r['Customers']):,})", axis=1
            ),
            color_discrete_map={
                "Month-to-month": config.THEME["danger"],
                "One year": config.THEME["warning"],
                "Two year": config.THEME["success"],
            },
        )
        fig_contract.update_traces(textposition="outside", cliponaxis=False)
        fig_contract.update_yaxes(title="Churn Rate (%)", range=[0, max(contract_summary["ChurnRate"]) * 1.25])
        fig_contract.update_xaxes(title="Contract Type")
        fig_contract.update_layout(showlegend=False)
        st.plotly_chart(
            apply_plotly_theme(fig_contract, height=355, title="Churn Rate by Contract Type"),
            width="stretch",
        )

    # Secondary charts row
    col_a, col_b = st.columns(2)
    with col_a:
        inet_grp = (
            df.groupby(["InternetService", "Churn"], as_index=False)
            .size()
            .rename(columns={"size": "Customers"})
        )
        fig_inet = px.bar(
            inet_grp,
            x="InternetService",
            y="Customers",
            color="Churn",
            barmode="group",
            color_discrete_map={"No": config.THEME["accent_primary"], "Yes": config.THEME["danger"]},
        )
        fig_inet.update_xaxes(title="Internet Service")
        fig_inet.update_yaxes(title="Customer Count")
        st.plotly_chart(
            apply_plotly_theme(fig_inet, height=340, title="Customer Segmentation by Internet Service"),
            width="stretch",
        )

    with col_b:
        df_t = df.copy()
        df_t["TenureGroup"] = pd.cut(
            pd.to_numeric(df_t["tenure"], errors="coerce").fillna(0),
            bins=[-1, 12, 24, 48, 60, 72],
            labels=["0-12m", "13-24m", "25-48m", "49-60m", "61-72m"],
        ).astype(str)
        tenure_grp = (
            df_t.groupby("TenureGroup", as_index=False)
            .agg(Customers=("Churn", "count"), ChurnRate=("Churn_binary", lambda s: s.mean() * 100))
        )
        order = ["0-12m", "13-24m", "25-48m", "49-60m", "61-72m"]
        tenure_grp["TenureGroup"] = pd.Categorical(tenure_grp["TenureGroup"], categories=order, ordered=True)
        tenure_grp = tenure_grp.sort_values("TenureGroup")

        fig_ten = go.Figure()
        fig_ten.add_trace(
            go.Bar(
                x=tenure_grp["TenureGroup"],
                y=tenure_grp["ChurnRate"],
                name="Churn Rate (%)",
                marker_color=config.THEME["accent_cyan"],
                text=[f"{v:.1f}%" for v in tenure_grp["ChurnRate"]],
                textposition="outside",
            )
        )
        fig_ten.update_yaxes(title="Churn Rate (%)", range=[0, max(tenure_grp["ChurnRate"]) * 1.25])
        fig_ten.update_xaxes(title="Customer Tenure Cohort")
        st.plotly_chart(
            apply_plotly_theme(fig_ten, height=340, title="Churn Rate Across Tenure Lifecycle"),
            width="stretch",
        )

    # Dynamic Key Business Insights computed from actual data
    render_section_title("Key Business Insights (Computed from Live Dataset)")
    mtm_rate = float(df.loc[df["Contract"] == "Month-to-month", "Churn_binary"].mean() * 100)
    two_yr_rate = float(df.loc[df["Contract"] == "Two year", "Churn_binary"].mean() * 100)
    fiber_rate = float(df.loc[df["InternetService"] == "Fiber optic", "Churn_binary"].mean() * 100)
    echeck_rate = float(df.loc[df["PaymentMethod"] == "Electronic check", "Churn_binary"].mean() * 100)
    early_rate = float(df.loc[df["tenure"] <= 12, "Churn_binary"].mean() * 100)
    no_tech_rate = float(df.loc[df["TechSupport"] == "No", "Churn_binary"].mean() * 100)

    i1, i2 = st.columns(2)
    with i1:
        render_insight(
            f"<b>Contract Lock-In Gap:</b> Month-to-month customers churn at <b>{mtm_rate:.1f}%</b> "
            f"compared to just <b>{two_yr_rate:.1f}%</b> for two-year contracts "
            f"(<b>{mtm_rate / max(two_yr_rate, 0.1):.1f}× higher risk</b>)."
        )
        render_insight(
            f"<b>Early Lifecycle Vulnerability:</b> Customers in their first 12 months experience "
            f"a <b>{early_rate:.1f}%</b> churn rate, highlighting the value of structured onboarding."
        )
    with i2:
        render_insight(
            f"<b>Fiber Optic &amp; Support Exposure:</b> Fiber optic subscribers churn at "
            f"<b>{fiber_rate:.1f}%</b>, and accounts without Tech Support churn at <b>{no_tech_rate:.1f}%</b>."
        )
        render_insight(
            f"<b>Payment Friction:</b> Electronic check payers exhibit a <b>{echeck_rate:.1f}%</b> "
            "churn rate — substantially higher than automatic payment methods."
        )

    # Bottom system snapshot strip
    render_section_title("System & Model Readiness")
    try:
        db_stats = get_database_stats()
    except Exception:
        db_stats = {"customers": 0, "predictions": 0, "model_runs": 0}

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        best_name = model_metadata.get("best_model_name", "Not Trained") if model_metadata else "Not Trained"
        render_kpi_card("Active ML Model", best_name, "Selected by composite CV score", "blue")
    with s2:
        roc = (
            f"{model_metadata['best_test_metrics']['roc_auc']:.4f}"
            if model_metadata and "best_test_metrics" in model_metadata
            else "N/A"
        )
        pr = (
            f"PR-AUC: {model_metadata['best_test_metrics']['pr_auc']:.4f}"
            if model_metadata and "best_test_metrics" in model_metadata
            else "Run training first"
        )
        render_kpi_card("Hold-Out ROC-AUC", roc, pr, "cyan")
    with s3:
        render_kpi_card(
            "SQLite Customers",
            f"{db_stats['customers']:,}",
            f"{db_stats['model_runs']} logged model runs",
            "green",
        )
    with s4:
        render_kpi_card(
            "Logged Predictions",
            f"{db_stats['predictions']:,}",
            "Individual & batch audit log",
            "indigo",
        )
