"""PAGE 2: Exploratory Data Analysis & Data Quality Report."""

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
from src.data_loader import generate_data_quality_report
from src.preprocessing import analyze_outliers_iqr, get_preprocessing_documentation


def _churn_rate_bar(df: pd.DataFrame, col: str, title: str, height: int = 340) -> go.Figure:
    grp = (
        df.groupby(col, as_index=False)
        .agg(Customers=("Churn_binary", "count"), ChurnRate=("Churn_binary", lambda s: s.mean() * 100))
        .sort_values("ChurnRate", ascending=False)
    )
    fig = px.bar(
        grp,
        x=col,
        y="ChurnRate",
        color="ChurnRate",
        color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
        text=grp.apply(lambda r: f"{r['ChurnRate']:.1f}% ({int(r['Customers']):,})", axis=1),
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(title="Churn Rate (%)", range=[0, max(grp["ChurnRate"].max() * 1.25, 10)])
    fig.update_xaxes(title=col)
    fig.update_layout(coloraxis_showscale=False)
    return apply_plotly_theme(fig, height=height, title=title)


def render_eda_page(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> None:
    """Render comprehensive interactive EDA and data quality analysis."""
    render_page_header(
        "Exploratory Data Analysis & Data Quality",
        "Inspect demographics, contracts, service adoption, payment behaviour, numerical distributions, and data health.",
    )

    # Interactive segment filters
    with st.expander("Interactive Segment Filters", expanded=False):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sel_contract = st.multiselect(
                "Contract",
                options=sorted(cleaned_df["Contract"].unique().tolist()),
                default=sorted(cleaned_df["Contract"].unique().tolist()),
            )
        with f2:
            sel_internet = st.multiselect(
                "Internet Service",
                options=sorted(cleaned_df["InternetService"].unique().tolist()),
                default=sorted(cleaned_df["InternetService"].unique().tolist()),
            )
        with f3:
            sel_payment = st.multiselect(
                "Payment Method",
                options=sorted(cleaned_df["PaymentMethod"].unique().tolist()),
                default=sorted(cleaned_df["PaymentMethod"].unique().tolist()),
            )
        with f4:
            max_t = int(cleaned_df["tenure"].max())
            tenure_range = st.slider("Tenure Range (months)", 0, max_t, (0, max_t))

    df = cleaned_df[
        cleaned_df["Contract"].isin(sel_contract)
        & cleaned_df["InternetService"].isin(sel_internet)
        & cleaned_df["PaymentMethod"].isin(sel_payment)
        & cleaned_df["tenure"].between(tenure_range[0], tenure_range[1])
    ].copy()

    if df.empty:
        st.warning("No customer records match the selected filters. Adjust filter criteria.")
        return

    st.caption(f"Analyzing **{len(df):,}** of **{len(cleaned_df):,}** records (Churn rate: **{df['Churn_binary'].mean()*100:.2f}%**).")

    tabs = st.tabs(
        [
            "Demographics",
            "Contracts & Payments",
            "Services",
            "Charges & Tenure",
            "Correlations & Outliers",
            "Data Quality & Pipeline",
        ]
    )

    # Tab 1: Demographics
    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                _churn_rate_bar(df, "gender", "Churn Rate by Gender"),
                width="stretch",
            )
        with c2:
            df_demo = df.copy()
            df_demo["SeniorStatus"] = df_demo["SeniorCitizen"].map({0: "Non-Senior (0)", 1: "Senior Citizen (1)"})
            st.plotly_chart(
                _churn_rate_bar(df_demo, "SeniorStatus", "Churn Rate by Senior Citizen Status"),
                width="stretch",
            )
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                _churn_rate_bar(df, "Partner", "Churn Rate by Partner Status"),
                width="stretch",
            )
        with c4:
            st.plotly_chart(
                _churn_rate_bar(df, "Dependents", "Churn Rate by Dependents"),
                width="stretch",
            )
        sc_rate = df.loc[df["SeniorCitizen"] == 1, "Churn_binary"].mean() * 100
        non_sc_rate = df.loc[df["SeniorCitizen"] == 0, "Churn_binary"].mean() * 100
        if pd.notna(sc_rate) and pd.notna(non_sc_rate):
            render_insight(
                f"<b>Demographic Insight:</b> Senior citizens churn at <b>{sc_rate:.1f}%</b> vs "
                f"<b>{non_sc_rate:.1f}%</b> for non-seniors, while gender shows minimal churn gap."
            )

    # Tab 2: Contracts & Payments
    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                _churn_rate_bar(df, "Contract", "Churn Rate by Contract Type"),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                _churn_rate_bar(df, "PaymentMethod", "Churn Rate by Payment Method"),
                width="stretch",
            )
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                _churn_rate_bar(df, "PaperlessBilling", "Churn Rate by Paperless Billing"),
                width="stretch",
            )
        with c4:
            cross = (
                df.groupby(["Contract", "PaymentMethod"], as_index=False)["Churn_binary"]
                .mean()
                .assign(ChurnPct=lambda d: d["Churn_binary"] * 100)
                .pivot(index="Contract", columns="PaymentMethod", values="ChurnPct")
            )
            fig_hm = px.imshow(
                cross,
                text_auto=".1f",
                color_continuous_scale=["#0F2942", "#3B82F6", "#F59E0B", "#EF4444"],
                aspect="auto",
            )
            fig_hm.update_layout(coloraxis_colorbar_title="Churn %")
            st.plotly_chart(
                apply_plotly_theme(fig_hm, height=340, title="Churn % Heatmap: Contract × Payment Method"),
                width="stretch",
            )

    # Tab 3: Services
    with tabs[2]:
        service_selector = st.selectbox(
            "Inspect Subscription Service",
            [
                "InternetService",
                "OnlineSecurity",
                "TechSupport",
                "OnlineBackup",
                "DeviceProtection",
                "StreamingTV",
                "StreamingMovies",
                "PhoneService",
                "MultipleLines",
            ],
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                _churn_rate_bar(df, service_selector, f"Churn Rate by {service_selector}"),
                width="stretch",
            )
        with c2:
            # Distribution pie chart of service adoption
            vc = df[service_selector].value_counts().reset_index()
            vc.columns = [service_selector, "Customers"]
            fig_pie = px.pie(
                vc,
                names=service_selector,
                values="Customers",
                hole=0.45,
                color_discrete_sequence=config.PLOTLY_COLORWAY,
            )
            st.plotly_chart(
                apply_plotly_theme(fig_pie, height=340, title=f"Distribution of {service_selector}"),
                width="stretch",
            )

        # Add-on count vs churn
        svc_cols = [c for c in config.SERVICE_COLUMNS if c in df.columns]
        df_svc = df.copy()
        df_svc["ActiveServices"] = sum((df_svc[c] == "Yes").astype(int) for c in svc_cols)
        svc_grp = (
            df_svc.groupby("ActiveServices", as_index=False)
            .agg(Customers=("Churn_binary", "count"), ChurnRate=("Churn_binary", lambda s: s.mean() * 100))
        )
        fig_sc = px.bar(
            svc_grp,
            x="ActiveServices",
            y="ChurnRate",
            color="Customers",
            text=svc_grp["ChurnRate"].map(lambda v: f"{v:.1f}%"),
            color_continuous_scale=["#1D4ED8", "#06B6D4"],
        )
        fig_sc.update_traces(textposition="outside")
        fig_sc.update_xaxes(title="Number of Active Subscribed Services")
        fig_sc.update_yaxes(title="Churn Rate (%)", range=[0, max(svc_grp["ChurnRate"].max() * 1.25, 10)])
        st.plotly_chart(
            apply_plotly_theme(fig_sc, height=320, title="Churn Rate vs Service Adoption Depth"),
            width="stretch",
        )

    # Tab 4: Charges & Tenure
    with tabs[3]:
        c1, c2 = st.columns(2)
        with c1:
            fig_t = px.histogram(
                df,
                x="tenure",
                color="Churn",
                nbins=30,
                barmode="overlay",
                opacity=0.72,
                color_discrete_map={"No": config.THEME["accent_primary"], "Yes": config.THEME["danger"]},
            )
            fig_t.update_xaxes(title="Tenure (Months)")
            st.plotly_chart(
                apply_plotly_theme(fig_t, height=340, title="Tenure Distribution by Churn"),
                width="stretch",
            )
        with c2:
            fig_m = px.histogram(
                df,
                x="MonthlyCharges",
                color="Churn",
                nbins=30,
                barmode="overlay",
                opacity=0.72,
                color_discrete_map={"No": config.THEME["accent_primary"], "Yes": config.THEME["danger"]},
            )
            fig_m.update_xaxes(title="Monthly Charges ($)")
            st.plotly_chart(
                apply_plotly_theme(fig_m, height=340, title="Monthly Charges Distribution by Churn"),
                width="stretch",
            )

        c3, c4 = st.columns(2)
        with c3:
            fig_box = px.box(
                df,
                x="Contract",
                y="MonthlyCharges",
                color="Churn",
                color_discrete_map={"No": config.THEME["success"], "Yes": config.THEME["danger"]},
            )
            fig_box.update_yaxes(title="Monthly Charges ($)")
            st.plotly_chart(
                apply_plotly_theme(fig_box, height=350, title="Monthly Charges Box Plot by Contract & Churn"),
                width="stretch",
            )
        with c4:
            sample_scatter = df.sample(n=min(1200, len(df)), random_state=42)
            fig_scat = px.scatter(
                sample_scatter,
                x="tenure",
                y="MonthlyCharges",
                color="Churn",
                opacity=0.6,
                hover_data=["Contract", "InternetService", "TotalCharges"],
                color_discrete_map={"No": config.THEME["accent_cyan"], "Yes": config.THEME["danger"]},
            )
            fig_scat.update_xaxes(title="Tenure (Months)")
            fig_scat.update_yaxes(title="Monthly Charges ($)")
            st.plotly_chart(
                apply_plotly_theme(fig_scat, height=350, title="Tenure vs Monthly Charges (Sampled)"),
                width="stretch",
            )

    # Tab 5: Correlations & Outliers
    with tabs[4]:
        num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn_binary"]
        corr = df[num_cols].apply(pd.to_numeric, errors="coerce").corr().round(3)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            aspect="auto",
        )
        st.plotly_chart(
            apply_plotly_theme(fig_corr, height=390, title="Numerical Feature Correlation Heatmap (Pearson)"),
            width="stretch",
        )
        render_insight(
            "<b>Correlation Insight:</b> Tenure and TotalCharges are strongly positively correlated "
            "(cumulative billing over time), while Tenure correlates negatively with Churn "
            "and MonthlyCharges correlates positively with Churn."
        )

        render_section_title("IQR Outlier Analysis")
        outlier_df = analyze_outliers_iqr(df)
        st.dataframe(outlier_df, width="stretch", hide_index=True)

    # Tab 6: Data Quality & Pipeline Docs
    with tabs[5]:
        report = generate_data_quality_report(raw_df)
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            render_kpi_card("Raw Rows", f"{report['row_count']:,}", f"{report['column_count']} columns", "blue")
        with q2:
            render_kpi_card("Completeness", f"{report['completeness_pct']:.2f}%", f"{report['total_missing_including_blanks']} missing/blank cells", "green")
        with q3:
            render_kpi_card("Duplicate Rows", f"{report['duplicate_rows']:,}", f"{report['duplicate_ids']} duplicate IDs", "amber")
        with q4:
            render_kpi_card("Memory Usage", f"{report['memory_mb']:.2f} MB", "Uncompressed CSV frame", "cyan")

        render_section_title("Column-Level Data Quality Profile (Raw Dataset)")
        st.dataframe(pd.DataFrame(report["column_profiles"]), width="stretch", hide_index=True)

        render_section_title("Documented Preprocessing & Feature Engineering Decisions")
        st.dataframe(
            pd.DataFrame(get_preprocessing_documentation()),
            width="stretch",
            hide_index=True,
        )
