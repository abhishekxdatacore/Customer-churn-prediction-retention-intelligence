"""PAGE 6: Batch Customer Churn Prediction."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

import config
from dashboard.ui_utils import (
    apply_plotly_theme,
    render_kpi_card,
    render_page_header,
    render_section_title,
)
from database.db import log_batch_predictions
from src.data_loader import load_raw_dataset, validate_dataset
from src.prediction import predict_batch
from src.retention import RETENTION_DISCLAIMER


def render_batch_prediction_page(
    pipeline: Any | None,
    metadata: dict[str, Any] | None,
    sample_df: pd.DataFrame | None,
    low_max: float,
    high_min: float,
    decision_threshold: float,
) -> None:
    """Render CSV upload, validation, bulk ML scoring, visual summary, and CSV export."""
    render_page_header(
        "Batch Customer Churn Prediction",
        "Upload a customer CSV file to validate schemas, generate bulk churn probabilities, assign risk tiers, and export results.",
    )

    if pipeline is None:
        st.error("Trained model not loaded. Run `python -m src.model_training` first.")
        return

    with st.expander("Required CSV Schema & Downloadable Template", expanded=False):
        st.markdown(
            "Your uploaded CSV must contain the 19 required feature columns (optional: `customerID`). "
            "The `Churn` target column is not required for batch scoring."
        )
        st.code(", ".join([config.ID_COLUMN] + config.REQUIRED_INPUT_COLUMNS))
        if sample_df is not None and not sample_df.empty:
            template_cols = [config.ID_COLUMN] + config.REQUIRED_INPUT_COLUMNS
            tmpl_csv = (
                sample_df[[c for c in template_cols if c in sample_df.columns]]
                .head(25)
                .to_csv(index=False)
                .encode("utf-8")
            )
            st.download_button(
                "Download Sample Batch CSV (25 Real Records, No Target)",
                data=tmpl_csv,
                file_name="sample_batch_customers.csv",
                mime="text/csv",
            )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV File",
        type=["csv"],
        help="Upload a CSV following the IBM Telco feature schema.",
    )

    if uploaded_file is None:
        st.info("Upload a CSV file above (or download the 25-row sample template to test batch scoring).")
        return

    try:
        batch_raw = load_raw_dataset(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        return

    validation = validate_dataset(batch_raw, require_target=False, require_id=False)
    if not validation["is_valid"]:
        st.error("CSV validation failed:")
        for err in validation["errors"]:
            st.markdown(f"- {err}")
        return

    st.success(
        f"Validation passed: **{validation['row_count']:,} rows**, **{validation['column_count']} columns**."
    )
    if validation["warnings"]:
        with st.expander(f"Validation Warnings ({len(validation['warnings'])})", expanded=False):
            for w in validation["warnings"]:
                st.warning(w)

    log_to_db = st.checkbox("Log batch predictions to SQLite history (up to 500 rows)", value=True)
    if st.button("Run Batch Predictions", type="primary"):
        try:
            with st.spinner(f"Scoring {len(batch_raw):,} customer records..."):
                scored_df, summary = predict_batch(
                    batch_raw,
                    pipeline=pipeline,
                    metadata=metadata,
                    low_max=low_max,
                    high_min=high_min,
                    decision_threshold=decision_threshold,
                )
        except Exception as exc:
            st.error(f"Batch prediction error: {exc}")
            return

        if log_to_db:
            try:
                logged = log_batch_predictions(
                    scored_df=scored_df,
                    model_name=summary["model_name"],
                    model_version=summary["model_version"],
                    decision_threshold=decision_threshold,
                )
                st.toast(f"Logged {logged} batch predictions to SQLite.")
            except Exception as exc:
                st.warning(f"Scoring succeeded, but database logging failed: {exc}")

        st.session_state["last_batch_scored_df"] = scored_df
        st.session_state["last_batch_summary"] = summary

    if "last_batch_scored_df" in st.session_state:
        scored_df = st.session_state["last_batch_scored_df"]
        summary = st.session_state["last_batch_summary"]

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi_card("Customers Scored", f"{summary['total_customers']:,}", f"Model: {summary['model_name']}", "blue")
        with c2:
            render_kpi_card(
                "Predicted Churn",
                f"{summary['predicted_churn_count']:,}",
                f"{summary['predicted_churn_rate_pct']:.1f}% (th={decision_threshold:.2f})",
                "red",
                config.THEME["danger"],
            )
        with c3:
            render_kpi_card("High Risk", f"{summary['high_risk_count']:,}", f"≥{high_min:.0%} probability", "amber")
        with c4:
            render_kpi_card("Medium Risk", f"{summary['medium_risk_count']:,}", f"{low_max:.0%}–{high_min:.0%}", "cyan")
        with c5:
            render_kpi_card(
                "Monthly Rev. at Risk",
                f"${summary['total_monthly_rev_at_risk']:,.0f}",
                f"Avg prob: {summary['avg_churn_probability_pct']:.1f}%",
                "indigo",
            )

        col_l, col_r = st.columns(2)
        with col_l:
            fig_hist = px.histogram(
                scored_df,
                x="churn_probability_pct",
                color="risk_tier",
                nbins=25,
                color_discrete_map={
                    "High Risk": config.THEME["danger"],
                    "Medium Risk": config.THEME["warning"],
                    "Low Risk": config.THEME["success"],
                },
            )
            fig_hist.update_xaxes(title="Predicted Churn Probability (%)")
            fig_hist.update_yaxes(title="Customer Count")
            st.plotly_chart(
                apply_plotly_theme(fig_hist, height=320, title="Batch Churn Probability Distribution"),
                width="stretch",
            )

        with col_r:
            tier_df = (
                scored_df["risk_tier"]
                .value_counts()
                .reindex(["High Risk", "Medium Risk", "Low Risk"])
                .fillna(0)
                .reset_index()
            )
            tier_df.columns = ["Risk Tier", "Customers"]
            fig_pie = px.pie(
                tier_df,
                names="Risk Tier",
                values="Customers",
                hole=0.5,
                color="Risk Tier",
                color_discrete_map={
                    "High Risk": config.THEME["danger"],
                    "Medium Risk": config.THEME["warning"],
                    "Low Risk": config.THEME["success"],
                },
            )
            st.plotly_chart(
                apply_plotly_theme(fig_pie, height=320, title="Risk Tier Breakdown"),
                width="stretch",
            )

        render_section_title("Scored Customer Results (Sorted by Churn Risk)")
        sorted_df = scored_df.sort_values("churn_probability", ascending=False)
        st.dataframe(sorted_df.head(200), width="stretch", hide_index=True)

        csv_out = sorted_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Full Prediction Results CSV",
            data=csv_out,
            file_name="churn_batch_predictions.csv",
            mime="text/csv",
            type="primary",
        )
        st.markdown(f'<div class="disclaimer-bar">{RETENTION_DISCLAIMER}</div>', unsafe_allow_html=True)
