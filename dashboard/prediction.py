"""PAGE 4: Individual Customer Churn Prediction."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

import config
from dashboard.ui_utils import (
    apply_plotly_theme,
    render_insight,
    render_page_header,
    render_recommendation_card,
    render_risk_badge,
    render_section_title,
)
from database.db import get_recent_predictions, log_prediction
from src.prediction import predict_single_customer
from src.retention import RETENTION_DISCLAIMER

PRESET_PROFILES: dict[str, dict[str, Any]] = {
    "Custom Input": {},
    "High-Risk New Fiber Customer": {
        "customer_id": "DEMO-HIGH-001",
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 99.5,
        "TotalCharges": 199.0,
    },
    "Loyal Two-Year Family Account": {
        "customer_id": "DEMO-LOW-001",
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 64,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 68.0,
        "TotalCharges": 4352.0,
    },
}


def _idx(options: list[str], value: str) -> int:
    return options.index(value) if value in options else 0


def render_prediction_page(
    pipeline: Any | None,
    metadata: dict[str, Any] | None,
    low_max: float,
    high_min: float,
    decision_threshold: float,
) -> None:
    """Render interactive 19-feature customer churn prediction form & explanation."""
    render_page_header(
        "Individual Customer Churn Prediction",
        "Predict churn probability for a single customer, inspect local SHAP drivers, and generate tailored retention actions.",
    )

    if pipeline is None:
        st.error(
            "Trained model artifact is not loaded. Run `python -m src.model_training` first."
        )
        return

    preset_name = st.selectbox("Load Sample Profile (Optional)", list(PRESET_PROFILES.keys()))
    p = PRESET_PROFILES[preset_name]

    with st.form("individual_churn_form"):
        st.markdown("**1. Customer Demographics & Tenure**")
        d1, d2, d3, d4, d5 = st.columns(5)
        with d1:
            customer_id = st.text_input("Customer ID", value=p.get("customer_id", "NEW-CUST-1001"))
        with d2:
            gender_opts = config.VALID_CATEGORIES["gender"]
            gender = st.selectbox("Gender", gender_opts, index=_idx(gender_opts, p.get("gender", "Female")))
        with d3:
            sc_label = st.selectbox("Senior Citizen", ["No (0)", "Yes (1)"], index=p.get("SeniorCitizen", 0))
            senior_citizen = 1 if "1" in sc_label else 0
        with d4:
            yn_opts = ["Yes", "No"]
            partner = st.selectbox("Partner", yn_opts, index=_idx(yn_opts, p.get("Partner", "No")))
        with d5:
            dependents = st.selectbox("Dependents", yn_opts, index=_idx(yn_opts, p.get("Dependents", "No")))

        st.markdown("**2. Services & Add-Ons**")
        s1, s2, s3, s4, s5 = st.columns(5)
        with s1:
            phone_service = st.selectbox("Phone Service", yn_opts, index=_idx(yn_opts, p.get("PhoneService", "Yes")))
        with s2:
            ml_opts = config.VALID_CATEGORIES["MultipleLines"]
            multiple_lines = st.selectbox("Multiple Lines", ml_opts, index=_idx(ml_opts, p.get("MultipleLines", "No")))
        with s3:
            inet_opts = config.VALID_CATEGORIES["InternetService"]
            internet_service = st.selectbox("Internet Service", inet_opts, index=_idx(inet_opts, p.get("InternetService", "Fiber optic")))
        with s4:
            os_opts = config.VALID_CATEGORIES["OnlineSecurity"]
            online_security = st.selectbox("Online Security", os_opts, index=_idx(os_opts, p.get("OnlineSecurity", "No")))
        with s5:
            ob_opts = config.VALID_CATEGORIES["OnlineBackup"]
            online_backup = st.selectbox("Online Backup", ob_opts, index=_idx(ob_opts, p.get("OnlineBackup", "No")))

        s6, s7, s8, s9, s10 = st.columns(5)
        with s6:
            dp_opts = config.VALID_CATEGORIES["DeviceProtection"]
            device_protection = st.selectbox("Device Protection", dp_opts, index=_idx(dp_opts, p.get("DeviceProtection", "No")))
        with s7:
            ts_opts = config.VALID_CATEGORIES["TechSupport"]
            tech_support = st.selectbox("Tech Support", ts_opts, index=_idx(ts_opts, p.get("TechSupport", "No")))
        with s8:
            stv_opts = config.VALID_CATEGORIES["StreamingTV"]
            streaming_tv = st.selectbox("Streaming TV", stv_opts, index=_idx(stv_opts, p.get("StreamingTV", "No")))
        with s9:
            sm_opts = config.VALID_CATEGORIES["StreamingMovies"]
            streaming_movies = st.selectbox("Streaming Movies", sm_opts, index=_idx(sm_opts, p.get("StreamingMovies", "No")))
        with s10:
            paperless = st.selectbox("Paperless Billing", yn_opts, index=_idx(yn_opts, p.get("PaperlessBilling", "Yes")))

        st.markdown("**3. Contract, Billing & Charges**")
        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            c_opts = config.VALID_CATEGORIES["Contract"]
            contract = st.selectbox("Contract", c_opts, index=_idx(c_opts, p.get("Contract", "Month-to-month")))
        with b2:
            pm_opts = config.VALID_CATEGORIES["PaymentMethod"]
            payment_method = st.selectbox("Payment Method", pm_opts, index=_idx(pm_opts, p.get("PaymentMethod", "Electronic check")))
        with b3:
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=int(p.get("tenure", 12)), step=1)
        with b4:
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=float(p.get("MonthlyCharges", 79.95)), step=1.0)
        with b5:
            default_tc = float(p.get("TotalCharges", tenure * monthly_charges))
            total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=default_tc, step=10.0)

        save_db = st.checkbox("Log this prediction to SQLite Prediction History", value=True)
        submitted = st.form_submit_button("Predict Customer Churn Risk", type="primary", width="stretch")

    if submitted:
        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        try:
            with st.spinner("Running ML inference & SHAP explanation..."):
                result = predict_single_customer(
                    customer_data=customer_data,
                    pipeline=pipeline,
                    metadata=metadata,
                    low_max=low_max,
                    high_min=high_min,
                    decision_threshold=decision_threshold,
                    include_shap=True,
                )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        if save_db:
            try:
                log_prediction(
                    customer_id=customer_id,
                    prediction_result=result,
                    input_snapshot=customer_data,
                    mode="individual",
                )
            except Exception as exc:
                st.warning(f"Prediction succeeded, but SQLite logging failed: {exc}")

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        g_col, info_col = st.columns([1.05, 1.35])

        with g_col:
            prob_pct = result["churn_probability_pct"]
            gauge_color = (
                config.THEME["danger"]
                if result["risk_tier"] == "High Risk"
                else config.THEME["warning"]
                if result["risk_tier"] == "Medium Risk"
                else config.THEME["success"]
            )
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob_pct,
                    number={"suffix": "%", "font": {"size": 40, "color": config.THEME["text_primary"]}},
                    title={"text": "Estimated Churn Probability", "font": {"size": 14, "color": config.THEME["text_secondary"]}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": config.THEME["text_secondary"]},
                        "bar": {"color": gauge_color},
                        "bgcolor": "#0F1B33",
                        "steps": [
                            {"range": [0, low_max * 100], "color": "rgba(16,185,129,0.22)"},
                            {"range": [low_max * 100, high_min * 100], "color": "rgba(245,158,11,0.22)"},
                            {"range": [high_min * 100, 100], "color": "rgba(239,68,68,0.22)"},
                        ],
                        "threshold": {
                            "line": {"color": "#FFFFFF", "width": 3},
                            "thickness": 0.75,
                            "value": decision_threshold * 100,
                        },
                    },
                )
            )
            st.plotly_chart(apply_plotly_theme(fig_gauge, height=290), width="stretch")

        with info_col:
            render_section_title(f"Prediction Summary — {customer_id}")
            badge_html = render_risk_badge(result["risk_tier"])
            st.markdown(
                f"""
                <div class="kpi-card accent-blue" style="margin-bottom:0.75rem;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                        <span style="font-size:1.35rem;font-weight:800;">{result['predicted_label']}</span>
                        {badge_html}
                    </div>
                    <div style="color:#94A3B8;font-size:0.86rem;line-height:1.6;">
                        <b>Model:</b> {result['model_name']} (v{result['model_version']}) &nbsp;|&nbsp;
                        <b>Decision Threshold:</b> {decision_threshold:.2f}<br>
                        <b>Risk Bands:</b> Low &lt; {low_max:.0%} &nbsp;•&nbsp;
                        Medium {low_max:.0%}–{high_min:.0%} &nbsp;•&nbsp;
                        High &ge; {high_min:.0%}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            shap_exp = result.get("shap_explanation") or {}
            if shap_exp.get("narrative"):
                render_insight(shap_exp["narrative"].replace("**", "<b>", 1).replace("**", "</b>", 1).replace("**", "<b>", 1).replace("**", "</b>", 1))

        # SHAP contribution bar chart
        if shap_exp.get("top_contributions"):
            render_section_title(f"Why This Prediction? — Local SHAP Feature Impact ({shap_exp['explainer_type']})")
            contrib = list(reversed(shap_exp["top_contributions"]))
            fig_shap = go.Figure(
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
            fig_shap.add_vline(x=0, line_color="#64748B", line_width=1.5)
            fig_shap.update_xaxes(title="SHAP Contribution (Red = Increases Risk, Green = Reduces Risk)")
            fig_shap.update_yaxes(title="")
            st.plotly_chart(
                apply_plotly_theme(fig_shap, height=340),
                width="stretch",
            )

        # Actionable recommendations
        render_section_title("Tailored Retention Recommendations")
        for rec in result["recommendations"]:
            render_recommendation_card(rec)

        st.markdown(f'<div class="disclaimer-bar">{RETENTION_DISCLAIMER}</div>', unsafe_allow_html=True)

    # Prediction History from SQLite
    render_section_title("Recent Prediction History (SQLite Audit Log)")
    try:
        hist_df = get_recent_predictions(limit=15)
        if hist_df.empty:
            st.info("No predictions logged yet. Submit the form above to record predictions.")
        else:
            st.dataframe(hist_df, width="stretch", hide_index=True)
    except Exception as exc:
        st.warning(f"Could not read prediction history from database: {exc}")
