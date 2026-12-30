"""Main Streamlit Application — Customer Churn Prediction & Retention Intelligence System."""

from __future__ import annotations

import streamlit as st

import config
from dashboard.batch_prediction import render_batch_prediction_page
from dashboard.eda import render_eda_page
from dashboard.explainability import render_explainability_page
from dashboard.model_performance import render_model_performance_page
from dashboard.overview import render_overview_page
from dashboard.prediction import render_prediction_page
from dashboard.retention import render_retention_page
from dashboard.ui_utils import inject_custom_css
from database.db import init_db
from src.data_loader import get_dataset_instructions, load_raw_dataset
from src.explainability import load_shap_summary
from src.prediction import load_evaluation_results, load_model_bundle
from src.preprocessing import clean_raw_dataframe

st.set_page_config(
    page_title="Customer Churn Intelligence System",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


@st.cache_data(show_spinner=False)
def _load_datasets():
    raw_df = load_raw_dataset()
    cleaned_df, _ = clean_raw_dataframe(
        raw_df, drop_duplicates=True, impute_total_charges_for_display=True
    )
    return raw_df, cleaned_df


@st.cache_resource(show_spinner=False)
def _load_ml_artifacts():
    try:
        pipeline, metadata = load_model_bundle()
    except FileNotFoundError:
        pipeline, metadata = None, None
    eval_results = load_evaluation_results()
    shap_summary = load_shap_summary()
    return pipeline, metadata, eval_results, shap_summary


def main() -> None:
    try:
        init_db()
    except Exception as exc:
        st.sidebar.warning(f"Database init warning: {exc}")

    pipeline, metadata, eval_results, shap_summary = _load_ml_artifacts()

    # Sidebar brand & navigation
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <p class="brand-title">Churn Intelligence</p>
                <p class="brand-sub">Prediction &amp; Retention Suite</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=[
                "Executive Dashboard",
                "Exploratory Data Analysis",
                "ML Model Performance",
                "Customer Churn Prediction",
                "Retention Intelligence",
                "Batch Prediction",
                "Explainable AI (SHAP)",
            ],
            index=0,
        )

        st.markdown("---")
        with st.expander("Risk Threshold Settings", expanded=False):
            low_max = st.slider(
                "Low Risk Max Probability",
                min_value=0.10,
                max_value=0.45,
                value=float(config.DEFAULT_LOW_RISK_MAX),
                step=0.05,
            )
            high_min = st.slider(
                "High Risk Min Probability",
                min_value=0.50,
                max_value=0.90,
                value=float(config.DEFAULT_HIGH_RISK_MIN),
                step=0.05,
            )
            default_th = (
                float(metadata.get("best_optimal_threshold", 0.50))
                if metadata
                else 0.50
            )
            decision_threshold = st.slider(
                "Churn Decision Threshold",
                min_value=0.20,
                max_value=0.80,
                value=min(max(default_th, 0.20), 0.80),
                step=0.05,
            )

        # Model status card in sidebar
        st.markdown("---")
        if metadata:
            st.markdown(
                f"""
                <div style="font-size:0.78rem;color:#94A3B8;line-height:1.55;">
                    <span style="color:#10B981;font-weight:700;">● MODEL READY</span><br>
                    <b>Active:</b> {metadata.get('best_model_name', 'Unknown')}<br>
                    <b>Version:</b> v{metadata.get('model_version', config.MODEL_VERSION)}<br>
                    <b>ROC-AUC:</b> {metadata.get('best_test_metrics', {}).get('roc_auc', 'N/A')}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="font-size:0.78rem;color:#F59E0B;line-height:1.5;">
                    <b>● MODEL NOT TRAINED</b><br>
                    Run <code>python -m src.model_training</code>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Load dataset gracefully
    try:
        raw_df, cleaned_df = _load_datasets()
    except FileNotFoundError:
        st.error("IBM Telco Customer Churn dataset not found.")
        st.code(get_dataset_instructions(), language="text")
        if page == "Batch Prediction":
            render_batch_prediction_page(
                pipeline, metadata, None, low_max, high_min, decision_threshold
            )
        return
    except Exception as exc:
        st.error(f"Error loading dataset: {exc}")
        return

    # Route pages
    if page == "Executive Dashboard":
        render_overview_page(cleaned_df, model_metadata=metadata)
    elif page == "Exploratory Data Analysis":
        render_eda_page(raw_df, cleaned_df)
    elif page == "ML Model Performance":
        render_model_performance_page(eval_results, shap_summary)
    elif page == "Customer Churn Prediction":
        render_prediction_page(pipeline, metadata, low_max, high_min, decision_threshold)
    elif page == "Retention Intelligence":
        render_retention_page(cleaned_df, pipeline, low_max, high_min)
    elif page == "Batch Prediction":
        render_batch_prediction_page(
            pipeline, metadata, cleaned_df, low_max, high_min, decision_threshold
        )
    elif page == "Explainable AI (SHAP)":
        render_explainability_page(
            cleaned_df, pipeline, metadata, shap_summary, low_max, high_min, decision_threshold
        )


if __name__ == "__main__":
    main()
