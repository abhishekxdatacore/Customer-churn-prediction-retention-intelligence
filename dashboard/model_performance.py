"""PAGE 3: Machine Learning Model Performance & Diagnostics."""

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
    render_section_title,
)


def render_model_performance_page(
    eval_results: dict[str, Any] | None,
    shap_summary: dict[str, Any] | None = None,
) -> None:
    """Render model comparison, ROC/PR/calibration curves, confusion matrices, and slice analysis."""
    render_page_header(
        "Machine Learning Performance & Evaluation",
        "Stratified cross-validation, hold-out test metrics, curve diagnostics, threshold trade-offs, and slice analysis.",
    )

    if not eval_results:
        st.error(
            "Model evaluation results not found. Train the models first by running:\n\n"
            "`python -m src.model_training`"
        )
        return

    meta = eval_results["metadata"]
    best_name = meta["best_model_name"]
    models = eval_results["models"]
    baseline = eval_results.get("baseline")
    best_res = models[best_name]
    best_m = best_res["test_metrics"]

    # Highlight KPIs for selected best model
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Selected Model", best_name, f"v{meta['model_version']} | {meta['cv_folds']}-fold CV", "blue")
    with c2:
        ci_roc = best_res.get("bootstrap_ci_95", {}).get("roc_auc", {})
        ci_txt = f"95% CI [{ci_roc['lower']:.3f}, {ci_roc['upper']:.3f}]" if ci_roc else "Hold-out test"
        render_kpi_card("ROC-AUC", f"{best_m['roc_auc']:.4f}", ci_txt, "cyan")
    with c3:
        ci_pr = best_res.get("bootstrap_ci_95", {}).get("pr_auc", {})
        pr_txt = f"95% CI [{ci_pr['lower']:.3f}, {ci_pr['upper']:.3f}]" if ci_pr else "Precision-Recall"
        render_kpi_card("PR-AUC", f"{best_m['pr_auc']:.4f}", pr_txt, "green")
    with c4:
        render_kpi_card("Recall (Churn)", f"{best_m['recall']:.4f}", "At threshold 0.50", "amber")
    with c5:
        render_kpi_card("Precision (Churn)", f"{best_m['precision']:.4f}", f"F1: {best_m['f1']:.4f}", "indigo")
    with c6:
        render_kpi_card("Accuracy", f"{best_m['accuracy']:.4f}", f"Brier: {best_m['brier_score']:.4f}", "blue")

    render_insight(
        f"<b>Model Selection Rationale:</b> {meta.get('selection_criterion', '')}. "
        f"Accuracy alone is misleading on imbalanced churn data ({meta['positive_class_rate_test']*100:.1f}% positive class), "
        f"where even the naive majority baseline achieves {baseline['test_metrics']['accuracy']*100:.1f}% accuracy with <b>0.0% churn recall</b>."
    )

    # Model Comparison Table
    render_section_title("Cross-Validation & Hold-Out Test Comparison")
    rows = []
    if baseline:
        bm = baseline["test_metrics"]
        bc = baseline["cv_metrics"]
        rows.append(
            {
                "Model": baseline["name"],
                "CV ROC-AUC": bc["roc_auc"],
                "CV PR-AUC": bc["pr_auc"],
                "CV F1": bc["f1"],
                "Test Accuracy": bm["accuracy"],
                "Test Precision": bm["precision"],
                "Test Recall": bm["recall"],
                "Test F1": bm["f1"],
                "Test ROC-AUC": bm["roc_auc"],
                "Test PR-AUC": bm["pr_auc"],
                "Brier Score": bm["brier_score"],
                "Train Time (s)": baseline["train_time_sec"],
            }
        )
    for name, res in models.items():
        cm = res["cv_metrics"]
        tm = res["test_metrics"]
        label = f"★ {name}" if name == best_name else name
        rows.append(
            {
                "Model": label,
                "CV ROC-AUC": cm["roc_auc"],
                "CV PR-AUC": cm["pr_auc"],
                "CV F1": cm["f1"],
                "Test Accuracy": tm["accuracy"],
                "Test Precision": tm["precision"],
                "Test Recall": tm["recall"],
                "Test F1": tm["f1"],
                "Test ROC-AUC": tm["roc_auc"],
                "Test PR-AUC": tm["pr_auc"],
                "Brier Score": tm["brier_score"],
                "Train Time (s)": res["train_time_sec"],
            }
        )
    comp_df = pd.DataFrame(rows)
    st.dataframe(
        comp_df.style.format(
            {
                "CV ROC-AUC": "{:.4f}",
                "CV PR-AUC": "{:.4f}",
                "CV F1": "{:.4f}",
                "Test Accuracy": "{:.4f}",
                "Test Precision": "{:.4f}",
                "Test Recall": "{:.4f}",
                "Test F1": "{:.4f}",
                "Test ROC-AUC": "{:.4f}",
                "Test PR-AUC": "{:.4f}",
                "Brier Score": "{:.4f}",
                "Train Time (s)": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    tabs = st.tabs(
        [
            "Metrics Comparison",
            "ROC & PR Curves",
            "Confusion Matrix & Report",
            "Threshold Trade-Off",
            "Slice Analysis & Metadata",
        ]
    )

    # Tab 1: Grouped Bar Chart
    with tabs[0]:
        melt_df = comp_df[comp_df["Model"] != "Naive Baseline (Majority)"].melt(
            id_vars="Model",
            value_vars=["Test ROC-AUC", "Test PR-AUC", "Test F1", "Test Recall", "Test Precision"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(
            melt_df,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            color_discrete_sequence=config.PLOTLY_COLORWAY,
        )
        fig_bar.update_yaxes(range=[0, 1.05], title="Score")
        st.plotly_chart(
            apply_plotly_theme(fig_bar, height=390, title="Hold-Out Test Metrics Across Trained Classifiers"),
            width="stretch",
        )

        # Global Feature Importance preview if SHAP available
        if shap_summary and shap_summary.get("grouped_importance"):
            grp_df = pd.DataFrame(shap_summary["grouped_importance"]).head(12).iloc[::-1]
            fig_imp = px.bar(
                grp_df,
                x="total_mean_abs_shap",
                y="feature_group",
                orientation="h",
                color="total_mean_abs_shap",
                color_continuous_scale=["#1D4ED8", "#06B6D4"],
            )
            fig_imp.update_layout(coloraxis_showscale=False)
            fig_imp.update_xaxes(title="Mean |SHAP Value| (Aggregated)")
            fig_imp.update_yaxes(title="")
            st.plotly_chart(
                apply_plotly_theme(fig_imp, height=360, title=f"Top Churn Drivers — {best_name} (SHAP)"),
                width="stretch",
            )

    # Tab 2: ROC, PR, Calibration Curves
    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Chance (0.500)",
                    line=dict(dash="dash", color="#64748B", width=1.5),
                )
            )
            for idx, (name, res) in enumerate(models.items()):
                roc = res["curves"]["roc"]
                auc = res["test_metrics"]["roc_auc"]
                fig_roc.add_trace(
                    go.Scatter(
                        x=roc["fpr"],
                        y=roc["tpr"],
                        mode="lines",
                        name=f"{name} ({auc:.3f})",
                        line=dict(width=3 if name == best_name else 1.8, color=config.PLOTLY_COLORWAY[idx % len(config.PLOTLY_COLORWAY)]),
                    )
                )
            fig_roc.update_xaxes(title="False Positive Rate")
            fig_roc.update_yaxes(title="True Positive Rate (Recall)")
            st.plotly_chart(
                apply_plotly_theme(fig_roc, height=390, title="ROC Curves (Hold-Out Test Set)"),
                width="stretch",
            )

        with c2:
            fig_pr = go.Figure()
            pos_rate = meta["positive_class_rate_test"]
            fig_pr.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[pos_rate, pos_rate],
                    mode="lines",
                    name=f"No-Skill Baseline ({pos_rate:.3f})",
                    line=dict(dash="dash", color="#64748B", width=1.5),
                )
            )
            for idx, (name, res) in enumerate(models.items()):
                pr = res["curves"]["pr"]
                ap = res["test_metrics"]["pr_auc"]
                fig_pr.add_trace(
                    go.Scatter(
                        x=pr["recall"],
                        y=pr["precision"],
                        mode="lines",
                        name=f"{name} ({ap:.3f})",
                        line=dict(width=3 if name == best_name else 1.8, color=config.PLOTLY_COLORWAY[idx % len(config.PLOTLY_COLORWAY)]),
                    )
                )
            fig_pr.update_xaxes(title="Recall")
            fig_pr.update_yaxes(title="Precision")
            st.plotly_chart(
                apply_plotly_theme(fig_pr, height=390, title="Precision-Recall Curves (Hold-Out Test Set)"),
                width="stretch",
            )

        # Calibration curve
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect Calibration",
                line=dict(dash="dash", color="#64748B"),
            )
        )
        for idx, (name, res) in enumerate(models.items()):
            cal = res["curves"]["calibration"]
            fig_cal.add_trace(
                go.Scatter(
                    x=cal["mean_predicted_prob"],
                    y=cal["fraction_of_positives"],
                    mode="lines+markers",
                    name=f"{name} (Brier={res['test_metrics']['brier_score']:.3f})",
                    line=dict(width=2.5 if name == best_name else 1.5, color=config.PLOTLY_COLORWAY[idx % len(config.PLOTLY_COLORWAY)]),
                )
            )
        fig_cal.update_xaxes(title="Mean Predicted Churn Probability")
        fig_cal.update_yaxes(title="Observed Churn Fraction")
        st.plotly_chart(
            apply_plotly_theme(fig_cal, height=340, title="Probability Calibration Curve"),
            width="stretch",
        )

    # Tab 3: Confusion Matrix & Classification Report
    with tabs[2]:
        selected_model = st.selectbox(
            "Inspect Model Diagnostics",
            options=list(models.keys()),
            index=list(models.keys()).index(best_name),
        )
        sel_res = models[selected_model]
        sel_mode = st.radio(
            "Decision Threshold",
            options=["Default (0.50)", f"Optimal F1 ({sel_res['optimal_threshold']:.2f})"],
            horizontal=True,
        )
        metrics_obj = (
            sel_res["test_metrics"]
            if sel_mode.startswith("Default")
            else sel_res["test_metrics_optimal"]
        )
        cm = metrics_obj["confusion_matrix"]
        z = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        labels = [
            [f"TN: {cm['tn']:,}", f"FP: {cm['fp']:,}"],
            [f"FN: {cm['fn']:,}", f"TP: {cm['tp']:,}"],
        ]

        col_cm, col_rep = st.columns([1.0, 1.25])
        with col_cm:
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=z,
                    x=["Predicted Retain (0)", "Predicted Churn (1)"],
                    y=["Actual Retain (0)", "Actual Churn (1)"],
                    text=labels,
                    texttemplate="<b>%{text}</b>",
                    textfont=dict(size=15),
                    colorscale=[[0, "#0F2942"], [0.5, "#1D4ED8"], [1, "#06B6D4"]],
                    showscale=False,
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            st.plotly_chart(
                apply_plotly_theme(
                    fig_cm,
                    height=330,
                    title=f"Confusion Matrix — {selected_model} (th={metrics_obj['threshold']})",
                ),
                width="stretch",
            )

        with col_rep:
            rep_dict = metrics_obj["classification_report"]
            rep_rows = []
            for key in ("Retained (0)", "Churned (1)", "macro avg", "weighted avg"):
                if key in rep_dict:
                    entry = rep_dict[key]
                    rep_rows.append(
                        {
                            "Class / Avg": key,
                            "Precision": round(entry["precision"], 4),
                            "Recall": round(entry["recall"], 4),
                            "F1-Score": round(entry["f1-score"], 4),
                            "Support": int(entry["support"]),
                        }
                    )
            st.markdown(f"**Classification Report — {selected_model}**")
            st.dataframe(pd.DataFrame(rep_rows), width="stretch", hide_index=True)
            render_insight(
                f"At threshold <b>{metrics_obj['threshold']:.2f}</b>: caught <b>{cm['tp']:,}</b> true churners "
                f"(Recall: <b>{metrics_obj['recall']*100:.1f}%</b>), missed <b>{cm['fn']:,}</b> (FN), "
                f"and triggered <b>{cm['fp']:,}</b> unnecessary retention contacts (FP)."
            )

    # Tab 4: Threshold Trade-off
    with tabs[3]:
        th_df = pd.DataFrame(best_res["threshold_analysis"])
        fig_th = go.Figure()
        fig_th.add_trace(go.Scatter(x=th_df["threshold"], y=th_df["precision"], mode="lines+markers", name="Precision", line=dict(color=config.THEME["accent_primary"], width=2.5)))
        fig_th.add_trace(go.Scatter(x=th_df["threshold"], y=th_df["recall"], mode="lines+markers", name="Recall", line=dict(color=config.THEME["danger"], width=2.5)))
        fig_th.add_trace(go.Scatter(x=th_df["threshold"], y=th_df["f1"], mode="lines+markers", name="F1-Score", line=dict(color=config.THEME["success"], width=2.5)))
        fig_th.add_vline(
            x=best_res["optimal_threshold"],
            line_dash="dash",
            line_color=config.THEME["warning"],
            annotation_text=f"Best F1 ({best_res['optimal_threshold']:.2f})",
        )
        fig_th.update_xaxes(title="Probability Classification Threshold")
        fig_th.update_yaxes(title="Score", range=[0, 1.05])
        st.plotly_chart(
            apply_plotly_theme(fig_th, height=370, title=f"Precision / Recall / F1 Trade-Off — {best_name}"),
            width="stretch",
        )
        st.dataframe(th_df, width="stretch", hide_index=True)

    # Tab 5: Slice Analysis & Metadata
    with tabs[4]:
        slice_rows = eval_results.get("best_model_slice_analysis", [])
        if slice_rows:
            render_section_title(f"Slice-Based Error Analysis ({best_name})")
            slice_df = pd.DataFrame(slice_rows)
            st.dataframe(slice_df, width="stretch", hide_index=True)

        render_section_title("Best Model Registry Metadata & Hyperparameters")
        m1, m2 = st.columns(2)
        with m1:
            st.json(
                {
                    "best_model_name": meta["best_model_name"],
                    "model_version": meta["model_version"],
                    "trained_at_utc": meta["trained_at_utc"],
                    "training_duration_sec": meta["training_duration_sec"],
                    "train_records": meta["train_records"],
                    "test_records": meta["test_records"],
                    "artifact_size_kb": meta.get("artifact_size_kb"),
                }
            )
        with m2:
            st.json({"best_hyperparameters": meta["best_params"]})
