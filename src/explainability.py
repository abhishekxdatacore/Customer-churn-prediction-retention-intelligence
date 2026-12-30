"""SHAP-based global and local explainability with business-friendly labels."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import config
from src.preprocessing import get_feature_names

# Map transformed feature prefixes back to human-readable business concepts
READABLE_FEATURE_MAP: dict[str, str] = {
    "SeniorCitizen": "Senior Citizen Status",
    "tenure": "Customer Tenure (Months)",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "avg_monthly_spend": "Avg Monthly Spend ($)",
    "charge_delta": "Recent Charge Change ($)",
    "total_services_count": "Total Subscribed Services",
    "protection_services_count": "Security & Support Services",
    "streaming_services_count": "Streaming Services Count",
    "has_internet": "Has Internet Service",
    "is_auto_payment": "Automatic Payment",
    "is_electronic_check": "Electronic Check Payment",
    "is_month_to_month": "Month-to-Month Contract",
    "contract_duration_months": "Contract Length (Months)",
    "has_partner_or_dependents": "Partner or Dependents",
    "high_risk_no_support": "Internet Without Security/Support",
    "tenure_x_monthly": "Tenure × Monthly Charges",
    "total_charges_missing_flag": "New Account (Blank TotalCharges)",
    "gender": "Gender",
    "Partner": "Partner",
    "Dependents": "Dependents",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
    "tenure_group": "Tenure Group",
    "payment_behaviour": "Payment Behaviour",
    "contract_category": "Contract Category",
    "charge_band": "Monthly Charge Band",
}


def humanize_feature_name(raw_name: str) -> str:
    """Convert an encoded feature name like `Contract_Month-to-month` into readable text."""
    if raw_name in READABLE_FEATURE_MAP:
        return READABLE_FEATURE_MAP[raw_name]
    for base_key in sorted(READABLE_FEATURE_MAP.keys(), key=len, reverse=True):
        prefix = f"{base_key}_"
        if raw_name.startswith(prefix):
            val = raw_name[len(prefix) :].replace("_", " ")
            return f"{READABLE_FEATURE_MAP[base_key]}: {val}"
    return raw_name.replace("_", " ").title()


def base_feature_group(raw_name: str) -> str:
    """Group one-hot encoded column back to its parent business feature name."""
    if raw_name in READABLE_FEATURE_MAP:
        return READABLE_FEATURE_MAP[raw_name]
    for base_key in sorted(READABLE_FEATURE_MAP.keys(), key=len, reverse=True):
        if raw_name.startswith(f"{base_key}_"):
            return READABLE_FEATURE_MAP[base_key]
    return raw_name


def _extract_positive_class_shap(values: Any) -> np.ndarray:
    """Normalize SHAP output across SHAP versions and binary estimator types to (n, f)."""
    if isinstance(values, shap.Explanation):
        arr = values.values
    elif isinstance(values, list):
        # Older SHAP returns [class0, class1]
        arr = values[1] if len(values) > 1 else values[0]
    else:
        arr = np.asarray(values)

    if arr.ndim == 3:
        # shape: (n_samples, n_features, n_classes)
        return arr[:, :, 1]
    return np.asarray(arr, dtype=float)


def _extract_base_value(explainer: Any, expected_value: Any) -> float:
    """Extract scalar base value for the positive (churn) class."""
    val = expected_value
    if isinstance(val, (list, np.ndarray)):
        arr = np.asarray(val).ravel()
        if len(arr) >= 2:
            return float(arr[1])
        return float(arr[0])
    return float(val)


def build_explainer(
    pipeline: Pipeline,
    X_background_transformed: np.ndarray,
) -> tuple[Any, str]:
    """Instantiate the most accurate & fast SHAP explainer for the pipeline's model."""
    estimator = pipeline.named_steps["model"]

    if isinstance(estimator, LogisticRegression):
        explainer = shap.LinearExplainer(estimator, X_background_transformed)
        return explainer, "LinearExplainer"

    if isinstance(
        estimator,
        (RandomForestClassifier, DecisionTreeClassifier, GradientBoostingClassifier),
    ):
        explainer = shap.TreeExplainer(estimator)
        return explainer, "TreeExplainer"

    # XGBoost (check by class name to avoid hard import failure edge cases)
    if estimator.__class__.__name__.startswith("XGB"):
        try:
            explainer = shap.TreeExplainer(estimator)
            return explainer, "TreeExplainer"
        except Exception:
            pass

    # Fallback: model-agnostic KernelExplainer on a compact background sample
    bg = shap.sample(X_background_transformed, min(50, len(X_background_transformed)))
    explainer = shap.KernelExplainer(lambda d: estimator.predict_proba(d)[:, 1], bg)
    return explainer, "KernelExplainer"


def compute_global_shap_summary(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    max_samples: int = 300,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, Any]:
    """Compute global SHAP importance, grouped feature impact, and beeswarm payload."""
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = get_feature_names(preprocessor)

    if len(X_sample) > max_samples:
        X_eval = X_sample.sample(n=max_samples, random_state=random_state).reset_index(drop=True)
    else:
        X_eval = X_sample.reset_index(drop=True)

    X_trans = preprocessor.transform(X_eval)
    bg_size = min(100, len(X_trans))
    rng = np.random.default_rng(random_state)
    bg_idx = rng.choice(len(X_trans), size=bg_size, replace=False)
    X_bg = X_trans[bg_idx]

    explainer, explainer_type = build_explainer(pipeline, X_bg)

    if explainer_type == "KernelExplainer":
        raw_shap = explainer.shap_values(X_trans[: min(80, len(X_trans))], nsamples=100)
        X_trans_used = X_trans[: min(80, len(X_trans))]
    else:
        raw_shap = explainer.shap_values(X_trans)
        X_trans_used = X_trans

    shap_vals = _extract_positive_class_shap(raw_shap)
    base_value = _extract_base_value(explainer, getattr(explainer, "expected_value", 0.0))

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)

    top_idx = np.argsort(mean_abs)[::-1]
    feature_importance = [
        {
            "feature": feature_names[i],
            "label": humanize_feature_name(feature_names[i]),
            "group": base_feature_group(feature_names[i]),
            "mean_abs_shap": round(float(mean_abs[i]), 5),
            "mean_shap": round(float(mean_signed[i]), 5),
        }
        for i in top_idx[:25]
    ]

    # Grouped importance (aggregates one-hot dummies back to business feature)
    grouped_totals: dict[str, float] = {}
    for i, fname in enumerate(feature_names):
        grp = base_feature_group(fname)
        grouped_totals[grp] = grouped_totals.get(grp, 0.0) + float(mean_abs[i])

    grouped_importance = [
        {"feature_group": k, "total_mean_abs_shap": round(v, 5)}
        for k, v in sorted(grouped_totals.items(), key=lambda x: x[1], reverse=True)[:15]
    ]

    # Compact summary beeswarm payload for interactive Plotly rendering
    beeswarm_records: list[dict[str, Any]] = []
    for i in top_idx[:15]:
        col_vals = X_trans_used[:, i]
        v_min, v_max = float(np.min(col_vals)), float(np.max(col_vals))
        denom = (v_max - v_min) if (v_max - v_min) > 1e-9 else 1.0
        norm_vals = (col_vals - v_min) / denom
        # Subsample points if needed to keep JSON fast
        pts = np.linspace(0, len(shap_vals) - 1, min(120, len(shap_vals))).astype(int)
        for p in pts:
            beeswarm_records.append(
                {
                    "feature": humanize_feature_name(feature_names[i]),
                    "shap_value": round(float(shap_vals[p, i]), 5),
                    "normalized_feature_value": round(float(norm_vals[p]), 4),
                    "raw_scaled_value": round(float(col_vals[p]), 4),
                }
            )

    return {
        "explainer_type": explainer_type,
        "samples_analyzed": int(len(X_trans_used)),
        "base_value": round(base_value, 5),
        "feature_importance": feature_importance,
        "grouped_importance": grouped_importance,
        "beeswarm_data": beeswarm_records,
        "note": (
            "Positive SHAP values push the predicted churn risk higher; "
            "negative SHAP values indicate factors that help retain the customer. "
            "Values are in log-odds space for Logistic Regression/XGBoost/GradientBoosting "
            "or probability space for Random Forest/Decision Tree."
        ),
    }


def explain_single_prediction(
    pipeline: Pipeline,
    customer_df: pd.DataFrame,
    background_transformed: np.ndarray | None = None,
    top_n: int = 8,
) -> dict[str, Any]:
    """Explain an individual customer's churn prediction using SHAP contributions."""
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = get_feature_names(preprocessor)
    X_trans = preprocessor.transform(customer_df)

    if background_transformed is None and config.SHAP_BACKGROUND_PATH.exists():
        background_transformed = joblib.load(config.SHAP_BACKGROUND_PATH)
    if background_transformed is None:
        background_transformed = np.zeros((1, X_trans.shape[1]))

    explainer, explainer_type = build_explainer(pipeline, background_transformed)
    if explainer_type == "KernelExplainer":
        raw_shap = explainer.shap_values(X_trans, nsamples=100)
    else:
        raw_shap = explainer.shap_values(X_trans)

    shap_row = _extract_positive_class_shap(raw_shap)[0]
    base_value = _extract_base_value(explainer, getattr(explainer, "expected_value", 0.0))

    # Build contribution list (filter out inactive zero-valued one-hot features if tiny)
    contributions: list[dict[str, Any]] = []
    for i, fname in enumerate(feature_names):
        sv = float(shap_row[i])
        contributions.append(
            {
                "feature": fname,
                "label": humanize_feature_name(fname),
                "group": base_feature_group(fname),
                "shap_value": round(sv, 5),
                "abs_shap": abs(sv),
                "direction": "Increases Churn Risk" if sv > 0 else "Reduces Churn Risk",
            }
        )

    contributions.sort(key=lambda x: x["abs_shap"], reverse=True)
    top_risk = [c for c in contributions if c["shap_value"] > 0][:top_n]
    top_protect = [c for c in contributions if c["shap_value"] < 0][:top_n]
    top_overall = contributions[:top_n]

    # Plain-English narrative for business stakeholders
    risk_phrases = [c["label"] for c in top_risk[:3]]
    protect_phrases = [c["label"] for c in top_protect[:3]]
    narrative_parts = []
    if risk_phrases:
        narrative_parts.append(
            f"Primary factors **increasing** churn risk: {', '.join(risk_phrases)}."
        )
    if protect_phrases:
        narrative_parts.append(
            f"Primary factors **helping retain** this customer: {', '.join(protect_phrases)}."
        )

    return {
        "explainer_type": explainer_type,
        "base_value": round(base_value, 5),
        "top_contributions": top_overall,
        "risk_drivers": top_risk,
        "retention_drivers": top_protect,
        "narrative": " ".join(narrative_parts),
    }


def save_shap_summary(summary: dict[str, Any], path=config.SHAP_SUMMARY_PATH) -> None:
    """Persist computed global SHAP summary JSON to reports directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def load_shap_summary(path=config.SHAP_SUMMARY_PATH) -> dict[str, Any] | None:
    """Load persisted global SHAP summary JSON if available."""
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
