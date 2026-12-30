"""Inference engine for single-customer and batch churn predictions."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import config
from src.data_loader import validate_dataset
from src.explainability import explain_single_prediction
from src.preprocessing import clean_raw_dataframe, sanitize_single_record
from src.retention import generate_retention_recommendations, summarize_primary_action


def classify_risk_tier(
    probability: float,
    low_max: float = config.DEFAULT_LOW_RISK_MAX,
    high_min: float = config.DEFAULT_HIGH_RISK_MIN,
) -> str:
    """Assign High / Medium / Low risk tier from churn probability and thresholds."""
    if not (0.0 <= low_max < high_min <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0 <= low_max ({low_max}) < high_min ({high_min}) <= 1."
        )
    if probability >= high_min:
        return "High Risk"
    if probability >= low_max:
        return "Medium Risk"
    return "Low Risk"


def load_model_bundle() -> tuple[Pipeline, dict[str, Any]]:
    """Load the persisted best model pipeline and its JSON metadata."""
    if not config.MODEL_ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {config.MODEL_ARTIFACT_PATH}. "
            "Run `python -m src.model_training` first to train and save the model."
        )
    pipeline: Pipeline = joblib.load(config.MODEL_ARTIFACT_PATH)
    metadata: dict[str, Any] = {}
    if config.MODEL_METADATA_PATH.exists():
        with open(config.MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return pipeline, metadata


def load_evaluation_results() -> dict[str, Any] | None:
    """Load saved evaluation results JSON if available."""
    if not config.EVALUATION_RESULTS_PATH.exists():
        return None
    with open(config.EVALUATION_RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_single_customer(
    customer_data: dict[str, Any],
    pipeline: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
    low_max: float = config.DEFAULT_LOW_RISK_MAX,
    high_min: float = config.DEFAULT_HIGH_RISK_MIN,
    decision_threshold: float = 0.50,
    include_shap: bool = True,
) -> dict[str, Any]:
    """Predict churn probability, classification, risk tier, SHAP explanation, and actions."""
    if pipeline is None or metadata is None:
        pipeline, metadata = load_model_bundle()

    customer_df = sanitize_single_record(customer_data)
    prob = float(pipeline.predict_proba(customer_df)[0, 1])
    prob = float(np.clip(prob, 0.0, 1.0))

    predicted_churn = bool(prob >= decision_threshold)
    risk_tier = classify_risk_tier(prob, low_max=low_max, high_min=high_min)

    shap_exp = None
    if include_shap:
        try:
            shap_exp = explain_single_prediction(pipeline, customer_df, top_n=8)
        except Exception as exc:
            shap_exp = {
                "explainer_type": "unavailable",
                "base_value": 0.0,
                "top_contributions": [],
                "risk_drivers": [],
                "retention_drivers": [],
                "narrative": f"SHAP explanation could not be generated: {exc}",
            }

    recommendations = generate_retention_recommendations(
        customer_data, prob, risk_tier, shap_explanation=shap_exp
    )

    return {
        "churn_probability": round(prob, 4),
        "churn_probability_pct": round(prob * 100, 2),
        "predicted_label": "Likely to Churn" if predicted_churn else "Likely to Retain",
        "predicted_class": int(predicted_churn),
        "decision_threshold": round(float(decision_threshold), 2),
        "risk_tier": risk_tier,
        "risk_thresholds": {"low_max": low_max, "high_min": high_min},
        "model_name": metadata.get("best_model_name", "Unknown"),
        "model_version": metadata.get("model_version", config.MODEL_VERSION),
        "shap_explanation": shap_exp,
        "recommendations": recommendations,
    }


def predict_batch(
    df: pd.DataFrame,
    pipeline: Pipeline | None = None,
    metadata: dict[str, Any] | None = None,
    low_max: float = config.DEFAULT_LOW_RISK_MAX,
    high_min: float = config.DEFAULT_HIGH_RISK_MIN,
    decision_threshold: float = 0.50,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and score a batch customer DataFrame with probabilities & retention actions."""
    validation = validate_dataset(df, require_target=False, require_id=False)
    if not validation["is_valid"]:
        raise ValueError(f"Batch input validation failed: {validation['errors']}")

    if pipeline is None or metadata is None:
        pipeline, metadata = load_model_bundle()

    cleaned_df, clean_summary = clean_raw_dataframe(
        df, drop_duplicates=False, impute_total_charges_for_display=False
    )

    X_input = cleaned_df[config.REQUIRED_INPUT_COLUMNS]
    probs = np.clip(pipeline.predict_proba(X_input)[:, 1], 0.0, 1.0)

    result_df = df.copy().reset_index(drop=True)
    if config.ID_COLUMN not in result_df.columns:
        result_df.insert(0, config.ID_COLUMN, [f"BATCH-{i+1:05d}" for i in range(len(result_df))])

    result_df["churn_probability"] = np.round(probs, 4)
    result_df["churn_probability_pct"] = np.round(probs * 100, 2)
    result_df["predicted_churn"] = np.where(probs >= decision_threshold, "Yes", "No")
    result_df["risk_tier"] = [
        classify_risk_tier(float(p), low_max=low_max, high_min=high_min) for p in probs
    ]

    # Add concise risk drivers & top retention recommendation
    monthly_vals = pd.to_numeric(result_df["MonthlyCharges"], errors="coerce").fillna(0.0)
    result_df["monthly_rev_at_risk"] = np.round(monthly_vals * probs, 2)
    result_df["primary_recommendation"] = [
        summarize_primary_action(row, float(row["churn_probability"]), str(row["risk_tier"]))
        for _, row in result_df.iterrows()
    ]

    # Summary statistics
    tier_counts = result_df["risk_tier"].value_counts().to_dict()
    batch_summary = {
        "total_customers": int(len(result_df)),
        "predicted_churn_count": int((result_df["predicted_churn"] == "Yes").sum()),
        "predicted_churn_rate_pct": round(
            float((result_df["predicted_churn"] == "Yes").mean() * 100), 2
        ),
        "avg_churn_probability_pct": round(float(probs.mean() * 100), 2),
        "high_risk_count": int(tier_counts.get("High Risk", 0)),
        "medium_risk_count": int(tier_counts.get("Medium Risk", 0)),
        "low_risk_count": int(tier_counts.get("Low Risk", 0)),
        "total_monthly_rev_at_risk": round(float(result_df["monthly_rev_at_risk"].sum()), 2),
        "model_name": metadata.get("best_model_name", "Unknown"),
        "model_version": metadata.get("model_version", config.MODEL_VERSION),
        "cleaning_summary": clean_summary,
        "warnings": validation["warnings"],
    }
    return result_df, batch_summary
