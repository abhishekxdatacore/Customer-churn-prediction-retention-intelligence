"""Unit tests for prediction, retention engine, model loading, and SQLite DB operations."""

from __future__ import annotations

import pytest

import config
from database.db import (
    get_database_stats,
    get_recent_predictions,
    init_db,
    log_batch_predictions,
    log_prediction,
)
from src.data_loader import load_raw_dataset
from src.prediction import (
    classify_risk_tier,
    load_model_bundle,
    predict_batch,
    predict_single_customer,
)
from src.retention import generate_retention_recommendations

SAMPLE_HIGH_RISK = {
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
    "MonthlyCharges": 102.5,
    "TotalCharges": 205.0,
}


def test_classify_risk_tier_and_validation():
    assert classify_risk_tier(0.10, 0.35, 0.65) == "Low Risk"
    assert classify_risk_tier(0.50, 0.35, 0.65) == "Medium Risk"
    assert classify_risk_tier(0.80, 0.35, 0.65) == "High Risk"

    with pytest.raises(ValueError):
        classify_risk_tier(0.5, low_max=0.7, high_min=0.5)


def test_retention_recommendations_prioritized():
    recs = generate_retention_recommendations(
        SAMPLE_HIGH_RISK, churn_probability=0.82, risk_tier="High Risk"
    )
    assert len(recs) >= 4
    categories = {r["category"] for r in recs}
    assert "Contract Strategy" in categories
    assert "Onboarding Care" in categories
    assert recs[0]["priority"] == "Critical"


@pytest.mark.skipif(
    not config.MODEL_ARTIFACT_PATH.exists(),
    reason="Trained model artifact not yet generated.",
)
def test_model_bundle_and_single_prediction():
    pipeline, metadata = load_model_bundle()
    assert pipeline is not None
    assert "best_model_name" in metadata

    result = predict_single_customer(
        SAMPLE_HIGH_RISK, pipeline=pipeline, metadata=metadata, include_shap=True
    )
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["risk_tier"] in ("Low Risk", "Medium Risk", "High Risk")
    assert len(result["recommendations"]) >= 1
    assert result["shap_explanation"] is not None
    assert len(result["shap_explanation"]["top_contributions"]) > 0


@pytest.mark.skipif(
    not config.MODEL_ARTIFACT_PATH.exists(),
    reason="Trained model artifact not yet generated.",
)
def test_batch_prediction_valid_and_invalid():
    df = load_raw_dataset().head(15).drop(columns=["Churn"])
    scored, summary = predict_batch(df)
    assert len(scored) == 15
    assert "churn_probability" in scored.columns
    assert "risk_tier" in scored.columns
    assert "primary_recommendation" in scored.columns
    assert summary["total_customers"] == 15
    assert (
        summary["high_risk_count"]
        + summary["medium_risk_count"]
        + summary["low_risk_count"]
        == 15
    )

    with pytest.raises(ValueError, match="validation failed"):
        predict_batch(df.drop(columns=["Contract"]))


def test_sqlite_database_roundtrip(tmp_path):
    db_file = tmp_path / "test_churn.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    init_db(db_url)

    fake_result = {
        "churn_probability": 0.78,
        "predicted_label": "Likely to Churn",
        "risk_tier": "High Risk",
        "decision_threshold": 0.50,
        "model_name": "TestModel",
        "model_version": "1.0.0",
        "shap_explanation": {"risk_drivers": [{"label": "Month-to-Month Contract"}]},
        "recommendations": [{"action": "Offer 1-year contract discount."}],
    }
    rec_id = log_prediction(
        customer_id="UNIT-001",
        prediction_result=fake_result,
        input_snapshot=SAMPLE_HIGH_RISK,
        mode="individual",
        db_url=db_url,
    )
    assert rec_id >= 1

    # Batch logging
    import pandas as pd

    batch_df = pd.DataFrame(
        [
            {
                "customerID": "UNIT-B1",
                "churn_probability": 0.22,
                "predicted_churn": "No",
                "risk_tier": "Low Risk",
                "primary_recommendation": "Monitor.",
            }
        ]
    )
    count = log_batch_predictions(batch_df, "TestModel", "1.0.0", db_url=db_url)
    assert count == 1

    stats = get_database_stats(db_url)
    assert stats["predictions"] == 2

    recent = get_recent_predictions(limit=10, db_url=db_url)
    assert len(recent) == 2
    assert set(recent["Customer ID"].tolist()) == {"UNIT-001", "UNIT-B1"}
