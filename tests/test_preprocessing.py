"""Unit tests for preprocessing, feature engineering, outlier analysis, and splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
from src.data_loader import load_raw_dataset
from src.feature_engineering import (
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    TelcoFeatureEngineer,
)
from src.preprocessing import (
    analyze_outliers_iqr,
    build_preprocessor,
    clean_raw_dataframe,
    encode_target,
    get_feature_names,
    sanitize_single_record,
    split_train_test,
)


def test_encode_target_valid_and_invalid():
    s = pd.Series(["Yes", "No", "Yes", "1", "0"])
    encoded = encode_target(s)
    assert encoded.tolist() == [1, 0, 1, 1, 0]
    with pytest.raises(ValueError):
        encode_target(pd.Series(["Yes", "Maybe"]))


def test_clean_raw_removes_duplicates_and_coerces_total_charges():
    raw = load_raw_dataset().head(20).copy()
    # Add exact duplicate row and a blank TotalCharges
    dup_df = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    dup_df.loc[dup_df.index[1], "TotalCharges"] = " "

    cleaned, summary = clean_raw_dataframe(
        dup_df, drop_duplicates=True, impute_total_charges_for_display=False
    )
    assert summary["duplicates_removed"] == 1
    assert len(cleaned) == 20
    assert pd.isna(cleaned.loc[1, "TotalCharges"])
    assert "Churn_binary" in cleaned.columns


def test_feature_engineer_creates_all_features_and_handles_zero_tenure():
    raw = load_raw_dataset().head(30).copy()
    raw.loc[raw.index[0], "tenure"] = 0
    raw.loc[raw.index[0], "TotalCharges"] = " "

    fe = TelcoFeatureEngineer()
    fe.fit(raw[config.REQUIRED_INPUT_COLUMNS])
    out = fe.transform(raw[config.REQUIRED_INPUT_COLUMNS])

    for col in ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES:
        assert col in out.columns, f"Missing engineered column: {col}"

    # No divide-by-zero infinities
    assert not np.isinf(out["avg_monthly_spend"].to_numpy()).any()
    assert out.loc[raw.index[0], "total_charges_missing_flag"] == 1
    assert out.loc[raw.index[0], "tenure_group"] == "0-12m"


def test_preprocessor_no_leakage_and_handles_unseen_categories():
    raw = load_raw_dataset()
    cleaned, _ = clean_raw_dataframe(raw, drop_duplicates=True, impute_total_charges_for_display=False)
    X_train, X_test, y_train, y_test = split_train_test(cleaned)

    # Verify stratification preserved churn rate within 0.5%
    assert abs(y_train.mean() - y_test.mean()) < 0.005

    prep = build_preprocessor(scale_numeric=True)
    X_tr = prep.fit_transform(X_train)
    X_te = prep.transform(X_test)
    names = get_feature_names(prep)

    assert X_tr.shape[1] == X_te.shape[1] == len(names)
    assert not np.isnan(X_tr).any()
    assert not np.isnan(X_te).any()

    # Unseen category in inference row should not crash
    weird = X_test.iloc[[0]].copy()
    weird["PaymentMethod"] = "CryptoWallet (new)"
    X_weird = prep.transform(weird)
    assert X_weird.shape[1] == X_tr.shape[1]
    assert not np.isnan(X_weird).any()


def test_outlier_analysis_returns_expected_features():
    raw = load_raw_dataset()
    cleaned, _ = clean_raw_dataframe(raw, impute_total_charges_for_display=True)
    out_df = analyze_outliers_iqr(cleaned)
    assert set(out_df["Feature"].tolist()) == {"tenure", "MonthlyCharges", "TotalCharges"}


def test_sanitize_single_record_rejects_bad_input():
    valid = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 55.0,
        "TotalCharges": 660.0,
    }
    df = sanitize_single_record(valid)
    assert df.shape == (1, 19)

    bad = dict(valid)
    bad["MonthlyCharges"] = -10
    with pytest.raises(ValueError, match="negative"):
        sanitize_single_record(bad)

    missing = dict(valid)
    del missing["Contract"]
    with pytest.raises(ValueError, match="Missing required"):
        sanitize_single_record(missing)
