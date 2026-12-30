"""Unit tests for data loading, schema validation, and data quality reporting."""

from __future__ import annotations

import io
import pandas as pd
import pytest

import config
from src.data_loader import (
    generate_data_quality_report,
    load_raw_dataset,
    validate_dataset,
)


def test_load_real_telco_dataset():
    df = load_raw_dataset()
    assert len(df) >= 7000
    assert df.shape[1] == 21
    assert config.ID_COLUMN in df.columns
    assert config.TARGET_COLUMN in df.columns


def test_validate_real_telco_dataset_passes_with_blank_warning():
    df = load_raw_dataset()
    result = validate_dataset(df, require_target=True, require_id=True)
    assert result["is_valid"] is True
    assert result["errors"] == []
    # IBM Telco CSV has 11 blank TotalCharges values
    assert result["coercion_issues"].get("TotalCharges", 0) == 11


def test_validate_missing_columns_fails():
    df = pd.DataFrame({"gender": ["Female"], "tenure": [12]})
    result = validate_dataset(df, require_target=False)
    assert result["is_valid"] is False
    assert len(result["missing_columns"]) > 0
    assert any("Missing required columns" in e for e in result["errors"])


def test_validate_negative_monthly_charges_fails():
    df = load_raw_dataset().head(5).copy()
    df.loc[df.index[0], "MonthlyCharges"] = -25.0
    result = validate_dataset(df, require_target=True)
    assert result["is_valid"] is False
    assert any("negative value" in e for e in result["errors"])


def test_validate_invalid_senior_citizen_fails():
    df = load_raw_dataset().head(5).copy()
    df.loc[df.index[0], "SeniorCitizen"] = 5
    result = validate_dataset(df, require_target=True)
    assert result["is_valid"] is False
    assert any("SeniorCitizen" in e for e in result["errors"])


def test_load_empty_csv_raises():
    empty_buf = io.StringIO("customerID,Churn\n")
    with pytest.raises(ValueError, match="empty"):
        load_raw_dataset(empty_buf)


def test_load_nonexistent_path_raises():
    with pytest.raises(FileNotFoundError):
        load_raw_dataset("data/raw/definitely_does_not_exist.csv")


def test_data_quality_report_structure():
    df = load_raw_dataset()
    report = generate_data_quality_report(df)
    assert report["row_count"] == len(df)
    assert report["column_count"] == 21
    assert 0 < report["completeness_pct"] <= 100
    assert report["churn_summary"]["churned_count"] > 0
    assert len(report["column_profiles"]) == 21
    assert len(report["numeric_stats"]) == len(config.NUMERIC_COLUMNS)
