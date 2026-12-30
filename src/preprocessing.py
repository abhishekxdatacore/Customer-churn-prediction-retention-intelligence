"""Preprocessing, data cleaning, outlier analysis, and stratified splitting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.feature_engineering import (
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    TelcoFeatureEngineer,
)


def encode_target(series: pd.Series) -> pd.Series:
    """Encode binary churn target (`Yes`/`No` or `1`/`0`) to integer {0, 1}."""
    mapping = {
        "Yes": 1,
        "yes": 1,
        "1": 1,
        "True": 1,
        "true": 1,
        "No": 0,
        "no": 0,
        "0": 0,
        "False": 0,
        "false": 0,
    }
    encoded = series.astype(str).str.strip().map(mapping)
    if encoded.isna().any():
        bad_vals = series[encoded.isna()].unique().tolist()
        raise ValueError(f"Unable to encode target values: {bad_vals}")
    return encoded.astype(int)


def clean_raw_dataframe(
    df: pd.DataFrame,
    drop_duplicates: bool = True,
    impute_total_charges_for_display: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw Telco CSV dataframe without fitting ML statistics (no leakage).

    Parameters
    ----------
    df:
        Raw loaded DataFrame.
    drop_duplicates:
        Remove exact duplicate rows if present.
    impute_total_charges_for_display:
        If True (e.g. for EDA/processed CSV export), fills missing `TotalCharges`
        with `tenure * MonthlyCharges` (0 when tenure is 0). For model training,
        leave False so the `Pipeline` imputer handles missing values inside CV folds.
    """
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    rows_before = len(cleaned)
    dups_removed = 0
    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
        dups_removed = rows_before - len(cleaned)

    # Strip whitespace in string/object columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].apply(
            lambda v: v.strip() if isinstance(v, str) else v
        )

    # Coerce numeric columns cleanly
    coerced_missing: dict[str, int] = {}
    for col in config.NUMERIC_COLUMNS:
        if col in cleaned.columns:
            before_na = int(cleaned[col].isna().sum())
            cleaned[col] = pd.to_numeric(
                cleaned[col].replace("", np.nan),
                errors="coerce",
            )
            after_na = int(cleaned[col].isna().sum())
            coerced_missing[col] = after_na - before_na

    if "tenure" in cleaned.columns:
        cleaned["tenure"] = cleaned["tenure"].astype("float64")
    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].fillna(0).astype(int)

    # If target exists, drop rows with missing target (cannot train on unlabeled rows)
    missing_target_removed = 0
    if config.TARGET_COLUMN in cleaned.columns:
        mask_valid_target = cleaned[config.TARGET_COLUMN].notna() & (
            cleaned[config.TARGET_COLUMN].astype(str).str.strip() != ""
        )
        missing_target_removed = int((~mask_valid_target).sum())
        cleaned = cleaned.loc[mask_valid_target].reset_index(drop=True)
        cleaned["Churn_binary"] = encode_target(cleaned[config.TARGET_COLUMN])

    if impute_total_charges_for_display and "TotalCharges" in cleaned.columns:
        tc_null = cleaned["TotalCharges"].isna()
        if tc_null.any() and "tenure" in cleaned.columns and "MonthlyCharges" in cleaned.columns:
            cleaned.loc[tc_null, "TotalCharges"] = (
                cleaned.loc[tc_null, "tenure"].fillna(0)
                * cleaned.loc[tc_null, "MonthlyCharges"].fillna(0)
            )

    summary = {
        "rows_before": int(rows_before),
        "rows_after": int(len(cleaned)),
        "duplicates_removed": int(dups_removed),
        "missing_target_removed": int(missing_target_removed),
        "newly_coerced_missing": coerced_missing,
    }
    return cleaned, summary


def analyze_outliers_iqr(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Detect numerical outliers using the interquartile range (IQR) rule."""
    cols = columns or ["tenure", "MonthlyCharges", "TotalCharges"]
    rows: list[dict[str, Any]] = []
    for col in cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        low_count = int((series < lower).sum())
        high_count = int((series > upper).sum())
        total_out = low_count + high_count
        rows.append(
            {
                "Feature": col,
                "Q1": round(q1, 2),
                "Median": round(float(series.median()), 2),
                "Q3": round(q3, 2),
                "IQR": round(iqr, 2),
                "Lower Bound": round(lower, 2),
                "Upper Bound": round(upper, 2),
                "Low Outliers": low_count,
                "High Outliers": high_count,
                "Total Outliers": total_out,
                "Outlier %": round((total_out / len(series)) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Build the full scikit-learn feature-engineering + ColumnTransformer pipeline.

    Designed to be wrapped inside an estimator `Pipeline` so all imputation,
    quantile cutoffs, scaling, and encoding fit ONLY on training folds.
    """
    numeric_features = list(config.NUMERIC_COLUMNS) + list(ENGINEERED_NUMERIC_FEATURES)
    categorical_features = list(config.CATEGORICAL_COLUMNS) + list(ENGINEERED_CATEGORICAL_FEATURES)

    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop=None,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", TelcoFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def get_feature_names(preprocessor: Pipeline) -> list[str]:
    """Extract clean transformed feature names from a fitted preprocessor pipeline."""
    ct: ColumnTransformer = preprocessor.named_steps["column_transformer"]
    return [str(name) for name in ct.get_feature_names_out()]


def split_train_test(
    df: pd.DataFrame,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create a stratified train/test split using raw input columns and binary target.

    Splitting happens strictly BEFORE fitting any preprocessing/scaling/encoding.
    """
    X = df[config.REQUIRED_INPUT_COLUMNS].copy()
    y = df["Churn_binary"].astype(int) if "Churn_binary" in df.columns else encode_target(df[config.TARGET_COLUMN])
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def sanitize_single_record(record: dict[str, Any]) -> pd.DataFrame:
    """Convert a single customer dict into a validated 1-row DataFrame for inference."""
    row: dict[str, Any] = {}
    for col in config.REQUIRED_INPUT_COLUMNS:
        if col not in record:
            raise ValueError(f"Missing required customer field: '{col}'")
        row[col] = record[col]

    df = pd.DataFrame([row])
    for col in config.NUMERIC_COLUMNS:
        val = pd.to_numeric(df[col], errors="coerce").iloc[0]
        if pd.isna(val):
            raise ValueError(f"Field '{col}' must be a valid number, got: {record[col]!r}")
        if col in ("tenure", "MonthlyCharges", "TotalCharges") and val < 0:
            raise ValueError(f"Field '{col}' cannot be negative, got: {val}")
        df[col] = float(val) if col != "SeniorCitizen" else int(val)

    if df["SeniorCitizen"].iloc[0] not in (0, 1):
        raise ValueError("Field 'SeniorCitizen' must be 0 or 1.")

    return df


def get_preprocessing_documentation() -> list[dict[str, str]]:
    """Return structured documentation of preprocessing & feature engineering choices."""
    return [
        {
            "Step": "1. Schema & Type Cleaning",
            "Decision": "Strip whitespace in strings, coerce TotalCharges blanks (' ') to NaN, enforce numeric types.",
            "Rationale": "The IBM Telco dataset stores 11 blank strings in TotalCharges for new customers (tenure=0).",
        },
        {
            "Step": "2. Missing Value Indicator",
            "Decision": "Create binary `total_charges_missing_flag` before imputation.",
            "Rationale": "Preserves the signal that a customer had blank TotalCharges (often newly onboarded).",
        },
        {
            "Step": "3. Duplicate & Target Filtering",
            "Decision": "Remove exact duplicate rows and rows missing the `Churn` label prior to split.",
            "Rationale": "Prevents duplicate rows from leaking between train and test sets.",
        },
        {
            "Step": "4. Stratified Train/Test Split",
            "Decision": "80/20 stratified split (`random_state=42`) performed BEFORE fitting any transformer.",
            "Rationale": "Preserves the ~26.5% churn class ratio and eliminates data leakage.",
        },
        {
            "Step": "5. Domain Feature Engineering",
            "Decision": (
                "Add `avg_monthly_spend`, `charge_delta`, `total_services_count`, "
                "`protection_services_count`, `streaming_services_count`, `has_internet`, "
                "`high_risk_no_support`, `is_auto_payment`, `is_electronic_check`, "
                "`is_month_to_month`, `contract_duration_months`, `has_partner_or_dependents`, "
                "`tenure_x_monthly`, `tenure_group`, `payment_behaviour`, `contract_category`, "
                "and training-quantile `charge_band`."
            ),
            "Rationale": "Captures billing shocks, service stickiness, support gaps, and contract lock-in.",
        },
        {
            "Step": "6. Imputation & Scaling",
            "Decision": "Median imputation + StandardScaler for numeric features (inside Pipeline).",
            "Rationale": "Robust to skewed TotalCharges; scaling ensures fair regularization for Logistic Regression.",
        },
        {
            "Step": "7. Categorical Encoding",
            "Decision": "Most-frequent imputation + OneHotEncoder(`handle_unknown='ignore'`).",
            "Rationale": "Avoids arbitrary ordinal assumptions on nominal categories and handles unseen values safely at inference.",
        },
    ]
