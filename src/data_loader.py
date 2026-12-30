"""Dataset loading, schema validation, and data quality reporting utilities."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO, Union

import numpy as np
import pandas as pd

import config

PathOrBuffer = Union[str, Path, BinaryIO, io.BytesIO, io.StringIO]


def get_dataset_instructions() -> str:
    """Return clear download instructions when the Telco CSV is unavailable."""
    return (
        "The IBM Telco Customer Churn dataset was not found at:\n"
        f"  {config.DEFAULT_DATASET_PATH}\n\n"
        "To obtain the real dataset:\n"
        f"1. Download from Kaggle: {config.KAGGLE_DATASET_URL}\n"
        "   (or via Kaggle CLI: `kaggle datasets download -d blastchar/telco-customer-churn`)\n"
        f"2. Save `WA_Fn-UseC_-Telco-Customer-Churn.csv` into:\n"
        f"   {config.RAW_DATA_DIR}\n"
        "3. Or upload the CSV directly in the dashboard (Batch Prediction / Data Setup).\n\n"
        f"Official IBM reference copy: {config.IBM_RAW_CSV_URL}"
    )


def load_raw_dataset(source: PathOrBuffer | None = None) -> pd.DataFrame:
    """Load the Telco Customer Churn dataset from a file path or uploaded buffer.

    Parameters
    ----------
    source:
        Optional path or file-like object. Defaults to `config.DEFAULT_DATASET_PATH`.

    Returns
    -------
    pd.DataFrame
        Raw dataframe as loaded from CSV without silently dropping rows.

    Raises
    ------
    FileNotFoundError
        If the default or specified path does not exist.
    ValueError
        If the file cannot be parsed as a valid non-empty CSV.
    """
    target = source if source is not None else config.DEFAULT_DATASET_PATH

    if isinstance(target, (str, Path)):
        path = Path(target)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {path}\n\n{get_dataset_instructions()}"
            )
        try:
            df = pd.read_csv(path, dtype={"customerID": str})
        except Exception as exc:
            raise ValueError(f"Failed to read CSV from {path}: {exc}") from exc
    else:
        try:
            if hasattr(target, "seek"):
                target.seek(0)
            df = pd.read_csv(target)
            if "customerID" in df.columns:
                df["customerID"] = df["customerID"].astype(str)
        except Exception as exc:
            raise ValueError(f"Failed to parse uploaded CSV: {exc}") from exc

    if df.empty:
        raise ValueError("The loaded CSV dataset is empty (0 rows).")

    # Normalize column names by trimming accidental leading/trailing whitespace
    df.columns = [str(col).strip() for col in df.columns]
    return df


def validate_dataset(
    df: pd.DataFrame,
    require_target: bool = True,
    require_id: bool = False,
) -> dict[str, Any]:
    """Validate schema, types, missing values, duplicates, and domain constraints.

    Parameters
    ----------
    df:
        Input dataframe to validate.
    require_target:
        If True, requires the `Churn` column (used for training and EDA).
    require_id:
        If True, requires the `customerID` column.

    Returns
    -------
    dict[str, Any]
        Structured validation result with `is_valid`, `errors`, `warnings`,
        and column-level details.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if df is None or not isinstance(df, pd.DataFrame):
        return {
            "is_valid": False,
            "errors": ["Input must be a valid pandas DataFrame."],
            "warnings": [],
            "missing_columns": config.REQUIRED_INPUT_COLUMNS.copy(),
            "extra_columns": [],
        }

    if df.empty:
        return {
            "is_valid": False,
            "errors": ["Dataset contains 0 rows."],
            "warnings": [],
            "missing_columns": [],
            "extra_columns": [],
        }

    required = list(config.REQUIRED_INPUT_COLUMNS)
    if require_id:
        required = [config.ID_COLUMN] + required
    if require_target:
        required = required + [config.TARGET_COLUMN]

    missing_columns = [c for c in required if c not in df.columns]
    known_cols = set(config.REQUIRED_FULL_COLUMNS)
    extra_columns = [c for c in df.columns if c not in known_cols]

    if missing_columns:
        errors.append(f"Missing required columns: {', '.join(missing_columns)}")

    if extra_columns:
        warnings.append(
            f"Unexpected extra columns detected (will be ignored by model): {', '.join(extra_columns)}"
        )

    # Check TotalCharges coercion issues (classic blank strings in IBM Telco CSV)
    coercion_issues: dict[str, int] = {}
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        if col in df.columns:
            raw_series = df[col]
            numeric_series = pd.to_numeric(
                raw_series.astype(str).str.strip().replace("", np.nan),
                errors="coerce",
            )
            new_nulls = int(numeric_series.isna().sum() - raw_series.isna().sum())
            if new_nulls > 0:
                coercion_issues[col] = new_nulls
                warnings.append(
                    f"Column '{col}' has {new_nulls} non-numeric or blank string value(s) "
                    "that will be coerced to NaN and imputed."
                )

    # Check negative numerical values
    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        if col in df.columns:
            numeric_series = pd.to_numeric(df[col], errors="coerce")
            neg_count = int((numeric_series < 0).sum())
            if neg_count > 0:
                errors.append(f"Column '{col}' contains {neg_count} negative value(s).")

    # Check SeniorCitizen domain values
    if "SeniorCitizen" in df.columns:
        sc_num = pd.to_numeric(df["SeniorCitizen"], errors="coerce")
        invalid_sc = int((~sc_num.isin([0, 1]) & sc_num.notna()).sum())
        if invalid_sc > 0:
            errors.append(
                f"Column 'SeniorCitizen' contains {invalid_sc} invalid value(s); expected 0 or 1."
            )

    # Check unexpected categorical values
    unexpected_categories: dict[str, list[str]] = {}
    for col, allowed in config.VALID_CATEGORIES.items():
        if col in df.columns:
            observed = (
                df[col]
                .dropna()
                .astype(str)
                .str.strip()
                .unique()
                .tolist()
            )
            unexpected = [v for v in observed if v not in allowed and v != ""]
            if unexpected:
                unexpected_categories[col] = unexpected
                warnings.append(
                    f"Column '{col}' has unexpected value(s): {unexpected}. "
                    "Encoder will handle unknowns safely."
                )

    # Check target values if present
    if config.TARGET_COLUMN in df.columns:
        valid_targets = {"Yes", "No", "0", "1", "True", "False"}
        obs_targets = df[config.TARGET_COLUMN].dropna().astype(str).str.strip().unique().tolist()
        bad_targets = [t for t in obs_targets if t not in valid_targets]
        if bad_targets:
            errors.append(
                f"Target column '{config.TARGET_COLUMN}' has invalid value(s): {bad_targets}."
            )
        missing_targets = int(df[config.TARGET_COLUMN].isna().sum())
        if require_target and missing_targets > 0:
            warnings.append(
                f"Target column '{config.TARGET_COLUMN}' has {missing_targets} missing value(s)."
            )

    # Check duplicates
    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows > 0:
        warnings.append(f"Detected {duplicate_rows} exact duplicate row(s).")

    duplicate_ids = 0
    if config.ID_COLUMN in df.columns:
        duplicate_ids = int(df[config.ID_COLUMN].duplicated().sum())
        if duplicate_ids > 0:
            warnings.append(
                f"Detected {duplicate_ids} duplicate '{config.ID_COLUMN}' identifier(s)."
            )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "coercion_issues": coercion_issues,
        "unexpected_categories": unexpected_categories,
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
    }


def generate_data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a comprehensive data quality and summary report for a dataframe."""
    n_rows, n_cols = df.shape
    column_profiles: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        blank_count = 0
        if series.dtype == object or str(series.dtype).startswith("string"):
            blank_count = int((series.dropna().astype(str).str.strip() == "").sum())
        effective_missing = null_count + blank_count
        column_profiles.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "null_count": null_count,
                "blank_string_count": blank_count,
                "missing_pct": round((effective_missing / max(n_rows, 1)) * 100, 3),
                "unique_values": int(series.nunique(dropna=True)),
                "sample_values": ", ".join(map(str, series.dropna().unique()[:4].tolist())),
            }
        )

    total_cells = max(n_rows * n_cols, 1)
    total_missing = sum(p["null_count"] + p["blank_string_count"] for p in column_profiles)
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = (
        int(df[config.ID_COLUMN].duplicated().sum()) if config.ID_COLUMN in df.columns else 0
    )

    churn_summary: dict[str, Any] = {}
    if config.TARGET_COLUMN in df.columns:
        counts = df[config.TARGET_COLUMN].astype(str).str.strip().value_counts().to_dict()
        churned = int(counts.get("Yes", counts.get("1", 0)))
        churn_summary = {
            "distribution": counts,
            "churned_count": churned,
            "retained_count": int(n_rows - churned),
            "churn_rate_pct": round((churned / max(n_rows, 1)) * 100, 2),
        }

    # Numeric descriptive statistics (safe coercion for TotalCharges)
    numeric_stats: list[dict[str, Any]] = []
    for col in config.NUMERIC_COLUMNS:
        if col in df.columns:
            num = pd.to_numeric(
                df[col].astype(str).str.strip().replace("", np.nan),
                errors="coerce",
            )
            q1 = float(num.quantile(0.25)) if num.notna().any() else 0.0
            q3 = float(num.quantile(0.75)) if num.notna().any() else 0.0
            iqr = q3 - q1
            outliers = int(((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).sum())
            numeric_stats.append(
                {
                    "column": col,
                    "count": int(num.notna().sum()),
                    "missing": int(num.isna().sum()),
                    "mean": round(float(num.mean()), 2) if num.notna().any() else None,
                    "std": round(float(num.std()), 2) if num.notna().any() else None,
                    "min": round(float(num.min()), 2) if num.notna().any() else None,
                    "q1": round(q1, 2),
                    "median": round(float(num.median()), 2) if num.notna().any() else None,
                    "q3": round(q3, 2),
                    "max": round(float(num.max()), 2) if num.notna().any() else None,
                    "iqr_outliers": outliers,
                }
            )

    return {
        "row_count": int(n_rows),
        "column_count": int(n_cols),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3),
        "total_missing_including_blanks": int(total_missing),
        "completeness_pct": round((1 - total_missing / total_cells) * 100, 3),
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "churn_summary": churn_summary,
        "column_profiles": column_profiles,
        "numeric_stats": numeric_stats,
    }
