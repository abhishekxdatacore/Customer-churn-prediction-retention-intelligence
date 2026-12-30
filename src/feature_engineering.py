"""Leakage-free domain feature engineering transformer for Telco Churn."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

import config

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "avg_monthly_spend",
    "charge_delta",
    "total_services_count",
    "protection_services_count",
    "streaming_services_count",
    "has_internet",
    "is_auto_payment",
    "is_electronic_check",
    "is_month_to_month",
    "contract_duration_months",
    "has_partner_or_dependents",
    "high_risk_no_support",
    "tenure_x_monthly",
    "total_charges_missing_flag",
]

ENGINEERED_CATEGORICAL_FEATURES: list[str] = [
    "tenure_group",
    "payment_behaviour",
    "contract_category",
    "charge_band",
]


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific customer churn features row-wise with zero leakage.

    All transformations are deterministic row-wise mappings or learn simple
    quantile cutoffs for `charge_band` strictly during `.fit()` on training data.
    """

    def __init__(self, drop_redundant: bool = False) -> None:
        self.drop_redundant = drop_redundant
        self.monthly_q33_: float = 35.0
        self.monthly_q67_: float = 70.0

    def fit(self, X: pd.DataFrame, y=None) -> "TelcoFeatureEngineer":
        df = self._to_dataframe(X)
        monthly = pd.to_numeric(
            df["MonthlyCharges"].astype(str).str.strip().replace("", np.nan),
            errors="coerce",
        ).dropna()
        if len(monthly) >= 3:
            self.monthly_q33_ = float(monthly.quantile(0.33))
            self.monthly_q67_ = float(monthly.quantile(0.67))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._to_dataframe(X).copy()

        # Coerce core numeric fields safely (preserving missingness indicator)
        for col in ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"):
            if col in df.columns:
                cleaned = df[col].astype(str).str.strip().replace("", np.nan)
                df[col] = pd.to_numeric(cleaned, errors="coerce")

        # Indicator for blank/missing TotalCharges (meaningful: mostly tenure == 0)
        total_missing_flag = df["TotalCharges"].isna().astype(int)
        df["total_charges_missing_flag"] = total_missing_flag

        tenure = df["tenure"].fillna(0.0).clip(lower=0.0)
        monthly = df["MonthlyCharges"].fillna(0.0).clip(lower=0.0)
        total = df["TotalCharges"].fillna(tenure * monthly).clip(lower=0.0)

        # Average monthly spending over customer lifetime (avoid divide-by-zero)
        df["avg_monthly_spend"] = np.where(tenure > 0, total / np.maximum(tenure, 1.0), monthly)
        df["charge_delta"] = monthly - df["avg_monthly_spend"]
        df["tenure_x_monthly"] = tenure * monthly

        # Service adoption indicators
        service_cols = [c for c in config.SERVICE_COLUMNS if c in df.columns]
        df["total_services_count"] = sum(
            (df[c].astype(str).str.strip() == "Yes").astype(int) for c in service_cols
        )

        prot_cols = [c for c in config.PROTECTION_SUPPORT_SERVICES if c in df.columns]
        df["protection_services_count"] = sum(
            (df[c].astype(str).str.strip() == "Yes").astype(int) for c in prot_cols
        )

        stream_cols = [c for c in config.STREAMING_SERVICES if c in df.columns]
        df["streaming_services_count"] = sum(
            (df[c].astype(str).str.strip() == "Yes").astype(int) for c in stream_cols
        )

        internet = df["InternetService"].astype(str).str.strip()
        df["has_internet"] = (internet != "No").astype(int)

        # High-risk profile: internet subscriber with neither TechSupport nor OnlineSecurity
        no_tech = df["TechSupport"].astype(str).str.strip() == "No"
        no_sec = df["OnlineSecurity"].astype(str).str.strip() == "No"
        df["high_risk_no_support"] = ((internet != "No") & no_tech & no_sec).astype(int)

        # Payment behaviour
        payment = df["PaymentMethod"].astype(str).str.strip()
        df["is_auto_payment"] = payment.str.contains("automatic", case=False, na=False).astype(int)
        df["is_electronic_check"] = (payment == "Electronic check").astype(int)
        df["payment_behaviour"] = np.where(
            df["is_auto_payment"] == 1,
            "Automatic",
            np.where(df["is_electronic_check"] == 1, "Electronic_Check", "Mailed_Check"),
        )

        # Contract features
        contract = df["Contract"].astype(str).str.strip()
        df["is_month_to_month"] = (contract == "Month-to-month").astype(int)
        df["contract_duration_months"] = (
            contract.map({"Month-to-month": 1, "One year": 12, "Two year": 24}).fillna(1).astype(int)
        )
        df["contract_category"] = np.where(
            contract == "Month-to-month", "Short-Term", "Long-Term"
        )

        # Household stability
        partner = df["Partner"].astype(str).str.strip() == "Yes"
        dependents = df["Dependents"].astype(str).str.strip() == "Yes"
        df["has_partner_or_dependents"] = (partner | dependents).astype(int)

        # Tenure groups
        df["tenure_group"] = pd.cut(
            tenure,
            bins=[-1, 12, 24, 48, 60, np.inf],
            labels=["0-12m", "13-24m", "25-48m", "49-60m", "61-72m"],
        ).astype(str)

        # Charge band using training-set quantiles (prevents leakage)
        df["charge_band"] = np.where(
            monthly <= self.monthly_q33_,
            "Low",
            np.where(monthly <= self.monthly_q67_, "Medium", "High"),
        )

        # Ensure expected column order of inputs + engineered columns
        keep_cols = list(config.REQUIRED_INPUT_COLUMNS) + (
            ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
        )
        if self.drop_redundant:
            keep_cols = [c for c in keep_cols if c not in ("PhoneService",)]
        return df[[c for c in keep_cols if c in df.columns]]

    @staticmethod
    def _to_dataframe(X: pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(X, columns=config.REQUIRED_INPUT_COLUMNS)


def add_engineered_features_for_eda(df: pd.DataFrame) -> pd.DataFrame:
    """Append human-readable engineered features to a cleaned dataframe for EDA/BI."""
    fe = TelcoFeatureEngineer()
    fe.fit(df[config.REQUIRED_INPUT_COLUMNS])
    transformed = fe.transform(df[config.REQUIRED_INPUT_COLUMNS])
    result = df.copy()
    for col in ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES:
        result[col] = transformed[col].values
    return result
