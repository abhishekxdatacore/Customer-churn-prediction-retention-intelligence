"""Actionable Customer Retention Recommendation Engine."""

from __future__ import annotations

from typing import Any

import pandas as pd

PRIORITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def generate_retention_recommendations(
    customer: dict[str, Any] | pd.Series,
    churn_probability: float,
    risk_tier: str,
    shap_explanation: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Generate prioritized, non-guaranteed retention actions for a customer.

    Recommendations combine customer subscription attributes with model-predicted
    risk tier and optional SHAP driver explanations.
    """
    c = customer.to_dict() if isinstance(customer, pd.Series) else dict(customer)
    recs: list[dict[str, str]] = []

    contract = str(c.get("Contract", "")).strip()
    tenure = float(pd.to_numeric(c.get("tenure", 0), errors="coerce") or 0)
    monthly = float(pd.to_numeric(c.get("MonthlyCharges", 0), errors="coerce") or 0)
    internet = str(c.get("InternetService", "")).strip()
    tech_support = str(c.get("TechSupport", "")).strip()
    online_sec = str(c.get("OnlineSecurity", "")).strip()
    payment = str(c.get("PaymentMethod", "")).strip()
    paperless = str(c.get("PaperlessBilling", "")).strip()
    senior = int(pd.to_numeric(c.get("SeniorCitizen", 0), errors="coerce") or 0)

    # 1. Contract commitment strategy
    if contract == "Month-to-month":
        priority = "Critical" if risk_tier == "High Risk" else "High"
        recs.append(
            {
                "category": "Contract Strategy",
                "priority": priority,
                "action": "Offer a discounted transition to a 1-year or 2-year contract.",
                "rationale": (
                    "Month-to-month subscribers historically exhibit substantially higher churn "
                    "because there is no renewal commitment."
                ),
                "channel": "Targeted Email / Retention Specialist Call",
            }
        )

    # 2. High monthly charges / pricing review
    if monthly >= 75:
        recs.append(
            {
                "category": "Pricing & Value Review",
                "priority": "High" if risk_tier in ("High Risk", "Medium Risk") else "Medium",
                "action": "Conduct a plan right-sizing review or introduce a loyalty bundle credit.",
                "rationale": (
                    f"Monthly charges (${monthly:.2f}) are in the upper tier, which can trigger "
                    "price sensitivity and competitor switching."
                ),
                "channel": "Account Health Check Call",
            }
        )

    # 3. Tech support & security gap
    if internet != "No" and (tech_support == "No" or online_sec == "No"):
        missing = []
        if tech_support == "No":
            missing.append("Tech Support")
        if online_sec == "No":
            missing.append("Online Security")
        recs.append(
            {
                "category": "Service & Support Stickiness",
                "priority": "High" if risk_tier == "High Risk" else "Medium",
                "action": f"Offer a trial or bundled discount for {' and '.join(missing)}.",
                "rationale": (
                    "Internet customers without support or protection add-ons face higher "
                    "service friction and lower switching costs."
                ),
                "channel": "In-App Offer / Billing Portal",
            }
        )

    # 4. Fiber optic service quality check
    if internet == "Fiber optic" and risk_tier in ("High Risk", "Medium Risk"):
        recs.append(
            {
                "category": "Service Quality Check",
                "priority": "High" if risk_tier == "High Risk" else "Medium",
                "action": "Proactively review connection stability and recent support tickets.",
                "rationale": (
                    "Fiber optic accounts carry higher monthly spend and often churn faster "
                    "when perceived reliability falls short of expectations."
                ),
                "channel": "Technical Care Outreach",
            }
        )

    # 5. New customer onboarding
    if tenure <= 12:
        recs.append(
            {
                "category": "Onboarding Care",
                "priority": "Critical" if tenure <= 6 and risk_tier == "High Risk" else "High",
                "action": "Enroll in a 90-day onboarding check-in and usage walkthrough.",
                "rationale": (
                    f"At {int(tenure)} month(s) of tenure, the customer is still in the highest-risk "
                    "early lifecycle window before habits and loyalty solidify."
                ),
                "channel": "Welcome Success Email / Phone Check-in",
            }
        )

    # 6. Electronic check payment friction
    if payment == "Electronic check":
        recs.append(
            {
                "category": "Payment Optimization",
                "priority": "Medium",
                "action": "Encourage switching to automatic bank transfer or credit card billing.",
                "rationale": (
                    "Manual electronic check payments correlate with higher involuntary and "
                    "voluntary churn compared with autopay options."
                ),
                "channel": "Billing Reminder / Auto-Pay Incentive ($5 credit)",
            }
        )

    # 7. Senior citizen personalized support
    if senior == 1 and risk_tier in ("High Risk", "Medium Risk"):
        recs.append(
            {
                "category": "Customer Experience",
                "priority": "Medium",
                "action": "Provide a direct concierge support line and simplified billing summary.",
                "rationale": (
                    "Senior subscribers may benefit from clearer plan communication and "
                    "human-assisted troubleshooting" + (" (especially with paperless billing)." if paperless == "Yes" else ".")
                ),
                "channel": "Dedicated Phone Support",
            }
        )

    # 8. Long-tenure loyalty recognition (if high/medium risk despite tenure)
    if tenure >= 36 and risk_tier in ("High Risk", "Medium Risk"):
        recs.append(
            {
                "category": "Loyalty Retention",
                "priority": "High",
                "action": "Flag for VIP retention outreach and offer a tenure-based thank-you perk.",
                "rationale": (
                    f"Losing a long-standing customer ({int(tenure)} months) carries higher "
                    "lifetime value and replacement-cost impact."
                ),
                "channel": "Executive Care / Loyalty Team",
            }
        )

    # Default monitoring recommendation for Low Risk accounts
    if not recs or (risk_tier == "Low Risk" and len(recs) == 0):
        recs.append(
            {
                "category": "Standard Engagement",
                "priority": "Low",
                "action": "Maintain routine engagement and invite to referral or cross-sell programs.",
                "rationale": (
                    f"Estimated churn probability ({churn_probability:.1%}) is currently low; "
                    "heavy discounts are likely unnecessary and may erode margin."
                ),
                "channel": "Automated Lifecycle Newsletter",
            }
        )
    elif risk_tier == "Low Risk":
        recs.append(
            {
                "category": "Margin Protection",
                "priority": "Low",
                "action": "Avoid aggressive discounts; prioritize low-cost engagement instead.",
                "rationale": (
                    f"Estimated churn risk ({churn_probability:.1%}) is below the intervention threshold."
                ),
                "channel": "Automated Campaign",
            }
        )

    # Annotate if SHAP explicitly corroborated top factors
    if shap_explanation and shap_explanation.get("risk_drivers"):
        top_driver = shap_explanation["risk_drivers"][0]["label"]
        recs[0]["rationale"] += f" (Top model risk driver: {top_driver}.)"

    recs.sort(key=lambda r: PRIORITY_ORDER.get(r["priority"], 99))
    return recs


def summarize_primary_action(
    customer: dict[str, Any] | pd.Series,
    churn_probability: float,
    risk_tier: str,
) -> str:
    """Return a concise single-line top retention recommendation for batch/table views."""
    recs = generate_retention_recommendations(customer, churn_probability, risk_tier)
    return recs[0]["action"] if recs else "Monitor account."


def build_segment_retention_summary(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate churn risk, revenue at risk, and action priorities by Contract × Internet."""
    if scored_df.empty:
        return pd.DataFrame()
    df = scored_df.copy()
    monthly = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
    df["_monthly"] = monthly
    df["_expected_rev_risk"] = monthly * df["churn_probability"].astype(float)
    df["_is_high_risk"] = (df["risk_tier"] == "High Risk").astype(int)

    grouped = (
        df.groupby(["Contract", "InternetService"], as_index=False)
        .agg(
            Customers=("churn_probability", "count"),
            Avg_Churn_Prob=("churn_probability", "mean"),
            High_Risk_Count=("_is_high_risk", "sum"),
            Total_Monthly_Revenue=("_monthly", "sum"),
            Expected_Monthly_Rev_At_Risk=("_expected_rev_risk", "sum"),
        )
        .sort_values("Expected_Monthly_Rev_At_Risk", ascending=False)
    )
    grouped["Avg_Churn_Prob_%"] = (grouped["Avg_Churn_Prob"] * 100).round(1)
    grouped["High_Risk_%"] = (grouped["High_Risk_Count"] / grouped["Customers"] * 100).round(1)
    grouped["Total_Monthly_Revenue"] = grouped["Total_Monthly_Revenue"].round(2)
    grouped["Expected_Monthly_Rev_At_Risk"] = grouped["Expected_Monthly_Rev_At_Risk"].round(2)
    return grouped.drop(columns=["Avg_Churn_Prob"])


RETENTION_DISCLAIMER = (
    "Note: Churn probabilities are statistical estimates produced by the trained machine learning "
    "model, not guarantees. Retention recommendations are data-informed decision-support suggestions "
    "and should be evaluated alongside customer context, contact history, and campaign cost."
)
