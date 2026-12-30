"""Database connection management, initialization, and CRUD helpers."""

from __future__ import annotations

import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Generator

import pandas as pd
from sqlalchemy import create_engine, desc, func
from sqlalchemy.orm import Session, sessionmaker

import config
from database.models import (
    Base,
    CustomerRecord,
    ModelMetadata,
    ModelMetric,
    PredictionHistory,
)

_engine = None
_SessionFactory = None


def get_engine(db_url: str | None = None):
    """Create or return SQLAlchemy engine for SQLite."""
    global _engine, _SessionFactory
    url = db_url or config.DATABASE_URL
    if db_url is not None:
        return create_engine(url, connect_args={"check_same_thread": False}, future=True)
    if _engine is None:
        config.DATABASE_DIR.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(url, connect_args={"check_same_thread": False}, future=True)
        _SessionFactory = sessionmaker(bind=_engine, autoflush=False, autocommit=False, future=True)
    return _engine


def init_db(db_url: str | None = None) -> None:
    """Create all database tables if they do not yet exist."""
    engine = get_engine(db_url)
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_session(db_url: str | None = None) -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session with automatic rollback on error."""
    if db_url is not None:
        engine = get_engine(db_url)
        Base.metadata.create_all(bind=engine)
        SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
        session = SessionLocal()
    else:
        if _SessionFactory is None:
            init_db()
        session = _SessionFactory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def log_prediction(
    customer_id: str,
    prediction_result: dict[str, Any],
    input_snapshot: dict[str, Any] | None = None,
    mode: str = "individual",
    db_url: str | None = None,
) -> int:
    """Persist an individual prediction record into `prediction_history`."""
    risk_drivers = []
    if prediction_result.get("shap_explanation"):
        risk_drivers = [
            d["label"] for d in prediction_result["shap_explanation"].get("risk_drivers", [])[:3]
        ]
    primary_rec = ""
    if prediction_result.get("recommendations"):
        primary_rec = prediction_result["recommendations"][0].get("action", "")

    with get_session(db_url) as session:
        rec = PredictionHistory(
            customer_id=str(customer_id or "UNKNOWN"),
            prediction_mode=mode,
            churn_probability=float(prediction_result["churn_probability"]),
            predicted_label=str(prediction_result["predicted_label"]),
            risk_tier=str(prediction_result["risk_tier"]),
            decision_threshold=float(prediction_result.get("decision_threshold", 0.50)),
            model_name=str(prediction_result.get("model_name", "Unknown")),
            model_version=str(prediction_result.get("model_version", config.MODEL_VERSION)),
            top_risk_factors="; ".join(risk_drivers),
            primary_recommendation=primary_rec,
            input_snapshot_json=json.dumps(input_snapshot) if input_snapshot else None,
            predicted_at=datetime.now(timezone.utc),
        )
        session.add(rec)
        session.flush()
        return int(rec.id)


def log_batch_predictions(
    scored_df: pd.DataFrame,
    model_name: str,
    model_version: str,
    decision_threshold: float = 0.50,
    max_rows: int = 500,
    db_url: str | None = None,
) -> int:
    """Persist batch prediction records (up to `max_rows` for responsiveness)."""
    rows_to_insert = scored_df.head(max_rows)
    now = datetime.now(timezone.utc)
    records = []
    for _, row in rows_to_insert.iterrows():
        records.append(
            PredictionHistory(
                customer_id=str(row.get(config.ID_COLUMN, "BATCH")),
                prediction_mode="batch",
                churn_probability=float(row["churn_probability"]),
                predicted_label="Likely to Churn" if row["predicted_churn"] == "Yes" else "Likely to Retain",
                risk_tier=str(row["risk_tier"]),
                decision_threshold=float(decision_threshold),
                model_name=model_name,
                model_version=model_version,
                top_risk_factors="",
                primary_recommendation=str(row.get("primary_recommendation", "")),
                input_snapshot_json=None,
                predicted_at=now,
            )
        )
    with get_session(db_url) as session:
        session.bulk_save_objects(records)
    return len(records)


def get_recent_predictions(limit: int = 50, db_url: str | None = None) -> pd.DataFrame:
    """Fetch recent prediction history records as a DataFrame."""
    init_db(db_url)
    with get_session(db_url) as session:
        rows = (
            session.query(PredictionHistory)
            .order_by(desc(PredictionHistory.predicted_at))
            .limit(limit)
            .all()
        )
        data = [
            {
                "ID": r.id,
                "Customer ID": r.customer_id,
                "Mode": r.prediction_mode,
                "Churn Prob (%)": round(r.churn_probability * 100, 2),
                "Prediction": r.predicted_label,
                "Risk Tier": r.risk_tier,
                "Model": r.model_name,
                "Version": r.model_version,
                "Top Drivers": r.top_risk_factors or "-",
                "Primary Action": r.primary_recommendation or "-",
                "Timestamp (UTC)": r.predicted_at.strftime("%Y-%m-%d %H:%M:%S") if r.predicted_at else "",
            }
            for r in rows
        ]
    return pd.DataFrame(data)


def log_training_run(
    metadata: dict[str, Any],
    model_results: dict[str, Any],
    best_model_name: str,
    db_url: str | None = None,
) -> int:
    """Persist trained model metadata and CV/test evaluation metrics to SQLite."""
    init_db(db_url)
    timestamp = datetime.now(timezone.utc)
    count_saved = 0
    with get_session(db_url) as session:
        for name, res in model_results.items():
            run_id = f"{name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:8]}"
            meta_row = ModelMetadata(
                run_id=run_id,
                model_name=name,
                model_version=metadata.get("model_version", config.MODEL_VERSION),
                is_best_model=(name == best_model_name),
                training_records=int(metadata.get("train_records", 0)),
                test_records=int(metadata.get("test_records", 0)),
                cv_folds=int(metadata.get("cv_folds", config.CV_FOLDS)),
                selection_criterion=metadata.get("selection_criterion", ""),
                best_params_json=json.dumps(res.get("best_params", {})),
                trained_at=timestamp,
            )
            session.add(meta_row)
            session.flush()

            cv_m = res.get("cv_metrics", {})
            test_m = res.get("test_metrics", {})
            session.add(
                ModelMetric(
                    model_metadata_id=meta_row.id,
                    split_type="cv",
                    accuracy=cv_m.get("accuracy"),
                    precision=cv_m.get("precision"),
                    recall=cv_m.get("recall"),
                    f1_score=cv_m.get("f1"),
                    roc_auc=cv_m.get("roc_auc"),
                    pr_auc=cv_m.get("pr_auc"),
                )
            )
            session.add(
                ModelMetric(
                    model_metadata_id=meta_row.id,
                    split_type="test",
                    accuracy=test_m.get("accuracy"),
                    precision=test_m.get("precision"),
                    recall=test_m.get("recall"),
                    f1_score=test_m.get("f1"),
                    roc_auc=test_m.get("roc_auc"),
                    pr_auc=test_m.get("pr_auc"),
                    brier_score=test_m.get("brier_score"),
                    log_loss=test_m.get("log_loss"),
                )
            )
            count_saved += 1
    return count_saved


def seed_customers_if_empty(df: pd.DataFrame, db_url: str | None = None) -> int:
    """Seed the `customers` table from the cleaned Telco dataset if currently empty."""
    init_db(db_url)
    with get_session(db_url) as session:
        existing = session.query(func.count(CustomerRecord.id)).scalar() or 0
        if existing > 0:
            return 0
        objects = []
        seen_ids: set[str] = set()
        for idx, row in df.iterrows():
            cid = str(row.get(config.ID_COLUMN, f"CUST-{idx}"))
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            tc_val = pd.to_numeric(row.get("TotalCharges"), errors="coerce")
            objects.append(
                CustomerRecord(
                    customer_id=cid,
                    gender=str(row.get("gender", "")),
                    senior_citizen=int(pd.to_numeric(row.get("SeniorCitizen", 0), errors="coerce") or 0),
                    partner=str(row.get("Partner", "")),
                    dependents=str(row.get("Dependents", "")),
                    tenure=float(pd.to_numeric(row.get("tenure", 0), errors="coerce") or 0),
                    phone_service=str(row.get("PhoneService", "")),
                    multiple_lines=str(row.get("MultipleLines", "")),
                    internet_service=str(row.get("InternetService", "")),
                    online_security=str(row.get("OnlineSecurity", "")),
                    online_backup=str(row.get("OnlineBackup", "")),
                    device_protection=str(row.get("DeviceProtection", "")),
                    tech_support=str(row.get("TechSupport", "")),
                    streaming_tv=str(row.get("StreamingTV", "")),
                    streaming_movies=str(row.get("StreamingMovies", "")),
                    contract=str(row.get("Contract", "")),
                    paperless_billing=str(row.get("PaperlessBilling", "")),
                    payment_method=str(row.get("PaymentMethod", "")),
                    monthly_charges=float(pd.to_numeric(row.get("MonthlyCharges", 0), errors="coerce") or 0),
                    total_charges=None if pd.isna(tc_val) else float(tc_val),
                    actual_churn=str(row.get("Churn")) if "Churn" in row and pd.notna(row.get("Churn")) else None,
                    source="ibm_telco_dataset",
                )
            )
        session.bulk_save_objects(objects)
        return len(objects)


def get_database_stats(db_url: str | None = None) -> dict[str, int]:
    """Return row counts for all database tables."""
    init_db(db_url)
    with get_session(db_url) as session:
        return {
            "customers": int(session.query(func.count(CustomerRecord.id)).scalar() or 0),
            "predictions": int(session.query(func.count(PredictionHistory.id)).scalar() or 0),
            "model_runs": int(session.query(func.count(ModelMetadata.id)).scalar() or 0),
            "model_metrics": int(session.query(func.count(ModelMetric.id)).scalar() or 0),
        }
