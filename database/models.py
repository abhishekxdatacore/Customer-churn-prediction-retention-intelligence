"""SQLAlchemy ORM models for storing customers, predictions, and ML metadata."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CustomerRecord(Base):
    """Stores customer profile and subscription records."""

    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String(64), unique=True, index=True, nullable=False)
    gender = Column(String(16))
    senior_citizen = Column(Integer, default=0)
    partner = Column(String(8))
    dependents = Column(String(8))
    tenure = Column(Float)
    phone_service = Column(String(8))
    multiple_lines = Column(String(32))
    internet_service = Column(String(32))
    online_security = Column(String(32))
    online_backup = Column(String(32))
    device_protection = Column(String(32))
    tech_support = Column(String(32))
    streaming_tv = Column(String(32))
    streaming_movies = Column(String(32))
    contract = Column(String(32))
    paperless_billing = Column(String(8))
    payment_method = Column(String(64))
    monthly_charges = Column(Float)
    total_charges = Column(Float, nullable=True)
    actual_churn = Column(String(8), nullable=True)
    source = Column(String(32), default="dataset")
    created_at = Column(DateTime, default=_utcnow)


class PredictionHistory(Base):
    """Stores individual and batch churn prediction events for audit & analytics."""

    __tablename__ = "prediction_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String(64), index=True, nullable=False)
    prediction_mode = Column(String(16), default="individual")  # individual | batch
    churn_probability = Column(Float, nullable=False)
    predicted_label = Column(String(32), nullable=False)
    risk_tier = Column(String(16), nullable=False)
    decision_threshold = Column(Float, default=0.50)
    model_name = Column(String(64), nullable=False)
    model_version = Column(String(32), nullable=False)
    top_risk_factors = Column(Text, nullable=True)
    primary_recommendation = Column(Text, nullable=True)
    input_snapshot_json = Column(Text, nullable=True)
    predicted_at = Column(DateTime, default=_utcnow, index=True)


class ModelMetadata(Base):
    """Stores trained model registry metadata and versioning information."""

    __tablename__ = "model_metadata"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(64), unique=True, index=True, nullable=False)
    model_name = Column(String(64), nullable=False)
    model_version = Column(String(32), nullable=False)
    is_best_model = Column(Boolean, default=False)
    training_records = Column(Integer)
    test_records = Column(Integer)
    cv_folds = Column(Integer)
    selection_criterion = Column(Text)
    best_params_json = Column(Text)
    trained_at = Column(DateTime, default=_utcnow)

    metrics = relationship("ModelMetric", back_populates="model_run", cascade="all, delete-orphan")


class ModelMetric(Base):
    """Stores evaluation metrics linked to a model training record."""

    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_metadata_id = Column(Integer, ForeignKey("model_metadata.id"), nullable=False)
    split_type = Column(String(16), default="test")  # cv | test
    accuracy = Column(Float)
    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)
    roc_auc = Column(Float)
    pr_auc = Column(Float)
    brier_score = Column(Float, nullable=True)
    log_loss = Column(Float, nullable=True)

    model_run = relationship("ModelMetadata", back_populates="metrics")
