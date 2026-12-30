"""Central configuration for Customer Churn Prediction & Retention Intelligence System."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DATABASE_DIR: Path = PROJECT_ROOT / "database"

DEFAULT_DATASET_FILENAME: str = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_DATASET_PATH: Path = RAW_DATA_DIR / DEFAULT_DATASET_FILENAME
PROCESSED_DATASET_PATH: Path = PROCESSED_DATA_DIR / "telco_churn_cleaned.csv"

DATABASE_PATH: Path = DATABASE_DIR / "churn_intelligence.db"
DATABASE_URL: str = f"sqlite:///{DATABASE_PATH.as_posix()}"

MODEL_ARTIFACT_PATH: Path = MODELS_DIR / "best_churn_pipeline.joblib"
ALL_MODELS_PATH: Path = MODELS_DIR / "all_trained_pipelines.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
EVALUATION_RESULTS_PATH: Path = REPORTS_DIR / "model_evaluation_results.json"
SHAP_SUMMARY_PATH: Path = REPORTS_DIR / "shap_global_importance.json"
SHAP_BACKGROUND_PATH: Path = MODELS_DIR / "shap_background.joblib"

# Official dataset source reference
KAGGLE_DATASET_URL: str = "https://www.kaggle.com/datasets/blastchar/telco-customer-churn"
IBM_RAW_CSV_URL: str = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

# ---------------------------------------------------------------------------
# Schema definitions (IBM Telco Customer Churn)
# ---------------------------------------------------------------------------
ID_COLUMN: str = "customerID"
TARGET_COLUMN: str = "Churn"

REQUIRED_INPUT_COLUMNS: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

REQUIRED_FULL_COLUMNS: list[str] = [ID_COLUMN] + REQUIRED_INPUT_COLUMNS + [TARGET_COLUMN]

NUMERIC_COLUMNS: list[str] = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_COLUMNS: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

SERVICE_COLUMNS: list[str] = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

PROTECTION_SUPPORT_SERVICES: list[str] = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
]

STREAMING_SERVICES: list[str] = [
    "StreamingTV",
    "StreamingMovies",
]

VALID_CATEGORIES: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

# ---------------------------------------------------------------------------
# Modeling & evaluation settings
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
MODEL_VERSION: str = "1.0.0"

# Default risk tier thresholds (configurable in dashboard)
DEFAULT_LOW_RISK_MAX: float = 0.35
DEFAULT_HIGH_RISK_MIN: float = 0.65

# ---------------------------------------------------------------------------
# UI / Design Theme (Dark Navy & Blue Palette)
# ---------------------------------------------------------------------------
THEME: dict[str, str] = {
    "bg_primary": "#0A1120",
    "bg_secondary": "#101B33",
    "bg_card": "#13203B",
    "border": "#1F355E",
    "accent_primary": "#3B82F6",
    "accent_cyan": "#06B6D4",
    "accent_indigo": "#6366F1",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}

PLOTLY_COLORWAY: list[str] = [
    "#3B82F6",
    "#06B6D4",
    "#EF4444",
    "#10B981",
    "#F59E0B",
    "#6366F1",
    "#EC4899",
]

# Ensure required runtime directories exist
for _dir in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, DATABASE_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
