
"""Configuration for the MLflow model registry."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# MLflow tracking database
TRACKING_DB_PATH = PROJECT_ROOT / "mlflow.db"

MLFLOW_TRACKING_URI = (
    f"sqlite:///{TRACKING_DB_PATH.as_posix()}"
)

# Experiment configuration
EXPERIMENT_NAME = "telecom-churn-classification"

# Registered model configuration
REGISTERED_MODEL_NAME = "telecom-churn-classifier"

# Cleaned training dataset
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telecom_churn_cleaned.csv"
)

# Existing trained model
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "telecom_churn_pipeline.joblib"
)

# Existing evaluation report
METRICS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "evaluation"
    / "metrics.json"
)
