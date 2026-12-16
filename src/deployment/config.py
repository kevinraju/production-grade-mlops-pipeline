"""Configuration for the customer churn deployment API."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Exported from registered MLflow model version 2.
MODEL_VERSION = "2"
REGISTERED_MODEL_NAME = "telecom-churn-classifier"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "telecom_churn_classifier_v2.joblib"
)

API_TITLE = "Customer Churn Prediction API"
API_DESCRIPTION = (
    "API for predicting customer churn using a registered "
    "Random Forest model."
)
API_VERSION = "1.0.0"
