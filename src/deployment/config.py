
"""Configuration for the customer churn deployment API."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Exported model from MLflow registered version 3.
MODEL_VERSION = "3"
REGISTERED_MODEL_NAME = "telecom-churn-classifier"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "candidate_b_stacking_ensemble.joblib"
)

API_TITLE = "Customer Churn Prediction API"
API_DESCRIPTION = (
    "API for predicting customer churn using the registered "
    "version 3 stacking ensemble model."
)
API_VERSION = "1.0.0"
