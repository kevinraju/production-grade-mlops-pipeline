
"""Configuration for the customer churn deployment API."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# MLflow registered model details.
REGISTERED_MODEL_NAME = "telecom-churn-classifier"

# Can be overridden when deploying a newly registered version.
MODEL_VERSION = os.getenv("MODEL_VERSION", "3")

# Canonical artifact containing the winner selected during evaluation.
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "telecom_churn_pipeline.joblib"
)

API_TITLE = "Customer Churn Prediction API"
API_DESCRIPTION = (
    "API for predicting customer churn using the "
    "selected and registered machine learning model."
)

API_VERSION = "1.0.0"
