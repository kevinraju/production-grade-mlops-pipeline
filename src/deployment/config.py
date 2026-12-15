
"""Configuration for the customer churn deployment API."""

from src.model_registry.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)

# Load a specific registered model version.
MODEL_VERSION = "2"

MODEL_URI = (
    f"models:/{REGISTERED_MODEL_NAME}/{MODEL_VERSION}"
)

API_TITLE = "Customer Churn Prediction API"
API_DESCRIPTION = (
    "API for predicting customer churn using a registered "
    "Random Forest model."
)
API_VERSION = "1.0.0"
