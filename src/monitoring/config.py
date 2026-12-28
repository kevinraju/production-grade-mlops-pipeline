
"""Configuration for model monitoring."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MONITORING_DIR = (
    PROJECT_ROOT
    / "reports"
    / "monitoring"
)

PREDICTION_LOG_PATH = (
    MONITORING_DIR
    / "predictions.jsonl"
)

API_REQUEST_LOG_PATH = (
    MONITORING_DIR
    / "api_requests.jsonl"
)

FEATURE_OBSERVATION_LOG_PATH = (
    MONITORING_DIR
    / "feature_observations.jsonl"
)

CONTROLLED_VALIDATION_LOG_PATH = (
    MONITORING_DIR
    / "controlled_validation_observations.jsonl"
)
