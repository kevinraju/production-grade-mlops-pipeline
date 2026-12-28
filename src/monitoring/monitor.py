
"""Prediction and API monitoring utilities."""

import json
from datetime import datetime, timezone
from threading import Lock

from src.monitoring.config import (
    MONITORING_DIR,
    PREDICTION_LOG_PATH,
    API_REQUEST_LOG_PATH,
    FEATURE_OBSERVATION_LOG_PATH,
    CONTROLLED_VALIDATION_LOG_PATH,
)


LOG_LOCK = Lock()


def _write_log(path, data):
    """Append one JSON record to a JSONL log."""

    MONITORING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with LOG_LOCK:
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(data) + "\n")


def record_prediction(
    prediction,
    probability_churn,
    confidence,
    latency_ms,
    model_version,
):
    """Record metadata for a successful prediction."""

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prediction": prediction,
        "probability_churn": float(probability_churn),
        "confidence": float(confidence),
        "latency_ms": float(latency_ms),
        "model_version": str(model_version),
    }

    _write_log(PREDICTION_LOG_PATH, event)


def record_feature_observation(
    features,
    model_version,
    source="dashboard",
):
    """Record input features in the appropriate observation log."""

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": str(model_version),
        "features": features,
    }

    if source == "dashboard":
        log_path = FEATURE_OBSERVATION_LOG_PATH

    elif source == "controlled_validation":
        log_path = CONTROLLED_VALIDATION_LOG_PATH

    else:
        raise ValueError(
            f"Unsupported feature observation source: {source}"
        )

    _write_log(log_path, event)


def record_api_request(
    method,
    endpoint,
    status_code,
    latency_ms,
):
    """Record API request performance metadata."""

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "method": method,
        "endpoint": endpoint,
        "status_code": int(status_code),
        "latency_ms": float(latency_ms),
    }

    _write_log(API_REQUEST_LOG_PATH, event)


def get_monitoring_summary():
    """Calculate monitoring statistics from recorded events."""

    predictions = []
    requests = []

    if PREDICTION_LOG_PATH.exists():
        with PREDICTION_LOG_PATH.open(
            encoding="utf-8"
        ) as file:
            predictions = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    if API_REQUEST_LOG_PATH.exists():
        with API_REQUEST_LOG_PATH.open(
            encoding="utf-8"
        ) as file:
            requests = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    churn_count = sum(
        item["prediction"] == "CHURN"
        for item in predictions
    )

    no_churn_count = sum(
        item["prediction"] == "NO_CHURN"
        for item in predictions
    )

    average_probability = (
        sum(
            item["probability_churn"]
            for item in predictions
        ) / len(predictions)
        if predictions else 0.0
    )

    average_confidence = (
        sum(
            item["confidence"]
            for item in predictions
        ) / len(predictions)
        if predictions else 0.0
    )

    average_prediction_latency = (
        sum(
            item["latency_ms"]
            for item in predictions
        ) / len(predictions)
        if predictions else 0.0
    )

    average_api_latency = (
        sum(
            item["latency_ms"]
            for item in requests
        ) / len(requests)
        if requests else 0.0
    )

    error_count = sum(
        item["status_code"] >= 400
        for item in requests
    )

    return {
        "total_predictions": len(predictions),
        "churn_predictions": churn_count,
        "no_churn_predictions": no_churn_count,
        "average_churn_probability": round(
            average_probability, 4
        ),
        "average_prediction_confidence": round(
            average_confidence, 4
        ),
        "average_prediction_latency_ms": round(
            average_prediction_latency, 2
        ),
        "total_api_requests": len(requests),
        "api_error_count": error_count,
        "average_api_latency_ms": round(
            average_api_latency, 2
        ),
    }
