
"""FastAPI application for customer churn prediction."""

import time
from typing import Any

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi import Request
from pydantic import BaseModel, Field

from src.deployment import config
from src.monitoring.monitor import (
    record_prediction,
    record_api_request,
    get_monitoring_summary,
)


app = FastAPI(
    title=config.API_TITLE,
    description=config.API_DESCRIPTION,
    version=config.API_VERSION,
)

model = None
expected_features = []


class PredictionRequest(BaseModel):
    """Request containing one or more customer records."""

    records: list[dict[str, Any]] = Field(min_length=1)


@app.middleware("http")
async def monitor_api_requests(request: Request, call_next):
    """Measure and record every API request."""

    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        record_api_request(
            method=request.method,
            endpoint=request.url.path,
            status_code=status_code,
            latency_ms=latency_ms,
        )


@app.on_event("startup")
def load_registered_model():
    """Load the exported model from the deployment artifact."""

    global model, expected_features

    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Deployment model not found: {config.MODEL_PATH}"
        )

    model = joblib.load(config.MODEL_PATH)

    expected_features = list(model.feature_names_in_)

    if len(expected_features) != 98:
        raise RuntimeError(
            f"Expected 98 model features, "
            f"but found {len(expected_features)}."
        )

    print(f"Loaded model: {config.MODEL_PATH}")
    print(f"Model version: {config.MODEL_VERSION}")
    print(f"Expected input features: {len(expected_features)}")


@app.get("/")
def root():
    """Return basic API information."""

    return {
        "message": "Customer Churn Prediction API",
        "version": config.API_VERSION,
        "model": config.REGISTERED_MODEL_NAME,
        "model_version": config.MODEL_VERSION,
    }


@app.get("/health")
def health():
    """Check whether the API and model are ready."""

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": config.REGISTERED_MODEL_NAME,
        "model_version": config.MODEL_VERSION,
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    """Generate churn predictions for customer records."""

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    for index, record in enumerate(request.records):

        supplied_features = set(record.keys())
        required_features = set(expected_features)

        missing_features = sorted(
            required_features - supplied_features
        )

        unexpected_features = sorted(
            supplied_features - required_features
        )

        if missing_features or unexpected_features:
            raise HTTPException(
                status_code=422,
                detail={
                    "record": index,
                    "missing_features": missing_features,
                    "unexpected_features": unexpected_features,
                },
            )

    input_data = pd.DataFrame(
        request.records,
        columns=expected_features,
    )

    try:
        start_time = time.perf_counter()

        predictions = model.predict(input_data)
        probabilities = model.predict_proba(input_data)

        prediction_latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid feature values: {error}",
        ) from error

    classes = list(model.classes_)

    if 1 not in classes:
        raise RuntimeError(
            "The registered model does not contain churn class 1."
        )

    churn_index = classes.index(1)

    results = []

    for prediction, probability_row in zip(
        predictions,
        probabilities,
    ):
        probability_churn = float(
            probability_row[churn_index]
        )

        confidence = float(max(probability_row))

        prediction_label = (
            "CHURN" if int(prediction) == 1 else "NO_CHURN"
        )

        record_prediction(
            prediction=prediction_label,
            probability_churn=probability_churn,
            confidence=confidence,
            latency_ms=prediction_latency_ms,
            model_version=config.MODEL_VERSION,
        )

        results.append({
            "prediction": prediction_label,
            "churn_prediction": int(prediction),
            "probability_churn": probability_churn,
            "confidence": confidence,
        })

    return {
        "model_name": config.REGISTERED_MODEL_NAME,
        "model_version": config.MODEL_VERSION,
        "total_records": len(results),
        "predictions": results,
    }


@app.get("/monitoring/summary")
def monitoring_summary():
    """Return prediction and API monitoring statistics."""

    return get_monitoring_summary()
