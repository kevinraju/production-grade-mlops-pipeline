
"""Automated tests for the customer churn prediction API."""

import numpy as np
import pytest

from fastapi.testclient import TestClient

from src.deployment import api


@pytest.fixture
def mock_api(monkeypatch):
    """Configure the API with a lightweight mock model."""

    class MockModel:
        feature_names_in_ = np.array(
            [f"feature_{i}" for i in range(98)]
        )
        classes_ = np.array([0, 1])

        def predict(self, data):
            return np.array([1] * len(data))

        def predict_proba(self, data):
            return np.array(
                [[0.35, 0.65] for _ in range(len(data))]
            )

    api.model = MockModel()
    api.expected_features = list(
        api.model.feature_names_in_
    )

    # Prevent tests from writing to real monitoring logs.
    monkeypatch.setattr(
        api,
        "record_prediction",
        lambda **kwargs: None,
    )

    monkeypatch.setattr(
        api,
        "record_api_request",
        lambda **kwargs: None,
    )

    # Prevent synthetic test features from contaminating
    # the real Evidently feature observation log.
    monkeypatch.setattr(
        api,
        "record_feature_observation",
        lambda **kwargs: None,
    )

    monkeypatch.setattr(
        api,
        "get_monitoring_summary",
        lambda: {
            "total_predictions": 1,
            "churn_predictions": 1,
            "no_churn_predictions": 0,
        },
    )

    return TestClient(api.app)


def create_valid_record():
    """Create a customer record containing all 98 features."""

    return {
        f"feature_{i}": 1
        for i in range(98)
    }


def test_root_endpoint(mock_api):
    response = mock_api.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == (
        "Customer Churn Prediction API"
    )
    assert response.json()["model_version"] == "4"


def test_health_endpoint(mock_api):
    response = mock_api.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_health_when_model_not_loaded(mock_api, monkeypatch):
    monkeypatch.setattr(api, "model", None)

    response = mock_api.get("/health")

    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not loaded."


def test_successful_prediction(mock_api):
    response = mock_api.post(
        "/predict",
        json={
            "records": [create_valid_record()]
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["model_name"] == (
        "telecom-churn-classifier"
    )
    assert result["model_version"] == "4"
    assert result["total_records"] == 1

    prediction = result["predictions"][0]

    assert prediction["prediction"] == "CHURN"
    assert prediction["churn_prediction"] == 1
    assert prediction["probability_churn"] == 0.65
    assert prediction["confidence"] == 0.65


def test_prediction_rejects_missing_features(mock_api):
    record = create_valid_record()
    del record["feature_0"]

    response = mock_api.post(
        "/predict",
        json={"records": [record]},
    )

    assert response.status_code == 422
    assert "feature_0" in (
        response.json()["detail"]["missing_features"]
    )


def test_prediction_rejects_unexpected_features(mock_api):
    record = create_valid_record()
    record["unexpected_feature"] = 10

    response = mock_api.post(
        "/predict",
        json={"records": [record]},
    )

    assert response.status_code == 422
    assert "unexpected_feature" in (
        response.json()["detail"]["unexpected_features"]
    )


def test_prediction_rejects_empty_records(mock_api):
    response = mock_api.post(
        "/predict",
        json={"records": []},
    )

    assert response.status_code == 422


def test_monitoring_summary(mock_api):
    response = mock_api.get("/monitoring/summary")

    assert response.status_code == 200
    assert response.json()["total_predictions"] == 1
    assert response.json()["churn_predictions"] == 1
