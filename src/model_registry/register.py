
"""Register the trained customer churn model using MLflow."""

import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.feature_engineering.build_features import create_features
from src.model_registry import config


def register_model() -> dict:
    """Log and register the existing trained model."""

    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {config.MODEL_PATH}"
        )

    if not config.METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation metrics not found: {config.METRICS_PATH}"
        )

    if not config.DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {config.DATA_PATH}"
        )

    # Configure MLflow tracking.
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    # Load the existing trained model and dataset.
    model = joblib.load(config.MODEL_PATH)
    dataframe = pd.read_csv(config.DATA_PATH)
    features = create_features(dataframe)

    # Load evaluation metrics.
    with open(config.METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    # Prepare an input example with a robust numeric signature.
    input_example = features.head(5).copy()

    integer_columns = input_example.select_dtypes(
        include=["integer"]
    ).columns

    input_example[integer_columns] = (
        input_example[integer_columns].astype("float64")
    )

    predictions = model.predict(input_example)
    signature = infer_signature(input_example, predictions)

    # Log the run and register the model.
    with mlflow.start_run(
        run_name="customer-churn-random-forest"
    ) as run:

        mlflow.log_params({
            "model_type": "RandomForestClassifier",
            "n_estimators": model.named_steps[
                "classifier"
            ].n_estimators,
            "max_depth": model.named_steps[
                "classifier"
            ].max_depth,
            "test_records": metrics["test_records"],
            "random_state": 42,
        })

        metric_names = [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "average_precision",
        ]

        mlflow.log_metrics({
            name: metrics[name]
            for name in metric_names
        })

        mlflow.log_artifact(
            str(config.METRICS_PATH),
            artifact_path="evaluation",
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_pipeline",
            signature=signature,
            input_example=input_example,
            registered_model_name=config.REGISTERED_MODEL_NAME,
        )

        run_id = run.info.run_id

    # Retrieve the latest registered model version.
    client = MlflowClient(
        tracking_uri=config.MLFLOW_TRACKING_URI
    )

    versions = client.search_model_versions(
        f"name='{config.REGISTERED_MODEL_NAME}'"
    )

    latest_version = max(
        versions,
        key=lambda version: int(version.version),
    )

    return {
        "run_id": run_id,
        "model_name": config.REGISTERED_MODEL_NAME,
        "model_version": latest_version.version,
        "model_uri": model_info.model_uri,
        "tracking_uri": config.MLFLOW_TRACKING_URI,
    }
