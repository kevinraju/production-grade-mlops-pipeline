
"""Register the selected customer churn model using MLflow."""

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.feature_engineering.build_features import create_features
from src.model_registry import config


def register_model() -> dict:
    """Register the validation-selected model and log final test metrics."""

    if not config.EVALUATION_REPORT_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: "
            f"{config.EVALUATION_REPORT_PATH}"
        )

    if not config.DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {config.DATA_PATH}"
        )

    # Read the evaluation report.
    with open(
        config.EVALUATION_REPORT_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    winner = report["winner"]
    candidate_name = winner["candidate_name"]

    # Resolve the deployment artifact relative to the project root.
    model_path = Path(winner["model_path"])

    if not model_path.is_absolute():
        model_path = config.PROJECT_ROOT / model_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"Winning model artifact not found: {model_path}"
        )

    # Retrieve validation metrics for the selected candidate.
    if candidate_name == "stacking_ensemble":
        validation_metrics = report["candidate_b"]

    elif candidate_name == "best_individual_model":
        validation_metrics = report["candidate_a"]

    else:
        raise ValueError(
            f"Unknown winning candidate: {candidate_name}"
        )

    # Final test metrics belong only to the selected winner.
    test_metrics = winner["test_metrics"]

    # Load the selected model and dataset.
    print(f"Selected candidate: {candidate_name}")
    print(f"Loading deployment model: {model_path}")

    model = joblib.load(model_path)

    dataframe = pd.read_csv(config.DATA_PATH)
    features = create_features(dataframe)

    # Create an example for MLflow model signature.
    input_example = features.head(5).copy()

    integer_columns = input_example.select_dtypes(
        include=["integer"]
    ).columns

    input_example[integer_columns] = (
        input_example[integer_columns].astype("float64")
    )

    predictions = model.predict(input_example)
    signature = infer_signature(input_example, predictions)

    # Identify the final estimator in the pipeline.
    final_estimator = model.steps[-1][1]
    model_type = type(final_estimator).__name__

    base_estimators = getattr(
        final_estimator,
        "estimators",
        [],
    )

    base_algorithm_names = [
        name for name, _ in base_estimators
    ]

    # Configure MLflow.
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    print("Starting MLflow registration...")

    with mlflow.start_run(
        run_name=f"customer-churn-{candidate_name}"
    ) as run:

        # Log model metadata and dataset split information.
        mlflow.log_params({
            "selected_candidate": candidate_name,
            "model_type": model_type,
            "base_algorithms": ", ".join(base_algorithm_names),
            "training_records": report.get("training_records", "not_recorded"),
            "validation_records": report["validation_records"],
            "test_records": report["test_records"],
            "selection_metric": report["selection_metric"],
            "model_artifact": model_path.name,
        })

        # Log validation metrics separately.
        validation_metric_names = [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "average_precision",
        ]

        mlflow.log_metrics({
            f"validation_{name}": validation_metrics[name]
            for name in validation_metric_names
        })

        # Log final test metrics separately.
        test_metric_names = [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "average_precision",
        ]

        mlflow.log_metrics({
            f"test_{name}": test_metrics[name]
            for name in test_metric_names
        })

        # Preserve the complete comparison report.
        mlflow.log_artifact(
            str(config.EVALUATION_REPORT_PATH),
            artifact_path="evaluation",
        )

        # Log and register the selected deployment model.
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="selected_churn_model",
            signature=signature,
            input_example=input_example,
            registered_model_name=config.REGISTERED_MODEL_NAME,
        )

        run_id = run.info.run_id

    # Retrieve the newly registered model version.
    client = MlflowClient(
        tracking_uri=config.MLFLOW_TRACKING_URI
    )

    versions = client.search_model_versions(
        f"name='{config.REGISTERED_MODEL_NAME}'"
    )

    if not versions:
        raise RuntimeError(
            "MLflow did not return any registered model versions."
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
        "selected_candidate": candidate_name,
        "validation_f1_score": validation_metrics["f1_score"],
        "test_f1_score": test_metrics["f1_score"],
        "f1_score": test_metrics["f1_score"],
    }
