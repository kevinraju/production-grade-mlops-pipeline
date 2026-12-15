
"""Evaluate the trained customer churn classification pipeline."""

import json

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.feature_engineering.build_features import create_features
from src.model_training import config


PROJECT_ROOT = config.PROJECT_ROOT

EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"
METRICS_PATH = EVALUATION_DIR / "metrics.json"


def evaluate_model(dataframe: pd.DataFrame) -> dict:
    """Evaluate the saved model using the original test split."""

    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {config.MODEL_PATH}. "
            "Run model training first."
        )

    # Recreate the same features and target used during training.
    features = create_features(dataframe)
    target = dataframe[config.TARGET_COLUMN].astype("int64")

    # Recreate the original stratified train/test split.
    _, X_test, _, y_test = train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target if config.STRATIFY else None,
    )

    # Load the already-fitted training pipeline.
    model = joblib.load(config.MODEL_PATH)

    # Generate predictions without fitting or modifying the model.
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    # Locate the probability column for the positive class.
    positive_class_index = list(model.classes_).index(1)
    churn_probabilities = probabilities[:, positive_class_index]

    # Calculate evaluation metrics.
    metrics = {
        "model_name": config.MODEL_NAME,
        "test_records": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, churn_probabilities)
        ),
        "average_precision": float(
            average_precision_score(y_test, churn_probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["No Churn", "Churn"],
            output_dict=True,
            zero_division=0,
        ),
    }

    # Save the evaluation report.
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    return {
        "metrics": metrics,
        "model_path": config.MODEL_PATH,
        "report_path": METRICS_PATH,
    }
