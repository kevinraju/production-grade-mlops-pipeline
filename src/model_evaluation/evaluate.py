
"""Evaluate and compare the two customer churn model candidates."""

import json

import joblib
import numpy as np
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


def get_positive_class_scores(model, features):
    """Get positive-class probabilities or decision scores."""

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(features)
        classes = list(model.classes_)
        positive_index = classes.index(1)
        return scores[:, positive_index], "probability"

    if hasattr(model, "decision_function"):
        scores = model.decision_function(features)
        classes = list(model.classes_)

        if classes.index(1) == 0:
            scores = -scores

        return scores, "decision_score"

    raise TypeError(
        "Model supports neither predict_proba nor decision_function."
    )


def evaluate_candidate(model, X_test, y_test, candidate_name):
    """Calculate classification metrics for one candidate."""

    predictions = model.predict(X_test)

    positive_scores, score_type = get_positive_class_scores(
        model,
        X_test,
    )

    metrics = {
        "candidate_name": candidate_name,
        "test_records": int(len(y_test)),
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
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
            roc_auc_score(y_test, positive_scores)
        ),
        "average_precision": float(
            average_precision_score(y_test, positive_scores)
        ),
        "score_type": score_type,
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["No Churn", "Churn"],
            output_dict=True,
            zero_division=0,
        ),
    }

    return metrics


def evaluate_model(dataframe: pd.DataFrame) -> dict:
    """Evaluate both saved candidates on the same test dataset."""

    required_paths = {
        "Candidate A": config.CANDIDATE_A_PATH,
        "Candidate B": config.CANDIDATE_B_PATH,
    }

    for name, path in required_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{name} model not found: {path}. "
                "Run model training first."
            )

    features = create_features(dataframe)
    target = dataframe[config.TARGET_COLUMN].astype("int64")

    # Recreate the exact stratified test split used during training.
    _, X_test, _, y_test = train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target if config.STRATIFY else None,
    )

    print("\nLoading Candidate A...")
    candidate_a = joblib.load(config.CANDIDATE_A_PATH)

    print("Loading Candidate B...")
    candidate_b = joblib.load(config.CANDIDATE_B_PATH)

    print("\nEvaluating Candidate A...")
    metrics_a = evaluate_candidate(
        candidate_a,
        X_test,
        y_test,
        config.CANDIDATE_A_NAME,
    )

    print("Evaluating Candidate B...")
    metrics_b = evaluate_candidate(
        candidate_b,
        X_test,
        y_test,
        config.CANDIDATE_B_NAME,
    )

    # Compare the candidates using test-set F1-score.
    if metrics_a["f1_score"] >= metrics_b["f1_score"]:
        winner_name = config.CANDIDATE_A_NAME
        winner_path = config.CANDIDATE_A_PATH
        winner_metrics = metrics_a
    else:
        winner_name = config.CANDIDATE_B_NAME
        winner_path = config.CANDIDATE_B_PATH
        winner_metrics = metrics_b

    # Store a portable relative path instead of a machine-specific path.
    comparison = {
        "selection_metric": "f1_score",
        "test_records": int(len(y_test)),
        "candidate_a": metrics_a,
        "candidate_b": metrics_b,
        "winner": {
            "candidate_name": winner_name,
            "model_path": f"models/{winner_path.name}",
            "f1_score": winner_metrics["f1_score"],
        },
    }

    # Save the comparison separately from the old baseline report.
    config.EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        config.COMPARISON_REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(comparison, file, indent=4)

    return {
        "comparison": comparison,
        "metrics_a": metrics_a,
        "metrics_b": metrics_b,
        "winner": winner_name,
        "winner_path": winner_path,
        "report_path": config.COMPARISON_REPORT_PATH,
    }
