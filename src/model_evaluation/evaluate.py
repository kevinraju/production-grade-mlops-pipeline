
"""Evaluate candidates using validation data and test the selected winner."""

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


def evaluate_candidate(model, X, y, candidate_name, dataset_name):
    """Calculate classification metrics for one candidate."""

    predictions = model.predict(X)

    positive_scores, score_type = get_positive_class_scores(
        model,
        X,
    )

    metrics = {
        "candidate_name": candidate_name,
        f"{dataset_name}_records": int(len(y)),
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y, positive_scores)
        ),
        "average_precision": float(
            average_precision_score(y, positive_scores)
        ),
        "score_type": score_type,
        "confusion_matrix": confusion_matrix(
            y,
            predictions,
        ).tolist(),
        "classification_report": classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=["No Churn", "Churn"],
            output_dict=True,
            zero_division=0,
        ),
    }

    return metrics


def recreate_data_splits(features, target):
    """Recreate the exact 60/20/20 split used during training."""

    X_development, X_test, y_development, y_test = train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target if config.STRATIFY else None,
    )

    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=config.RANDOM_STATE,
        stratify=y_development if config.STRATIFY else None,
    )

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    )


def evaluate_model(dataframe: pd.DataFrame) -> dict:
    """Select a candidate using validation F1 and test it once."""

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

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    ) = recreate_data_splits(features, target)

    print(f"\nTraining records:   {len(X_train)}")
    print(f"Validation records: {len(X_validation)}")
    print(f"Test records:       {len(X_test)}")

    print("\nLoading Candidate A...")
    candidate_a = joblib.load(config.CANDIDATE_A_PATH)

    print("Loading Candidate B...")
    candidate_b = joblib.load(config.CANDIDATE_B_PATH)

    # Evaluate both candidates using validation data only.
    print("\nEvaluating Candidate A on validation data...")
    metrics_a = evaluate_candidate(
        candidate_a,
        X_validation,
        y_validation,
        config.CANDIDATE_A_NAME,
        "validation",
    )

    print("Evaluating Candidate B on validation data...")
    metrics_b = evaluate_candidate(
        candidate_b,
        X_validation,
        y_validation,
        config.CANDIDATE_B_NAME,
        "validation",
    )

    print("\nVALIDATION RESULTS")
    print("=" * 55)
    print(f"Candidate A F1: {metrics_a['f1_score']:.4f}")
    print(f"Candidate B F1: {metrics_b['f1_score']:.4f}")

    # Select the winner using validation F1, never test F1.
    if metrics_a["f1_score"] >= metrics_b["f1_score"]:
        winner_name = config.CANDIDATE_A_NAME
        winner_model = candidate_a
        winner_source_path = config.CANDIDATE_A_PATH
        validation_metrics = metrics_a
    else:
        winner_name = config.CANDIDATE_B_NAME
        winner_model = candidate_b
        winner_source_path = config.CANDIDATE_B_PATH
        validation_metrics = metrics_b

    print(f"\nSelected winner: {winner_name}")
    print("Evaluating selected winner on untouched test data...")

    # Only the selected winner is evaluated on the final test set.
    test_metrics = evaluate_candidate(
        winner_model,
        X_test,
        y_test,
        winner_name,
        "test",
    )

    # Export the selected model to the canonical deployment location.
    config.MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(winner_model, config.MODEL_PATH)

    print(f"\nFinal deployment model: {config.MODEL_PATH}")

    # Build a report containing validation comparisons and
    # final test metrics for the selected winner only.
    comparison = {
        "selection_metric": "validation_f1_score",
        "validation_records": int(len(y_validation)),
        "test_records": int(len(y_test)),
        "candidate_a": metrics_a,
        "candidate_b": metrics_b,
        "winner": {
            "candidate_name": winner_name,
            "model_path": "models/telecom_churn_pipeline.joblib",
            "source_model_path": (
                f"models/{winner_source_path.name}"
            ),
            "validation_f1_score": validation_metrics["f1_score"],
            "f1_score": test_metrics["f1_score"],
            "test_metrics": test_metrics,
        },
    }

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

    print("\nFINAL TEST RESULTS")
    print("=" * 55)
    print(f"Accuracy:          {test_metrics['accuracy']:.4f}")
    print(f"Precision:         {test_metrics['precision']:.4f}")
    print(f"Recall:            {test_metrics['recall']:.4f}")
    print(f"F1-score:          {test_metrics['f1_score']:.4f}")
    print(f"ROC-AUC:           {test_metrics['roc_auc']:.4f}")
    print(
        f"Average Precision: "
        f"{test_metrics['average_precision']:.4f}"
    )

    print("\nEvaluation completed.")
    print(f"Winner: {winner_name}")
    print(f"Deployment artifact: {config.MODEL_PATH}")
    print(f"Comparison report: {config.COMPARISON_REPORT_PATH}")

    return {
        "comparison": comparison,
        "metrics_a": metrics_a,
        "metrics_b": metrics_b,
        "test_metrics": test_metrics,
        "winner": winner_name,
        "winner_path": config.MODEL_PATH,
        "report_path": config.COMPARISON_REPORT_PATH,
    }
