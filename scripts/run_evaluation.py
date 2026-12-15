
"""Execute and display the customer churn model evaluation."""

import json

import pandas as pd

from src.model_evaluation.evaluate import evaluate_model
from src.model_training import config


def main():

    if not config.DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {config.DATA_PATH}. "
            "Run data engineering first."
        )

    print("Loading cleaned telecom churn dataset...")

    dataframe = pd.read_csv(config.DATA_PATH)

    print(f"Dataset loaded: {dataframe.shape}")

    print("\nStarting model evaluation...")

    results = evaluate_model(dataframe)
    metrics = results["metrics"]

    print("\nMODEL EVALUATION REPORT")
    print("=" * 45)

    print(f"Model: {metrics['model_name']}")
    print(f"Test records: {metrics['test_records']}")

    print("\nCLASSIFICATION METRICS")
    print("-" * 45)

    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Precision:         {metrics['precision']:.4f}")
    print(f"Recall:            {metrics['recall']:.4f}")
    print(f"F1-score:          {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:           {metrics['roc_auc']:.4f}")
    print(f"Average Precision: {metrics['average_precision']:.4f}")

    print("\nCONFUSION MATRIX")
    print("-" * 45)
    print("Rows = Actual | Columns = Predicted")
    print("                 Predicted")
    print("                 No Churn   Churn")

    matrix = metrics["confusion_matrix"]

    print(f"Actual No Churn   {matrix[0][0]:8d} {matrix[0][1]:8d}")
    print(f"Actual Churn      {matrix[1][0]:8d} {matrix[1][1]:8d}")

    print("\nCLASSIFICATION REPORT")
    print("-" * 45)

    report = metrics["classification_report"]

    print(
        f"{'Class':<15}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1-score':>11}"
    )

    for class_name in ["No Churn", "Churn"]:
        values = report[class_name]

        print(
            f"{class_name:<15}"
            f"{values['precision']:>12.4f}"
            f"{values['recall']:>10.4f}"
            f"{values['f1-score']:>11.4f}"
        )

    print("\nEVALUATION ARTIFACTS")
    print("-" * 45)
    print(f"Trained model: {results['model_path']}")
    print(f"Metrics report: {results['report_path']}")

    print("\nModel evaluation completed successfully.")


if __name__ == "__main__":
    main()
