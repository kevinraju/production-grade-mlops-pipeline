
"""Execute and display the two-candidate model comparison."""

import pandas as pd

from src.model_evaluation.evaluate import evaluate_model
from src.model_training import config


def display_metrics(name, metrics):
    """Display classification metrics for one candidate."""

    print(f"\n{name}")
    print("-" * 55)

    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Precision:         {metrics['precision']:.4f}")
    print(f"Recall:            {metrics['recall']:.4f}")
    print(f"F1-score:          {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:           {metrics['roc_auc']:.4f}")
    print(f"Average Precision: {metrics['average_precision']:.4f}")
    print(f"Score type:        {metrics['score_type']}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])


def main():
    """Load the dataset and compare both trained candidates."""

    if not config.DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {config.DATA_PATH}. "
            "Run data engineering first."
        )

    print("Loading cleaned telecom churn dataset...")

    dataframe = pd.read_csv(config.DATA_PATH)

    print(f"Dataset loaded: {dataframe.shape}")

    print("\nStarting candidate comparison...")

    results = evaluate_model(dataframe)

    print("\nMODEL COMPARISON REPORT")
    print("=" * 55)

    print(f"Test records: {results['comparison']['test_records']}")

    display_metrics(
        "Candidate A - Best Individual Model",
        results["metrics_a"],
    )

    display_metrics(
        "Candidate B - Stacking Ensemble",
        results["metrics_b"],
    )

    print("\nFINAL MODEL SELECTION")
    print("=" * 55)

    print(f"Winner: {results['winner']}")
    print(f"Model artifact: {results['winner_path']}")

    print("\nCOMPARISON REPORT")
    print("-" * 55)
    print(f"Saved to: {results['report_path']}")

    print("\nCandidate evaluation completed successfully.")


if __name__ == "__main__":
    main()
