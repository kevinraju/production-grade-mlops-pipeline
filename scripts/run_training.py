
"""Execute the multi-algorithm customer churn training pipeline."""

import pandas as pd

from src.model_training import config
from src.model_training.train import train_model


def main():
    """Load the dataset and train both model candidates."""

    if not config.DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {config.DATA_PATH}. "
            "Run data engineering first."
        )

    print("Loading cleaned telecom churn dataset...")

    dataframe = pd.read_csv(config.DATA_PATH)

    print(f"Dataset loaded: {dataframe.shape}")

    print("\nStarting multi-algorithm model training...")

    results = train_model(dataframe)

    print("\nMODEL TRAINING REPORT")
    print("=" * 55)

    print(f"Training records:   {len(results['X_train'])}")
    print(f"Validation records: {len(results['X_validation'])}")
    print(f"Testing records:    {len(results['X_test'])}")

    print("\nTARGET DISTRIBUTION")
    print("-" * 55)

    print("Training:")
    print(results["y_train"].value_counts().to_dict())

    print("\nValidation:")
    print(results["y_validation"].value_counts().to_dict())

    print("\nTesting:")
    print(results["y_test"].value_counts().to_dict())

    print("\nINDIVIDUAL ALGORITHM RANKING")
    print("-" * 55)

    for rank, result in enumerate(
        results["training_results"],
        start=1,
    ):
        print(
            f"{rank}. {result['algorithm']}: "
            f"CV F1 = {result['best_score']:.4f}"
        )

    print("\nMODEL CANDIDATES")
    print("-" * 55)

    print(
        f"Candidate A ({results['candidate_a_algorithm']}): "
        f"{results['candidate_a_path']}"
    )

    print(
        f"Candidate B ({config.CANDIDATE_B_NAME}): "
        f"{results['candidate_b_path']}"
    )

    print("\nSTACKING BASE ALGORITHMS")
    print("-" * 55)
    print(results["top_three_algorithms"])

    print("\nBEST INDIVIDUAL MODEL")
    print("-" * 55)
    print(f"Algorithm: {results['candidate_a_algorithm']}")
    print(f"CV F1: {results['candidate_a_cv_f1']:.4f}")

    print("\nPreprocessing is fitted within the training pipeline.")
    print("Hyperparameter tuning uses training data only.")
    print("Validation data is reserved for candidate selection.")
    print("The final test dataset remains untouched during training.")

    print("\nTraining runner completed successfully.")


if __name__ == "__main__":
    main()
