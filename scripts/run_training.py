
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

    print(f"Training records: {len(results['X_train'])}")
    print(f"Testing records: {len(results['X_test'])}")

    print("\nTARGET DISTRIBUTION")

    print("Training:")
    print(results["y_train"].value_counts().to_dict())

    print("\nTesting:")
    print(results["y_test"].value_counts().to_dict())

    print("\nINDIVIDUAL ALGORITHM RANKING")
    print("-" * 55)

    for rank, name in enumerate(
        results["ranked_algorithms"],
        start=1,
    ):
        score = results["search_results"][name]["best_score"]

        print(f"{rank}. {name}: CV F1 = {score:.4f}")

    print("\nMODEL CANDIDATES")
    print("-" * 55)

    print(
        f"Candidate A ({results['candidate_a_name']}): "
        f"{results['candidate_a_path']}"
    )

    print(
        f"Candidate B ({results['candidate_b_name']}): "
        f"{results['candidate_b_path']}"
    )

    print("\nSTACKING BASE ALGORITHMS")
    print(results["selected_base_algorithms"])

    print("\nPreprocessing is fitted within the training pipeline.")
    print("The test dataset remains untouched during model selection.")


if __name__ == "__main__":
    main()
