
"""Execute the customer churn model training pipeline."""

import pandas as pd

from src.model_training.train import train_model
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

    print("\nStarting model training...")

    results = train_model(dataframe)

    print("\nMODEL TRAINING REPORT")
    print("=" * 45)

    print(f"Model: {config.MODEL_NAME}")
    print(f"Training records: {len(results['X_train'])}")
    print(f"Testing records: {len(results['X_test'])}")

    print("\nTARGET DISTRIBUTION")

    print("Training:")
    print(results["y_train"].value_counts().to_dict())

    print("\nTesting:")
    print(results["y_test"].value_counts().to_dict())

    print("\nMODEL ARTIFACT")
    print("-" * 45)

    print(f"Saved pipeline: {results['model_path']}")

    print("\nPreprocessing fitted on training data only.")
    print("Random Forest training completed successfully.")


if __name__ == "__main__":
    main()
