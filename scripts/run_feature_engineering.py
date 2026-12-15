
"""Execute and inspect the telecom churn feature engineering stage."""

from pathlib import Path

import pandas as pd

from src.feature_engineering.build_features import build_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telecom_churn_cleaned.csv"
)


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_PATH}. "
            "Run data engineering first."
        )

    dataframe = pd.read_csv(INPUT_PATH)

    features, target, preprocessor = build_features(dataframe)

    numerical_count = len(
        features.select_dtypes(include=["number"]).columns
    )

    categorical_count = len(
        features.select_dtypes(
            include=["object", "category", "bool"]
        ).columns
    )

    print("\nFEATURE ENGINEERING REPORT")
    print("=" * 45)

    print(f"Customer records: {len(features)}")
    print(f"Model input features: {features.shape[1]}")
    print(f"Target records: {len(target)}")

    print("\nFEATURE TYPES")
    print("-" * 45)

    print(f"Numerical features: {numerical_count}")
    print(f"Categorical features: {categorical_count}")

    print("\nTARGET DISTRIBUTION")
    print("-" * 45)

    print(
        target.value_counts()
        .rename(index={0: "No churn", 1: "Churn"})
        .to_string()
    )

    print("\nPREPROCESSING CONFIGURATION")
    print("-" * 45)

    print("Numerical transformation:")
    print("Median imputation + StandardScaler")

    print("\nCategorical transformation:")
    print("Most frequent imputation + OneHotEncoder")

    print("\nUnknown categories: Ignored")
    print("Customer_ID excluded from model inputs")
    print("Churn retained as the target")

    print("\nPreprocessor created but not fitted.")
    print("It will be fitted on training data only.")

    print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
