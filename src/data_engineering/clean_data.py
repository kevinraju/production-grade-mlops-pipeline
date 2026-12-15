
"""Clean and validate the 100K telecom customer churn dataset."""

from pathlib import Path

import pandas as pd

from src.data_ingestion.ingest import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telecom_churn_cleaned.csv"
)

TARGET_COLUMN = "churn"
ID_COLUMN = "Customer_ID"


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean customer data while preserving all customer records."""

    cleaned = dataframe.copy()

    original_records = len(cleaned)

    # Validate required columns.
    required_columns = {TARGET_COLUMN, ID_COLUMN}

    missing_columns = required_columns - set(cleaned.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Validate customer IDs.
    if cleaned[ID_COLUMN].isnull().any():
        raise ValueError("Customer IDs contain missing values.")

    duplicate_count = cleaned[ID_COLUMN].duplicated().sum()

    if duplicate_count:
        raise ValueError(
            f"Found {duplicate_count} duplicate customer IDs."
        )

    # Validate the target before cleaning features.
    if cleaned[TARGET_COLUMN].isnull().any():
        raise ValueError("Churn target contains missing values.")

    valid_targets = {0, 1}

    if not set(cleaned[TARGET_COLUMN].unique()).issubset(
        valid_targets
    ):
        raise ValueError("Unexpected churn labels detected.")

    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype("int64")

    # Convert object columns that contain numeric values.
    # Keep genuinely categorical columns unchanged.
    for column in cleaned.columns:
        if column in {ID_COLUMN, TARGET_COLUMN}:
            continue

        if cleaned[column].dtype == "object":
            converted = pd.to_numeric(
                cleaned[column],
                errors="coerce"
            )

            original_non_missing = cleaned[column].notna().sum()
            converted_non_missing = converted.notna().sum()

            # Convert only when every original non-missing value
            # can be interpreted as a number.
            if original_non_missing == converted_non_missing:
                cleaned[column] = converted

    # Identify numerical and categorical feature columns.
    feature_columns = [
        column for column in cleaned.columns
        if column not in {ID_COLUMN, TARGET_COLUMN}
    ]

    numeric_columns = cleaned[feature_columns].select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = cleaned[feature_columns].select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    missing_before = int(cleaned[feature_columns].isnull().sum().sum())

    # Impute numerical features with their median.
    for column in numeric_columns:
        median_value = cleaned[column].median()

        if pd.isna(median_value):
            raise ValueError(
                f"Column '{column}' contains no usable numeric values."
            )

        cleaned[column] = cleaned[column].fillna(median_value)

    # Impute categorical features with their mode.
    for column in categorical_columns:
        modes = cleaned[column].mode(dropna=True)

        if modes.empty:
            raise ValueError(
                f"Column '{column}' contains no usable categorical values."
            )

        cleaned[column] = cleaned[column].fillna(modes.iloc[0])

    # Final validation.
    remaining_missing = int(cleaned.isnull().sum().sum())

    if remaining_missing:
        raise ValueError(
            f"{remaining_missing} missing values remain."
        )

    if len(cleaned) != original_records:
        raise ValueError("Customer records were unexpectedly removed.")

    if not set(cleaned[TARGET_COLUMN].unique()).issubset(
        valid_targets
    ):
        raise ValueError("Churn labels changed unexpectedly.")

    print("\nDATA CLEANING REPORT")
    print("=" * 45)
    print(f"Original records: {original_records}")
    print(f"Duplicate customer IDs: {duplicate_count}")
    print(f"Missing feature values before cleaning: {missing_before}")
    print(f"Numerical columns processed: {len(numeric_columns)}")
    print(f"Categorical columns processed: {len(categorical_columns)}")
    print(f"Missing values after cleaning: {remaining_missing}")
    print(f"Final records: {len(cleaned)}")
    print("\nChurn distribution:")
    print(cleaned[TARGET_COLUMN].value_counts())

    return cleaned


def save_cleaned_dataset(dataframe: pd.DataFrame) -> None:
    """Save the cleaned dataset to the processed data directory."""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(OUTPUT_PATH, index=False)

    print(f"\nCleaned dataset saved to: {OUTPUT_PATH}")


def main():
    raw_dataframe = load_dataset()

    cleaned_dataframe = clean_dataset(raw_dataframe)

    save_cleaned_dataset(cleaned_dataframe)

    print("\nDATA ENGINEERING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
