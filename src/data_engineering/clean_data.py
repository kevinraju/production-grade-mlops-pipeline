
"""Clean and validate the Telco customer churn dataset."""

from pathlib import Path

import pandas as pd

from src.data_ingestion.ingest import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "telco_churn_cleaned.csv"
)


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean customer records without modifying the original dataset."""

    cleaned = dataframe.copy()

    # Convert TotalCharges to numeric.
    # Invalid or whitespace-only values become NaN.
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"],
        errors="coerce"
    )

    missing_before = cleaned["TotalCharges"].isna().sum()

    # Replace missing values with the median of valid TotalCharges.
    median_total_charges = cleaned["TotalCharges"].median()

    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(
        median_total_charges
    )

    # Convert numeric columns to appropriate data types.
    cleaned["tenure"] = pd.to_numeric(
        cleaned["tenure"], errors="raise"
    ).astype("int64")

    cleaned["SeniorCitizen"] = pd.to_numeric(
        cleaned["SeniorCitizen"], errors="raise"
    ).astype("int64")

    cleaned["MonthlyCharges"] = pd.to_numeric(
        cleaned["MonthlyCharges"], errors="raise"
    )

    # Check for duplicate customer records.
    duplicate_count = cleaned["customerID"].duplicated().sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate customer IDs."
        )

    # Validate numeric ranges.
    if not cleaned["tenure"].between(0, 72).all():
        raise ValueError("Invalid tenure values detected.")

    if (cleaned["MonthlyCharges"] < 0).any():
        raise ValueError("Negative MonthlyCharges detected.")

    if (cleaned["TotalCharges"] < 0).any():
        raise ValueError("Negative TotalCharges detected.")

    # Validate the churn target.
    if not set(cleaned["Churn"].unique()).issubset({"Yes", "No"}):
        raise ValueError("Unexpected churn labels detected.")

    # Ensure missing values have been handled.
    if cleaned.isnull().any().any():
        raise ValueError("Missing values remain after cleaning.")

    print("\nDATA CLEANING REPORT")
    print("=" * 40)
    print(f"Original records: {len(dataframe)}")
    print(f"Duplicate customer IDs: {duplicate_count}")
    print(f"Missing TotalCharges before cleaning: {missing_before}")
    print(f"Median TotalCharges used: {median_total_charges:.2f}")
    print(
        "Missing values after cleaning:",
        cleaned.isnull().sum().sum()
    )
    print(f"Final records: {len(cleaned)}")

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
