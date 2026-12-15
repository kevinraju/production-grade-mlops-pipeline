
"""Load and validate the raw Telco customer churn dataset."""

from pathlib import Path

import pandas as pd


# Project root: production-grade-mlops-pipeline/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
)

REQUIRED_COLUMNS = {
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "Contract",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
}

VALID_CHURN_VALUES = {"Yes", "No"}


def load_dataset(file_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV file and validate its structure."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # Read customer records without modifying the original CSV.
    dataframe = pd.read_csv(file_path)
    
    # Convert whitespace-only cells into proper missing values.
    dataframe = dataframe.replace(r"^\s*$", pd.NA, regex=True)

    if dataframe.empty:
        raise ValueError("The dataset contains no customer records.")

    # Ensure all expected columns are available.
    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # Validate the target labels.
    actual_labels = set(dataframe["Churn"].dropna().unique())

    if not actual_labels.issubset(VALID_CHURN_VALUES):
        raise ValueError(
            f"Unexpected churn labels: {actual_labels}"
        )

    # Customer IDs should uniquely identify records.
    if dataframe["customerID"].duplicated().any():
        raise ValueError("Duplicate customer IDs detected.")

    return dataframe


def print_dataset_summary(dataframe: pd.DataFrame) -> None:
    """Display a summary of the ingested dataset."""

    print("\nDATA INGESTION REPORT")
    print("=" * 40)

    print(f"Total records: {len(dataframe)}")
    print(f"Total columns: {len(dataframe.columns)}")

    print("\nMISSING VALUES")
    print("-" * 40)

    missing_values = dataframe.isnull().sum()
    missing_values = missing_values[missing_values > 0]

    if missing_values.empty:
        print("No missing values found.")
    else:
        print(missing_values.to_string())

    print("\nCHURN DISTRIBUTION")
    print("-" * 40)

    print(dataframe["Churn"].value_counts().to_string())

    print("\nDATA INGESTION COMPLETED SUCCESSFULLY")
