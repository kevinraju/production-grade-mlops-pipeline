
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Telecom_customer_churn.csv"
)

TARGET_COLUMN = "churn"
ID_COLUMN = "Customer_ID"


def load_dataset(file_path=DEFAULT_DATA_PATH):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    dataframe = pd.read_csv(file_path)

    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    if dataframe.shape[0] < 100000:
        raise ValueError(
            f"Expected at least 100,000 records, "
            f"but found {len(dataframe)}."
        )

    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(
            f"Missing target column: {TARGET_COLUMN}"
        )

    if ID_COLUMN not in dataframe.columns:
        raise ValueError(
            f"Missing customer ID column: {ID_COLUMN}"
        )

    if dataframe[ID_COLUMN].isnull().any():
        raise ValueError("Customer IDs contain missing values.")

    if dataframe[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate customer IDs detected.")

    if dataframe[TARGET_COLUMN].isnull().any():
        raise ValueError("Churn target contains missing values.")

    valid_targets = {0, 1}

    actual_targets = set(
        dataframe[TARGET_COLUMN].unique()
    )

    if not actual_targets.issubset(valid_targets):
        raise ValueError(
            f"Unexpected churn labels: {actual_targets}"
        )

    return dataframe


def print_dataset_summary(dataframe):

    print("\nDATASET INGESTION REPORT")
    print("-" * 40)

    print(f"Total records: {len(dataframe)}")
    print(f"Total columns: {len(dataframe.columns)}")

    print(
        f"Unique customers: "
        f"{dataframe[ID_COLUMN].nunique()}"
    )

    print(
        f"Missing values: "
        f"{dataframe.isnull().sum().sum()}"
    )

    print("\nChurn distribution:")
    print(dataframe[TARGET_COLUMN].value_counts())

    print("\nChurn percentages:")
    print(
        dataframe[TARGET_COLUMN]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nINGESTION COMPLETED SUCCESSFULLY")


def main():

    dataframe = load_dataset()
    print_dataset_summary(dataframe)


if __name__ == "__main__":
    main()
