
"""Build customer churn features and preprocessing pipelines."""

from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "churn"
ID_COLUMN = "Customer_ID"


def create_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Separate model input features from identifiers and target."""

    required_columns = {TARGET_COLUMN, ID_COLUMN}
    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if dataframe[TARGET_COLUMN].isnull().any():
        raise ValueError("The churn target contains missing values.")

    if dataframe[ID_COLUMN].isnull().any():
        raise ValueError("Customer_ID contains missing values.")

    if dataframe[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate Customer_ID values detected.")

    valid_labels = {0, 1}
    actual_labels = set(dataframe[TARGET_COLUMN].unique())

    if not actual_labels.issubset(valid_labels):
        raise ValueError(
            f"Unexpected churn labels: {actual_labels}"
        )

    # Exclude customer identifiers and target from model inputs.
    features = dataframe.drop(
        columns=[ID_COLUMN, TARGET_COLUMN]
    ).copy()

    if features.empty:
        raise ValueError("No model features available.")

    return features


def create_preprocessor(
    features: pd.DataFrame,
) -> ColumnTransformer:
    """Build preprocessing pipelines based on detected column types."""

    numerical_features = features.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = features.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if not numerical_features and not categorical_features:
        raise ValueError("No supported numerical or categorical features.")

    transformers = []

    if numerical_features:
        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_features,
            )
        )

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def build_features(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, ColumnTransformer]:
    """Build features, target and an unfitted preprocessing pipeline."""

    features = create_features(dataframe)

    target = dataframe[TARGET_COLUMN].astype("int64")

    preprocessor = create_preprocessor(features)

    print("\nFEATURE ENGINEERING SUMMARY")
    print("=" * 45)
    print(f"Total customers: {len(features)}")
    print(f"Total input features: {features.shape[1]}")
    print(
        "Numerical features:",
        len(features.select_dtypes(include=["number"]).columns),
    )
    print(
        "Categorical features:",
        len(features.select_dtypes(
            include=["object", "category", "bool"]
        ).columns),
    )
    print(f"Target column: {TARGET_COLUMN}")
    print(f"Target distribution: {target.value_counts().to_dict()}")

    return features, target, preprocessor
