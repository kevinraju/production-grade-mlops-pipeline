
"""Generate an Evidently data drift report from API observations."""

import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telecom_churn_cleaned.csv"
)

OBSERVATION_PATH = (
    PROJECT_ROOT
    / "reports"
    / "monitoring"
    / "feature_observations.jsonl"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evidently"

OUTPUT_PATH = (
    OUTPUT_DIR
    / "production_data_drift_report.html"
)

TARGET_COLUMN = "churn"
ID_COLUMN = "Customer_ID"

REFERENCE_SAMPLE_SIZE = 20_000
MIN_CURRENT_ROWS = 100
RANDOM_STATE = 42


def load_api_observations():
    """Load feature observations recorded by the prediction API."""

    if not OBSERVATION_PATH.exists():
        raise FileNotFoundError(
            f"Feature observation log not found: {OBSERVATION_PATH}"
        )

    observations = []

    with OBSERVATION_PATH.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                observations.append(json.loads(line))

    if len(observations) < MIN_CURRENT_ROWS:
        raise ValueError(
            f"At least {MIN_CURRENT_ROWS} observations are required. "
            f"Currently available: {len(observations)}."
        )

    print(f"Total API observations loaded: {len(observations)}")

    return observations


def load_reference_data():
    """Load a reference sample from the cleaned dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Reference dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    feature_data = data.drop(
        columns=[TARGET_COLUMN, ID_COLUMN]
    )

    # Exclude the first 100 rows used in our initial API test.
    reference_pool = feature_data.iloc[100:].copy()

    if len(reference_pool) < REFERENCE_SAMPLE_SIZE:
        raise ValueError(
            "Not enough records available for the reference sample."
        )

    reference_data = reference_pool.sample(
        n=REFERENCE_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    print(f"Reference sample shape: {reference_data.shape}")

    return reference_data


def build_current_data(observations, reference_data):
    """Convert logged API observations into a feature DataFrame."""

    current_data = pd.DataFrame(
        [item["features"] for item in observations]
    )

    expected_columns = list(reference_data.columns)

    missing_columns = sorted(
        set(expected_columns) - set(current_data.columns)
    )

    unexpected_columns = sorted(
        set(current_data.columns) - set(expected_columns)
    )

    if missing_columns or unexpected_columns:
        raise ValueError(
            f"Feature mismatch. Missing: {missing_columns}; "
            f"Unexpected: {unexpected_columns}"
        )

    current_data = current_data[expected_columns].copy()

    # Match reference feature types before comparison.
    for column in expected_columns:
        if pd.api.types.is_numeric_dtype(reference_data[column]):
            current_data[column] = pd.to_numeric(
                current_data[column],
                errors="raise",
            )
        else:
            current_data[column] = current_data[column].astype(
                reference_data[column].dtype
            )

    print(f"Current API sample shape: {current_data.shape}")

    return current_data


def main():
    """Generate and save the production data drift report."""

    print("Loading API feature observations...")

    observations = load_api_observations()

    print("\nLoading reference dataset...")

    reference_data = load_reference_data()

    print("\nPreparing current API data...")

    current_data = build_current_data(
        observations,
        reference_data,
    )

    print("\nGenerating Evidently production drift report...")

    report = Report(
        metrics=[
            DataDriftPreset(),
        ]
    )

    result = report.run(
        reference_data=reference_data,
        current_data=current_data,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.save_html(str(OUTPUT_PATH))

    print("\nProduction drift report generated successfully!")
    print(f"Reference records: {len(reference_data)}")
    print(f"Current API records: {len(current_data)}")
    print(f"Feature count: {len(current_data.columns)}")
    print(f"Report location: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
