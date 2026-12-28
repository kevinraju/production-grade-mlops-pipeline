"""Generate an Evidently drift report using version 4 API observations."""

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

CURRENT_MODEL_VERSION = "4"

REFERENCE_SAMPLE_SIZE = 20_000
MIN_CURRENT_ROWS = 100
RANDOM_STATE = 42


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

    # Exclude the first 100 rows used in the initial API test.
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


def load_api_observations(expected_columns):
    """Load only valid observations from the selected model version."""

    if not OBSERVATION_PATH.exists():
        raise FileNotFoundError(
            f"Feature observation log not found: {OBSERVATION_PATH}"
        )

    valid_observations = []
    skipped_wrong_version = 0
    skipped_invalid_schema = 0

    expected_columns = set(expected_columns)

    with OBSERVATION_PATH.open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            item = json.loads(line)

            # Ignore observations from other model versions.
            if str(item.get("model_version")) != CURRENT_MODEL_VERSION:
                skipped_wrong_version += 1
                continue

            features = item.get("features")

            # Ignore placeholders and incomplete feature records.
            if (
                not isinstance(features, dict)
                or set(features.keys()) != expected_columns
            ):
                skipped_invalid_schema += 1
                continue

            valid_observations.append(item)

    if len(valid_observations) < MIN_CURRENT_ROWS:
        raise ValueError(
            f"At least {MIN_CURRENT_ROWS} valid version "
            f"{CURRENT_MODEL_VERSION} observations are required. "
            f"Currently available: {len(valid_observations)}."
        )

    print(
        f"Selected model version: {CURRENT_MODEL_VERSION}"
    )
    print(
        f"Valid version {CURRENT_MODEL_VERSION} observations: "
        f"{len(valid_observations)}"
    )
    print(
        f"Skipped other model versions: {skipped_wrong_version}"
    )
    print(
        f"Skipped invalid feature records: {skipped_invalid_schema}"
    )

    return valid_observations


def build_current_data(observations, reference_data):
    """Convert API observations into a correctly typed DataFrame."""

    expected_columns = list(reference_data.columns)

    current_data = pd.DataFrame(
        [item["features"] for item in observations]
    )

    current_data = current_data[expected_columns].copy()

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
    """Generate and save the version-specific drift report."""

    print("Loading reference dataset...")

    reference_data = load_reference_data()

    print("\nLoading version 4 API observations...")

    observations = load_api_observations(
        reference_data.columns
    )

    print("\nPreparing current API data...")

    current_data = build_current_data(
        observations,
        reference_data,
    )

    print("\nGenerating Evidently data drift report...")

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

    print("\nVersion 4 drift report generated successfully!")
    print(f"Model version: {CURRENT_MODEL_VERSION}")
    print(f"Reference records: {len(reference_data)}")
    print(f"Current API records: {len(current_data)}")
    print(f"Feature count: {len(current_data.columns)}")
    print(f"Report location: {OUTPUT_PATH}")

    print(
        "\nNote: Current observations are from a controlled "
        "API validation batch using offline dataset records, "
        "not live customer traffic."
    )


if __name__ == "__main__":
    main()
