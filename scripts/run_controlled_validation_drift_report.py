"""Generate a separate Evidently report for controlled API validation."""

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
    / "controlled_validation_observations.jsonl"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evidently"

OUTPUT_PATH = (
    OUTPUT_DIR
    / "controlled_validation_data_drift_report.html"
)

TARGET_COLUMN = "churn"
ID_COLUMN = "Customer_ID"

CURRENT_MODEL_VERSION = "4"

REFERENCE_SAMPLE_SIZE = 20_000
VALIDATION_SAMPLE_SIZE = 5_000
RANDOM_STATE = 42


def load_reference_data():
    """Reproduce the existing production report's reference sample."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Reference dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    feature_data = data.drop(
        columns=[TARGET_COLUMN, ID_COLUMN]
    )

    # Keep reference selection identical to the existing report.
    reference_pool = feature_data.iloc[100:].copy()

    if len(reference_pool) < REFERENCE_SAMPLE_SIZE:
        raise ValueError(
            "Not enough records for the reference sample."
        )

    reference_data = reference_pool.sample(
        n=REFERENCE_SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    if len(reference_data.columns) != 98:
        raise ValueError(
            f"Expected 98 reference features, "
            f"found {len(reference_data.columns)}."
        )

    print(f"Reference sample shape: {reference_data.shape}")

    return reference_data


def load_controlled_observations(expected_columns):
    """Load exactly 5,000 valid controlled version 4 observations."""

    if not OBSERVATION_PATH.exists():
        raise FileNotFoundError(
            f"Controlled observation log not found: "
            f"{OBSERVATION_PATH}"
        )

    valid_observations = []
    skipped_wrong_version = 0
    skipped_invalid_schema = 0

    expected_columns = set(expected_columns)

    with OBSERVATION_PATH.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            if str(item.get("model_version")) != CURRENT_MODEL_VERSION:
                skipped_wrong_version += 1
                continue

            features = item.get("features")

            if (
                not isinstance(features, dict)
                or set(features.keys()) != expected_columns
            ):
                skipped_invalid_schema += 1
                continue

            valid_observations.append(item)

    print(
        f"Valid version {CURRENT_MODEL_VERSION} observations: "
        f"{len(valid_observations)}"
    )
    print(f"Skipped other model versions: {skipped_wrong_version}")
    print(f"Skipped invalid feature records: {skipped_invalid_schema}")

    if skipped_wrong_version or skipped_invalid_schema:
        raise ValueError(
            "Controlled validation log contains unexpected records. "
            "Inspect the log before generating the report."
        )

    if len(valid_observations) != VALIDATION_SAMPLE_SIZE:
        raise ValueError(
            f"Expected exactly {VALIDATION_SAMPLE_SIZE} observations, "
            f"found {len(valid_observations)}."
        )

    return valid_observations


def build_current_data(observations, reference_data):
    """Build a DataFrame with the reference feature order and types."""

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

    if current_data.isnull().any().any():
        raise ValueError(
            "Current validation data contains missing values."
        )

    print(f"Current validation sample shape: {current_data.shape}")

    return current_data


def main():
    """Generate the controlled validation drift report."""

    print("Starting controlled validation drift report...")

    print("\nLoading reference dataset...")

    reference_data = load_reference_data()

    print("\nLoading controlled API observations...")

    observations = load_controlled_observations(
        reference_data.columns
    )

    print("\nPreparing controlled validation data...")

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

    print("\nCONTROLLED VALIDATION DRIFT REPORT GENERATED")
    print(f"Model version: {CURRENT_MODEL_VERSION}")
    print(f"Reference records: {len(reference_data)}")
    print(f"Controlled API records: {len(current_data)}")
    print(f"Feature count: {len(current_data.columns)}")
    print(f"Report location: {OUTPUT_PATH}")

    print(
        "\nInterpretation note: This report compares an offline "
        "reference dataset sample against a separate offline "
        "dataset sample submitted through the deployed API. "
        "It is controlled validation, not live customer traffic."
    )


if __name__ == "__main__":
    main()
