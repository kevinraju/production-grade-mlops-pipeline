"""Run a controlled 5,000-record validation through the deployed API."""

import json
from pathlib import Path

import pandas as pd
import requests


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

SUMMARY_DIR = PROJECT_ROOT / "reports" / "validation"
SUMMARY_PATH = SUMMARY_DIR / "controlled_validation_summary.json"

API_URL = "http://127.0.0.1:8000"
EXPECTED_MODEL_VERSION = "4"

REFERENCE_SAMPLE_SIZE = 20_000
VALIDATION_SAMPLE_SIZE = 5_000
BATCH_SIZE = 250

REFERENCE_RANDOM_STATE = 42
VALIDATION_RANDOM_STATE = 20261228

TARGET_COLUMN = "churn"
ID_COLUMN = "Customer_ID"


def main():
    print("Starting controlled API validation...")

    # Prevent accidental duplicate observations on reruns.
    if OBSERVATION_PATH.exists():
        raise FileExistsError(
            f"Controlled observation log already exists: "
            f"{OBSERVATION_PATH}\n"
            "Inspect the existing log before deciding whether "
            "a new validation run is appropriate."
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    # Verify the deployed API and model version.
    print("\nChecking production API...")

    health_response = requests.get(
        f"{API_URL}/health",
        timeout=15,
    )
    health_response.raise_for_status()

    health = health_response.json()

    if health.get("status") != "healthy":
        raise RuntimeError("Production API is not healthy.")

    if str(health.get("model_version")) != EXPECTED_MODEL_VERSION:
        raise RuntimeError(
            f"Expected model version {EXPECTED_MODEL_VERSION}, "
            f"received {health.get('model_version')}."
        )

    print("API healthy.")
    print(f"Model version: {EXPECTED_MODEL_VERSION}")

    # Load the cleaned dataset.
    print("\nLoading cleaned dataset...")

    data = pd.read_csv(DATA_PATH)

    required_columns = {TARGET_COLUMN, ID_COLUMN}

    if not required_columns.issubset(data.columns):
        raise ValueError("Dataset is missing required columns.")

    if data.isnull().any().any():
        raise ValueError(
            "Cleaned dataset unexpectedly contains missing values."
        )

    feature_data = data.drop(
        columns=[TARGET_COLUMN, ID_COLUMN]
    )

    if len(feature_data.columns) != 98:
        raise ValueError(
            f"Expected 98 model features, "
            f"found {len(feature_data.columns)}."
        )

    # Reproduce the existing drift report's reference selection.
    reference_pool = feature_data.iloc[100:].copy()

    if len(reference_pool) < (
        REFERENCE_SAMPLE_SIZE + VALIDATION_SAMPLE_SIZE
    ):
        raise ValueError("Insufficient records for independent samples.")

    reference_indices = reference_pool.sample(
        n=REFERENCE_SAMPLE_SIZE,
        random_state=REFERENCE_RANDOM_STATE,
    ).index

    # Exclude reference records to avoid sample overlap.
    validation_pool = reference_pool.drop(
        index=reference_indices
    )

    validation_data = validation_pool.sample(
        n=VALIDATION_SAMPLE_SIZE,
        random_state=VALIDATION_RANDOM_STATE,
    ).reset_index(drop=True)

    print(f"Dataset shape: {data.shape}")
    print(f"Feature count: {len(feature_data.columns)}")
    print(f"Reference records excluded: {REFERENCE_SAMPLE_SIZE}")
    print(f"Validation records selected: {len(validation_data)}")

    total_batches = (
        VALIDATION_SAMPLE_SIZE + BATCH_SIZE - 1
    ) // BATCH_SIZE

    successful_records = 0
    batch_results = []

    # Create the dedicated observation directory.
    OBSERVATION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nSubmitting controlled validation batches...")

    for batch_number, start in enumerate(
        range(0, VALIDATION_SAMPLE_SIZE, BATCH_SIZE),
        start=1,
    ):
        batch = validation_data.iloc[
            start:start + BATCH_SIZE
        ]

        records = json.loads(
            batch.to_json(orient="records")
        )

        response = requests.post(
            f"{API_URL}/predict",
            json={
                "records": records,
                "observation_source": "controlled_validation",
            },
            timeout=120,
        )

        response.raise_for_status()
        result = response.json()

        returned_version = str(
            result.get("model_version")
        )

        returned_count = result.get("total_records")

        predictions = result.get("predictions", [])

        if returned_version != EXPECTED_MODEL_VERSION:
            raise RuntimeError(
                f"Batch {batch_number}: unexpected model version "
                f"{returned_version}."
            )

        if returned_count != len(records):
            raise RuntimeError(
                f"Batch {batch_number}: expected "
                f"{len(records)} records, received {returned_count}."
            )

        if len(predictions) != len(records):
            raise RuntimeError(
                f"Batch {batch_number}: prediction count mismatch."
            )

        successful_records += returned_count

        batch_results.append({
            "batch": batch_number,
            "records": returned_count,
            "model_version": returned_version,
        })

        print(
            f"Batch {batch_number}/{total_batches}: "
            f"{returned_count} records successful."
        )

    if successful_records != VALIDATION_SAMPLE_SIZE:
        raise RuntimeError(
            f"Expected {VALIDATION_SAMPLE_SIZE} successful records, "
            f"received {successful_records}."
        )

    # Confirm the API wrote the dedicated feature observations.
    if not OBSERVATION_PATH.exists():
        raise RuntimeError(
            "API completed predictions but the controlled "
            "observation log was not created."
        )

    with OBSERVATION_PATH.open(encoding="utf-8") as file:
        observation_count = sum(
            1 for line in file if line.strip()
        )

    if observation_count != VALIDATION_SAMPLE_SIZE:
        raise RuntimeError(
            f"Expected {VALIDATION_SAMPLE_SIZE} logged observations, "
            f"found {observation_count}."
        )

    summary = {
        "status": "SUCCESS",
        "model_name": health.get("model_name"),
        "model_version": EXPECTED_MODEL_VERSION,
        "validation_records": successful_records,
        "feature_count": len(feature_data.columns),
        "batch_size": BATCH_SIZE,
        "successful_batches": len(batch_results),
        "observation_count": observation_count,
        "observation_log": str(OBSERVATION_PATH),
        "reference_sample_size": REFERENCE_SAMPLE_SIZE,
        "reference_random_state": REFERENCE_RANDOM_STATE,
        "validation_random_state": VALIDATION_RANDOM_STATE,
        "data_source": "offline cleaned telecom churn dataset",
        "traffic_type": "controlled API validation, not live traffic",
        "batches": batch_results,
    }

    SUMMARY_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\nCONTROLLED VALIDATION SUCCESSFUL")
    print(f"Model version: {EXPECTED_MODEL_VERSION}")
    print(f"Successful batches: {len(batch_results)}")
    print(f"Successful predictions: {successful_records}")
    print(f"Logged observations: {observation_count}")
    print(f"Observation log: {OBSERVATION_PATH}")
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
