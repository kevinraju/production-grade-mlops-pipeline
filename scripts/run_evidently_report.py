
"""Generate a baseline data drift report using Evidently AI."""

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

OUTPUT_DIR = PROJECT_ROOT / "reports" / "evidently"
OUTPUT_PATH = OUTPUT_DIR / "baseline_data_drift_report.html"

TARGET_COLUMN = "churn"
ID_COLUMN = "Customer_ID"

SAMPLE_SIZE = 20_000
RANDOM_STATE = 42


def main():
    """Build and save a baseline data drift report."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print("Loading customer churn dataset...")

    data = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {data.shape}")

    # Remove the target and customer identifier.
    feature_data = data.drop(
        columns=[TARGET_COLUMN, ID_COLUMN]
    )

    print(f"Feature count: {feature_data.shape[1]}")

    # Shuffle records to avoid comparing adjacent sorted records.
    shuffled_data = feature_data.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    # Create independent reference and comparison samples.
    reference_data = shuffled_data.iloc[
        :SAMPLE_SIZE
    ].copy()

    current_data = shuffled_data.iloc[
        SAMPLE_SIZE:SAMPLE_SIZE * 2
    ].copy()

    print(f"Reference sample: {reference_data.shape}")
    print(f"Comparison sample: {current_data.shape}")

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

    print("\nEvidently report generated successfully!")
    print(f"Report location: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
