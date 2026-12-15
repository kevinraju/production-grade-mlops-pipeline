
"""Configuration for the customer churn model training pipeline."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset configuration
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telecom_churn_cleaned.csv"
)

TARGET_COLUMN = "churn"
ID_COLUMN = "Customer_ID"

# Dataset splitting configuration
TEST_SIZE = 0.20
RANDOM_STATE = 42
STRATIFY = True

# Model configuration
MODEL_NAME = "random_forest"
N_ESTIMATORS = 200
MAX_DEPTH = 15
MIN_SAMPLES_SPLIT = 10
MIN_SAMPLES_LEAF = 5
CLASS_WEIGHT = "balanced"
N_JOBS = -1

# Model artifact configuration
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "telecom_churn_pipeline.joblib"
