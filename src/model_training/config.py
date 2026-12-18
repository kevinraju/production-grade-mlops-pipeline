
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

# Cross-validation and hyperparameter search
CV_FOLDS = 3
SEARCH_ITERATIONS = 5
SCORING_METRIC = "f1"
N_JOBS = -1

# Algorithms to evaluate
ALGORITHMS = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "xgboost",
    "svm",
]

# Candidate model configuration
CANDIDATE_A_NAME = "best_individual_model"
CANDIDATE_B_NAME = "stacking_ensemble"

# Stacking configuration
STACKING_CV_FOLDS = 3

# Model artifact configuration
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "telecom_churn_pipeline.joblib"

CANDIDATE_A_PATH = MODEL_DIR / "candidate_a_best_individual.joblib"
CANDIDATE_B_PATH = MODEL_DIR / "candidate_b_stacking_ensemble.joblib"

# Model comparison report
EVALUATION_DIR = PROJECT_ROOT / "reports" / "evaluation"

COMPARISON_REPORT_PATH = (
    EVALUATION_DIR / "candidate_comparison.json"
)
