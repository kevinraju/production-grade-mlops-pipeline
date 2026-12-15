
"""Train and save the customer churn classification pipeline."""

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.feature_engineering.build_features import (
    create_features,
    create_preprocessor,
)

from src.model_training import config


def train_model(dataframe: pd.DataFrame) -> dict:
    """Split data, train the model and save the fitted pipeline."""

    # Separate model features and target.
    features = create_features(dataframe)
    target = dataframe[config.TARGET_COLUMN].astype("int64")

    # Split before fitting any preprocessing transformations.
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target if config.STRATIFY else None,
    )

    # Create preprocessing pipeline.
    preprocessor = create_preprocessor(X_train)

    # Configure baseline Random Forest.
    classifier = RandomForestClassifier(
        n_estimators=config.N_ESTIMATORS,
        max_depth=config.MAX_DEPTH,
        min_samples_split=config.MIN_SAMPLES_SPLIT,
        min_samples_leaf=config.MIN_SAMPLES_LEAF,
        class_weight=config.CLASS_WEIGHT,
        random_state=config.RANDOM_STATE,
        n_jobs=config.N_JOBS,
    )

    # Combine preprocessing and classifier.
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    # Fit preprocessing and model using training data only.
    model_pipeline.fit(X_train, y_train)

    # Create model directory and save complete pipeline.
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model_pipeline, config.MODEL_PATH)

    return {
        "model": model_pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "model_path": config.MODEL_PATH,
    }
