
"""Track all six individual churn algorithms in MLflow.

This is an experiment-tracking-only workflow.

Features:
- Memory-conscious float32 preprocessing.
- Resume support for completed algorithms.
- Separate MLflow run for each individual algorithm.
- No production model artifacts are overwritten.
- No models are registered.
"""

import numpy as np
import mlflow
import pandas as pd

from mlflow.tracking import MlflowClient

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)

from sklearn.preprocessing import FunctionTransformer

from src.feature_engineering.build_features import (
    create_features,
)

from src.model_training import config

from src.model_training.train import (
    build_pipeline,
    get_algorithm_config,
)

from src.model_evaluation.evaluate import (
    get_positive_class_scores,
)


def to_float32(values):
    """Convert transformed numerical data to float32."""
    return values.astype(np.float32, copy=False)


def build_memory_efficient_pipeline(classifier, features):
    """Build the existing pipeline with memory-conscious preprocessing."""

    pipeline = build_pipeline(
        classifier,
        features,
    )

    preprocessor = pipeline.named_steps["preprocessor"]

    updated_transformers = []

    for name, transformer, columns in preprocessor.transformers:

        if name == "numerical":
            # Keep numerical preprocessing in float32.
            transformer.steps.append(
                (
                    "float32",
                    FunctionTransformer(
                        to_float32,
                        validate=False,
                    ),
                )
            )

        elif name == "categorical":
            # Make one-hot encoded values float32 as well.
            transformer.set_params(
                encoder__dtype=np.float32
            )

        updated_transformers.append(
            (name, transformer, columns)
        )

    preprocessor.transformers = updated_transformers

    return pipeline


def recreate_data_splits(dataframe):
    """Recreate the original 60/20/20 training split."""

    X = create_features(dataframe)

    y = dataframe[
        config.TARGET_COLUMN
    ].astype("int64")

    X_development, X_test, y_development, y_test = (
        train_test_split(
            X,
            y,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y if config.STRATIFY else None,
        )
    )

    X_train, X_validation, y_train, y_validation = (
        train_test_split(
            X_development,
            y_development,
            test_size=0.25,
            random_state=config.RANDOM_STATE,
            stratify=y_development if config.STRATIFY else None,
        )
    )

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        len(X_test),
    )


def calculate_validation_metrics(model, X, y):
    """Calculate validation metrics without using the test set."""

    predictions = model.predict(X)

    positive_scores, _ = get_positive_class_scores(
        model,
        X,
    )

    return {
        "validation_accuracy": float(
            accuracy_score(y, predictions)
        ),
        "validation_precision": float(
            precision_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "validation_recall": float(
            recall_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "validation_f1_score": float(
            f1_score(
                y,
                predictions,
                zero_division=0,
            )
        ),
        "validation_roc_auc": float(
            roc_auc_score(
                y,
                positive_scores,
            )
        ),
        "validation_average_precision": float(
            average_precision_score(
                y,
                positive_scores,
            )
        ),
    }


def get_completed_algorithms(client, experiment_id):
    """Find algorithms with successful individual MLflow runs."""

    existing_runs = client.search_runs(
        experiment_ids=[experiment_id],
        max_results=1000,
    )

    completed_algorithms = set()

    for run in existing_runs:

        if run.info.status != "FINISHED":
            continue

        if (
            run.data.tags.get("run_category")
            != "individual_algorithm"
        ):
            continue

        algorithm_name = run.data.tags.get("algorithm")

        if algorithm_name:
            completed_algorithms.add(algorithm_name)

    return completed_algorithms


def main():
    """Train and log the six individual algorithm experiments."""

    if not config.DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {config.DATA_PATH}"
        )

    print("Loading cleaned telecom churn dataset...")

    dataframe = pd.read_csv(config.DATA_PATH)

    print("Dataset shape:", dataframe.shape)

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        test_records,
    ) = recreate_data_splits(dataframe)

    print("\nDATA SPLIT")
    print("=" * 55)
    print("Training records:", len(X_train))
    print("Validation records:", len(X_validation))
    print("Reserved test records:", test_records)

    # Connect to the existing MLflow database.
    tracking_uri = (
        "sqlite:///"
        + str(
            (config.PROJECT_ROOT / "mlflow.db").as_posix()
        )
    )

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.set_experiment(
        "telecom-churn-classification"
    )

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    # Detect successfully completed individual experiments.
    completed_algorithms = get_completed_algorithms(
        client,
        experiment.experiment_id,
    )

    print("\nALREADY COMPLETED ALGORITHMS")
    print("=" * 55)

    if completed_algorithms:
        for name in sorted(completed_algorithms):
            print("-", name)
    else:
        print("No completed individual experiments found.")

    # Retrieve the six algorithm configurations.
    algorithms = get_algorithm_config()

    # Recreate the same cross-validation configuration.
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )

    print("\nSTARTING INDIVIDUAL MLFLOW EXPERIMENTS")
    print("=" * 55)

    for algorithm_name in config.ALGORITHMS:

        # Skip algorithms that already have successful runs.
        if algorithm_name in completed_algorithms:

            print(
                f"\nSkipping {algorithm_name}: "
                "successful MLflow run already exists."
            )

            continue

        print(
            f"\nTraining: {algorithm_name.upper()}"
        )

        algorithm = algorithms[algorithm_name]

        # Build a memory-conscious version of the pipeline.
        pipeline = build_memory_efficient_pipeline(
            algorithm["estimator"],
            X_train,
        )

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=algorithm["parameters"],
            n_iter=config.SEARCH_ITERATIONS,
            scoring=config.SCORING_METRIC,
            cv=cv,
            refit=True,
            random_state=config.RANDOM_STATE,
            n_jobs=1,
            verbose=1,
            error_score="raise",
        )

        # Create one independent MLflow run per algorithm.
        with mlflow.start_run(
            experiment_id=experiment.experiment_id,
            run_name=f"individual-{algorithm_name}",
        ):

            mlflow.set_tags({
                "run_category": "individual_algorithm",
                "algorithm": algorithm_name,
                "tracking_only": "true",
                "production_registration": "false",
                "preprocessing_dtype": "float32",
            })

            print(
                "Starting hyperparameter search..."
            )

            # Train using training data only.
            search.fit(
                X_train,
                y_train,
            )

            best_model = search.best_estimator_

            # Evaluate using validation data only.
            validation_metrics = calculate_validation_metrics(
                best_model,
                X_validation,
                y_validation,
            )

            # Log experiment configuration.
            mlflow.log_params({
                "algorithm": algorithm_name,
                "model_type": type(
                    algorithm["estimator"]
                ).__name__,
                "dataset": config.DATA_PATH.name,
                "training_records": len(X_train),
                "validation_records": len(X_validation),
                "reserved_test_records": test_records,
                "cv_folds": config.CV_FOLDS,
                "search_iterations": config.SEARCH_ITERATIONS,
                "scoring_metric": config.SCORING_METRIC,
                "random_state": config.RANDOM_STATE,
                "best_cv_f1": float(search.best_score_),
            })

            # Log the best hyperparameters.
            for parameter, value in search.best_params_.items():

                mlflow.log_param(
                    f"best_{parameter}",
                    str(value),
                )

            # Log cross-validation and validation metrics.
            mlflow.log_metric(
                "cv_best_f1_score",
                float(search.best_score_),
            )

            mlflow.log_metrics(
                validation_metrics
            )

            print("\nRESULTS")
            print("-" * 40)

            print(
                f"CV F1: {search.best_score_:.4f}"
            )

            print(
                "Validation F1:",
                f"{validation_metrics['validation_f1_score']:.4f}",
            )

            print(
                "Validation ROC-AUC:",
                f"{validation_metrics['validation_roc_auc']:.4f}",
            )

            print(
                "MLflow run ID:",
                mlflow.active_run().info.run_id,
            )

        # Mark the algorithm complete only after its run succeeds.
        completed_algorithms.add(algorithm_name)

    print("\n" + "=" * 55)
    print("INDIVIDUAL MLFLOW EXPERIMENTS COMPLETED")
    print("=" * 55)

    print(
        "Completed algorithms:",
        len(completed_algorithms),
        "/",
        len(config.ALGORITHMS),
    )

    for name in config.ALGORITHMS:
        if name in completed_algorithms:
            print("[COMPLETED]", name)
        else:
            print("[PENDING]", name)

    print(
        "\nMLflow experiment: telecom-churn-classification"
    )

    print(
        "Existing registered model versions were not modified."
    )


if __name__ == "__main__":
    main()
