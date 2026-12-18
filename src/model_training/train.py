
"""Train and save two competing customer churn model candidates."""

import joblib
import pandas as pd

from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from xgboost import XGBClassifier

from src.feature_engineering.build_features import (
    create_features,
    create_preprocessor,
)

from src.model_training import config


def get_algorithm_configurations():
    """Return the six algorithms and their search spaces."""

    return {
        "logistic_regression": {
            "estimator": LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
            ),
            "parameters": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__solver": ["lbfgs"],
            },
        },

        "decision_tree": {
            "estimator": DecisionTreeClassifier(
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
            ),
            "parameters": {
                "classifier__max_depth": [5, 10, 15, 20, None],
                "classifier__min_samples_split": [2, 10, 20],
                "classifier__min_samples_leaf": [2, 5, 10],
            },
        },

        "random_forest": {
            "estimator": RandomForestClassifier(
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
                n_jobs=1,
            ),
            "parameters": {
                "classifier__n_estimators": [100, 200, 300],
                "classifier__max_depth": [10, 15, 20, None],
                "classifier__min_samples_split": [2, 10, 20],
                "classifier__min_samples_leaf": [2, 5, 10],
                "classifier__max_features": ["sqrt", "log2"],
            },
        },

        "gradient_boosting": {
            "estimator": GradientBoostingClassifier(
                random_state=config.RANDOM_STATE,
            ),
            "parameters": {
                "classifier__n_estimators": [100, 150, 200],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__max_depth": [2, 3, 4],
                "classifier__min_samples_leaf": [5, 10, 20],
            },
        },

        "xgboost": {
            "estimator": XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=2,
                random_state=config.RANDOM_STATE,
                verbosity=0,
            ),
            "parameters": {
                "classifier__n_estimators": [100, 200, 300],
                "classifier__max_depth": [3, 5, 7],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
                "classifier__colsample_bytree": [0.8, 1.0],
            },
        },

        "svm": {
            "estimator": LinearSVC(
                class_weight="balanced",
                random_state=config.RANDOM_STATE,
                max_iter=5000,
            ),
            "parameters": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__loss": ["hinge", "squared_hinge"],
            },
        },
    }


def build_pipeline(classifier, features):
    """Create a complete preprocessing and classification pipeline."""

    return Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(features)),
            ("classifier", classifier),
        ]
    )


def train_model(dataframe: pd.DataFrame) -> dict:
    """Tune six algorithms and train two competing model candidates."""

    print("\nCUSTOMER CHURN MODEL TRAINING")
    print("=" * 55)

    # Separate model features and target.
    features = create_features(dataframe)
    target = dataframe[config.TARGET_COLUMN].astype("int64")

    # Split before any preprocessing or model selection.
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target if config.STRATIFY else None,
    )

    print(f"Training records: {len(X_train)}")
    print(f"Test records: {len(X_test)}")
    print(f"Input features: {features.shape[1]}")

    # Stratified cross-validation for fair model selection.
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )

    algorithm_configurations = get_algorithm_configurations()

    search_results = {}
    best_estimators = {}

    # Tune every requested individual algorithm.
    for algorithm_name in config.ALGORITHMS:

        print(f"\n{'-' * 55}")
        print(f"Training algorithm: {algorithm_name}")
        print(f"{'-' * 55}")

        if algorithm_name not in algorithm_configurations:
            raise ValueError(
                f"Unknown algorithm in configuration: {algorithm_name}"
            )

        algorithm = algorithm_configurations[algorithm_name]

        pipeline = build_pipeline(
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

        search.fit(X_train, y_train)

        search_results[algorithm_name] = {
            "best_score": float(search.best_score_),
            "best_params": search.best_params_,
        }

        best_estimators[algorithm_name] = search.best_estimator_

        print(f"Best CV F1: {search.best_score_:.4f}")
        print(f"Best parameters: {search.best_params_}")

    # Rank algorithms using their cross-validation F1 scores.
    ranked_algorithms = sorted(
        search_results,
        key=lambda name: search_results[name]["best_score"],
        reverse=True,
    )

    print("\nINDIVIDUAL ALGORITHM RANKING")
    print("=" * 55)

    for rank, name in enumerate(ranked_algorithms, start=1):
        print(
            f"{rank}. {name}: "
            f"F1 = {search_results[name]['best_score']:.4f}"
        )

    # Candidate A: strongest individual algorithm.
    candidate_a_name = ranked_algorithms[0]
    candidate_a = best_estimators[candidate_a_name]

    print(f"\nCandidate A selected: {candidate_a_name}")

    # Candidate B: stacking ensemble of the three strongest
    # individual algorithms, with Logistic Regression as meta-model.
    selected_base_names = ranked_algorithms[:3]

    base_estimators = [
        (
            name,
            best_estimators[name].named_steps["classifier"],
        )
        for name in selected_base_names
    ]

    candidate_b = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(X_train)),
            (
                "classifier",
                StackingClassifier(
                    estimators=base_estimators,
                    final_estimator=LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=config.RANDOM_STATE,
                    ),
                    cv=StratifiedKFold(
                        n_splits=config.STACKING_CV_FOLDS,
                        shuffle=True,
                        random_state=config.RANDOM_STATE,
                    ),
                    stack_method="auto",
                    n_jobs=1,
                ),
            ),
        ]
    )

    print("\nTraining Candidate B: Stacking Ensemble")
    print(f"Base algorithms: {selected_base_names}")

    candidate_b.fit(X_train, y_train)

    # Save both candidates under separate filenames.
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(candidate_a, config.CANDIDATE_A_PATH)
    joblib.dump(candidate_b, config.CANDIDATE_B_PATH)

    print("\nMODEL TRAINING COMPLETED")
    print("=" * 55)
    print(f"Candidate A: {config.CANDIDATE_A_PATH}")
    print(f"Candidate B: {config.CANDIDATE_B_PATH}")

    return {
        "candidate_a": candidate_a,
        "candidate_b": candidate_b,
        "candidate_a_name": candidate_a_name,
        "candidate_b_name": config.CANDIDATE_B_NAME,
        "selected_base_algorithms": selected_base_names,
        "search_results": search_results,
        "ranked_algorithms": ranked_algorithms,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "candidate_a_path": config.CANDIDATE_A_PATH,
        "candidate_b_path": config.CANDIDATE_B_PATH,
    }
