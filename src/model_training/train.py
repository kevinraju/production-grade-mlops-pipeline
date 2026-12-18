
"""Train and compare individual and ensemble customer churn models."""

import joblib

from sklearn.calibration import CalibratedClassifierCV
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


def get_algorithm_config():
    """Return classifiers and hyperparameter search spaces."""

    algorithms = {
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
            "estimator": CalibratedClassifierCV(
                estimator=LinearSVC(
                    class_weight="balanced",
                    random_state=config.RANDOM_STATE,
                    max_iter=5000,
                ),
                method="sigmoid",
                cv=3,
            ),
            "parameters": {
                "classifier__estimator__C": [
                    0.01,
                    0.1,
                    1.0,
                    10.0,
                ],
                "classifier__estimator__loss": [
                    "hinge",
                    "squared_hinge",
                ],
            },
        },
    }

    return algorithms


def build_pipeline(classifier, features):
    """Create a preprocessing and classification pipeline."""

    preprocessor = create_preprocessor(features)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    return pipeline


def train_model(dataframe):
    """Train six algorithms and build two candidate models."""

    print("\nSTARTING MODEL TRAINING")
    print("=" * 55)

    # Separate input features and target.
    X = create_features(dataframe)
    y = dataframe[config.TARGET_COLUMN].astype("int64")

    # First split: 80% development data and 20% final test data.
    X_development, X_test, y_development, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y if config.STRATIFY else None,
    )

    # Second split: 75% training and 25% validation
    # within the development data.
    # Final proportions: 60% training, 20% validation, 20% test.
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_development,
        y_development,
        test_size=0.25,
        random_state=config.RANDOM_STATE,
        stratify=y_development if config.STRATIFY else None,
    )

    print(f"Total records:      {len(X)}")
    print(f"Training records:   {len(X_train)}")
    print(f"Validation records: {len(X_validation)}")
    print(f"Test records:       {len(X_test)}")

    # Cross-validation is performed only on training data.
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )

    algorithms = get_algorithm_config()

    training_results = []

    # Tune all six algorithms.
    for algorithm_name in config.ALGORITHMS:

        print("\n" + "=" * 55)
        print(f"TRAINING: {algorithm_name.upper()}")
        print("=" * 55)

        algorithm = algorithms[algorithm_name]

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

        result = {
            "algorithm": algorithm_name,
            "best_score": float(search.best_score_),
            "best_params": search.best_params_,
            "best_estimator": search.best_estimator_,
        }

        training_results.append(result)

        print(f"\nBest CV F1: {search.best_score_:.4f}")
        print(f"Best parameters: {search.best_params_}")

    # Rank individual algorithms using training CV scores.
    training_results.sort(
        key=lambda result: result["best_score"],
        reverse=True,
    )

    print("\nINDIVIDUAL MODEL RANKING")
    print("=" * 55)

    for index, result in enumerate(training_results, start=1):
        print(
            f"{index}. {result['algorithm']}: "
            f"{result['best_score']:.4f}"
        )

    # Candidate A: best individual model.
    best_individual = training_results[0]

    candidate_a = best_individual["best_estimator"]

    print("\nCANDIDATE A")
    print("=" * 55)
    print(f"Algorithm: {best_individual['algorithm']}")
    print(f"CV F1: {best_individual['best_score']:.4f}")

    # Candidate B: stacking ensemble of the top three algorithms.
    top_three = training_results[:3]

    stacking_estimators = [
        (
            result["algorithm"],
            result["best_estimator"].named_steps["classifier"],
        )
        for result in top_three
    ]

    stacking_classifier = StackingClassifier(
        estimators=stacking_estimators,
        final_estimator=LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        cv=config.STACKING_CV_FOLDS,
        stack_method="auto",
        n_jobs=1,
    )

    candidate_b = build_pipeline(
        stacking_classifier,
        X_train,
    )

    print("\nCANDIDATE B")
    print("=" * 55)
    print("Base algorithms:")

    for result in top_three:
        print(
            f"- {result['algorithm']}: "
            f"{result['best_score']:.4f}"
        )

    print("\nTraining stacking ensemble...")

    candidate_b.fit(X_train, y_train)

    # Save candidate models.
    config.MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        candidate_a,
        config.CANDIDATE_A_PATH,
    )

    joblib.dump(
        candidate_b,
        config.CANDIDATE_B_PATH,
    )

    print("\nMODEL TRAINING COMPLETED")
    print("=" * 55)
    print(f"Candidate A saved: {config.CANDIDATE_A_PATH}")
    print(f"Candidate B saved: {config.CANDIDATE_B_PATH}")

    return {
        "training_results": training_results,
        "candidate_a_path": config.CANDIDATE_A_PATH,
        "candidate_b_path": config.CANDIDATE_B_PATH,
        "candidate_a_algorithm": best_individual["algorithm"],
        "candidate_a_cv_f1": best_individual["best_score"],
        "top_three_algorithms": [
            result["algorithm"] for result in top_three
        ],
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
    }
