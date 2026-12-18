# Production-Grade MLOps Pipeline for Customer Churn Prediction

[![Customer Churn CI](https://github.com/kevinraju/production-grade-mlops-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/kevinraju/production-grade-mlops-pipeline/actions/workflows/ci.yml)

An end-to-end MLOps project implementing the complete machine learning lifecycle for telecom customer churn prediction, covering data ingestion, feature engineering, model development, evaluation, registration, deployment, monitoring, and continuous integration.

The project uses a telecom customer churn dataset containing **100,000 records** and a stacking ensemble model registered with MLflow.

## Architecture

The implemented pipeline consists of the following stages:

1. **Data Ingestion:** Loads the telecom customer churn dataset.
2. **Data Engineering:** Cleans and prepares the raw data for machine learning.
3. **Feature Engineering:** Transforms the cleaned dataset into model-ready features.
4. **Model Training:** Trains and compares multiple machine learning algorithms.
5. **Model Evaluation:** Evaluates candidate models using classification metrics.
6. **Model Registry:** Tracks experiments and registers the selected model using MLflow.
7. **Model Deployment:** Serves predictions through a FastAPI application.
8. **Monitoring:** Uses Prometheus and Grafana to monitor application and prediction activity.
9. **Data Drift Detection:** Uses Evidently AI to generate data drift reports.
10. **Continuous Integration:** Uses GitHub Actions to automate testing and Docker image builds.

### CI/CD Workflow

- **Continuous Integration (CI):** GitHub Actions installs development dependencies, runs automated tests, validates Docker Compose configuration, and builds the Docker image.
- **Container Deployment:** Docker Compose runs the API, Prometheus, and Grafana services locally.
- **Deployment Environment:** The application runs locally through Docker Desktop. GitHub Actions handles CI; it does not automatically deploy to a cloud environment.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Experiment Tracking | MLflow |
| API Development | FastAPI, Uvicorn |
| Model Serialization | Joblib |
| Containerization | Docker, Docker Compose |
| Monitoring | Prometheus, Grafana |
| Data Drift Detection | Evidently AI |
| Testing | Pytest |
| CI/CD | GitHub Actions, PowerShell |
| Version Control | Git, GitHub |

## Dataset and Feature Engineering

- **Domain:** Telecom Customer Churn
- **Dataset Size:** 100,000 records
- **Target Variable:** Customer churn
- **Feature Count:** 98 features used for model training.

The feature engineering stage transforms the cleaned dataset into numerical and categorical features suitable for machine learning algorithms.

The resulting feature dataset is used consistently during model training, evaluation, and prediction.

## Model Development

Multiple machine learning algorithms were trained and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- Linear Support Vector Machine (LinearSVC)

Hyperparameter tuning was performed using RandomizedSearchCV with stratified cross-validation.

Two model candidates were evaluated.

### Candidate A — Best Individual Model

XGBoost was selected as the best-performing individual model based on cross-validation results.

### Candidate B — Stacking Ensemble

The stacking ensemble combines:

- XGBoost
- Gradient Boosting
- Random Forest

Logistic Regression is used as the final estimator.

Candidate B achieved better results across the evaluated metrics and was selected for deployment.

## Model Evaluation

Both candidates were evaluated using the same held-out test dataset.

| Metric | Candidate A: XGBoost | Candidate B: Stacking |
|---|---:|---:|
| Accuracy | 63.08% | **63.26%** |
| Precision | 62.07% | **62.24%** |
| Recall | 65.55% | **65.76%** |
| F1 Score | 63.76% | **63.95%** |
| ROC-AUC | 68.50% | **68.74%** |
| Average Precision | 67.20% | **67.43%** |

**Selected Model:** Candidate B — Stacking Ensemble

The stacking ensemble achieved a modest improvement across all reported evaluation metrics and was selected as the deployment model.

## Model Registry

MLflow is used for experiment tracking and model registration.

- **Experiment Name:** `telecom-churn-classification`
- **Registered Model:** `telecom-churn-classifier`
- **Selected Model Version:** `3`
- **Model Type:** StackingClassifier
- **Model Artifact:** `models/candidate_b_stacking_ensemble.joblib`

The registered model includes the selected stacking ensemble and its evaluation metrics.

## Model Deployment

The selected model is deployed through a FastAPI application.

### Running Locally

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the API:

```powershell
uvicorn src.deployment.api:app --reload
```

The API is available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### Docker Deployment

Build and start the application services:

```powershell
docker compose up -d --build
```

Check running containers:

```powershell
docker compose ps
```

Stop the services:

```powershell
docker compose down
```

### Application Services

| Service | URL |
|---|---|
| FastAPI | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

Docker volumes preserve Prometheus and Grafana data across container replacements.

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API information |
| `/health` | GET | Application and model health status |
| `/metrics` | GET | Prometheus metrics |
| `/predict` | POST | Predict customer churn |
| `/monitoring/summary` | GET | Monitoring summary |

### Prediction Output

The prediction endpoint returns:

- Predicted customer churn class.
- Churn probability.
- Prediction confidence.

The API validates the incoming feature set before generating predictions.

## Monitoring and Observability

### Prometheus

Prometheus collects application metrics exposed by the FastAPI `/metrics` endpoint.

### Grafana

Grafana provides dashboards for monitoring prediction activity and application performance using Prometheus metrics.

### Evidently AI

Evidently AI is used to generate data drift reports by comparing reference data with production data.

Generated reports are available under:

```text
reports/evidently/
```

## Continuous Integration

GitHub Actions is configured to automate the project's CI workflow.

The workflow is defined in:

```text
.github/workflows/ci.yml
```

The workflow is triggered by:

- Pushes to the `main` branch.
- Pull requests targeting the `main` branch.

The CI pipeline performs the following steps:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs development dependencies.
4. Runs automated tests using Pytest.
5. Validates the Docker Compose configuration.
6. Builds the Docker image.

The workflow has successfully completed on GitHub Actions.

## Project Structure

```text
production-grade-mlops-pipeline/
|
|-- .github/
|   |-- workflows/
|       |-- ci.yml
|
|-- configs/
|
|-- data/
|
|-- docs/
|   |-- images/
|       |-- .gitkeep
|
|-- models/
|   |-- candidate_b_stacking_ensemble.joblib
|
|-- monitoring/
|   |-- prometheus/
|       |-- prometheus.yml
|
|-- notebooks/
|
|-- reports/
|   |-- evaluation/
|   |-- evidently/
|
|-- scripts/
|
|-- src/
|   |-- data_engineering/
|   |-- data_ingestion/
|   |-- deployment/
|   |-- feature_engineering/
|   |-- feature_store/
|   |-- model_evaluation/
|   |-- model_registry/
|   |-- model_training/
|   |-- monitoring/
|
|-- tests/
|
|-- .dockerignore
|-- .gitignore
|-- Dockerfile
|-- compose.yaml
|-- requirements-dev.txt
|-- requirements-docker.txt
|-- requirements.txt
|-- README.md
```

## Project Status

- [x] Data ingestion and preprocessing
- [x] Feature engineering
- [x] Machine learning model training
- [x] Candidate model comparison
- [x] Stacking ensemble development
- [x] Model evaluation
- [x] MLflow experiment tracking and model registration
- [x] FastAPI prediction service
- [x] Docker containerization
- [x] Docker Compose orchestration
- [x] Prometheus monitoring
- [x] Grafana dashboard
- [x] Evidently AI data drift reporting
- [x] Automated testing
- [x] GitHub Actions CI workflow

## Future Enhancements

- Automated model retraining and validation
- Advanced model performance monitoring
- Cloud-based deployment
- Further model performance optimization

## Author

**Kevin Raju**

GitHub: [kevinraju](https://github.com/kevinraju)