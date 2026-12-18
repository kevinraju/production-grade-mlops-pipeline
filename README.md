# Production-Grade MLOps Pipeline for Customer Churn Prediction

[![Customer Churn CI](https://github.com/kevinraju/production-grade-mlops-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/kevinraju/production-grade-mlops-pipeline/actions/workflows/ci.yml)

An end-to-end MLOps project implementing the machine learning lifecycle for telecom customer churn prediction, covering data ingestion, data engineering, feature engineering, model development, evaluation, registration, deployment, monitoring, and continuous integration.

The project uses a telecom customer churn dataset containing **100,000 records** and a stacking ensemble model registered with MLflow.

## System Architecture

The following diagram illustrates the end-to-end architecture of the customer churn MLOps pipeline, from data ingestion and model development to deployment and production monitoring.

![System Architecture](docs/images/system-architecture.png)

The pipeline consists of the following stages:

1. **Data Ingestion:** Loads the telecom customer churn dataset.
2. **Data Engineering:** Cleans and prepares the raw data.
3. **Feature Engineering:** Prepares numerical and categorical features and preprocessing pipelines.
4. **Model Training:** Trains and compares multiple machine learning algorithms.
5. **Model Evaluation:** Evaluates candidate models using classification metrics.
6. **Model Registry:** Tracks experiments and registers the selected model using MLflow.
7. **Model Deployment:** Serves predictions through a Dockerized FastAPI application.
8. **Monitoring:** Uses Prometheus and Grafana to monitor application and prediction activity.
9. **Data Drift Detection:** Uses Evidently AI to generate baseline and production drift reports.
10. **Continuous Integration:** Uses GitHub Actions to automate testing and Docker image builds.

### CI/CD and Deployment Workflow

- **Continuous Integration:** GitHub Actions installs development dependencies, runs automated tests, validates the Docker Compose configuration, and builds the Docker image.
- **Local Deployment:** A PowerShell deployment script builds the Docker image, checks a candidate container's health, and replaces the existing production container after verification.
- **Container Orchestration:** Docker Compose runs the API, Prometheus, and Grafana services locally.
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

The data engineering stage validates the dataset, handles missing values, checks identifiers and target labels, and produces a cleaned dataset.

The feature engineering module separates the target variable from the model inputs and builds preprocessing pipelines.

The preprocessing pipeline includes:

- Median imputation and standardization for numerical features.
- Most-frequent imputation and one-hot encoding for categorical features.

The preprocessing pipeline is fitted within the model training workflow to avoid fitting transformations before the training and test split.

## Model Development

Six machine learning algorithms are trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- Linear Support Vector Machine (LinearSVC)

Hyperparameter tuning is performed using `RandomizedSearchCV` with stratified cross-validation.

Two model candidates are evaluated.

### Candidate A — Best Individual Model

XGBoost was selected as the best-performing individual model based on cross-validation results.

### Candidate B — Stacking Ensemble

The stacking ensemble combines the top three base estimators:

- XGBoost
- Gradient Boosting
- Random Forest

Logistic Regression is used as the final estimator.

Candidate B achieved better results across the reported evaluation metrics and was selected for deployment.

## Model Evaluation

Both candidates are evaluated using the same held-out test dataset.

| Metric | Candidate A: XGBoost | Candidate B: Stacking |
|---|---:|---:|
| Accuracy | 63.08% | **63.26%** |
| Precision | 62.07% | **62.24%** |
| Recall | 65.55% | **65.76%** |
| F1 Score | 63.76% | **63.95%** |
| ROC-AUC | 68.50% | **68.74%** |
| Average Precision | 67.20% | **67.43%** |

**Selected Model:** Candidate B — Stacking Ensemble

The stacking ensemble achieved a modest improvement across all reported evaluation metrics and was selected as the deployment model based on its test-set F1 score.

## Model Registry

MLflow is used for experiment tracking and model registration.

- **Experiment Name:** `telecom-churn-classification`
- **Registered Model:** `telecom-churn-classifier`
- **Selected Model Version:** `3`
- **Model Type:** `StackingClassifier`
- **Model Artifact:** `models/candidate_b_stacking_ensemble.joblib`

The registration workflow reads the evaluation report, identifies the winning candidate, and registers the selected model with MLflow.

The deployment application loads the exported Joblib artifact locally rather than fetching the model directly from the MLflow registry at startup.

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

### Local Deployment Script

The project also includes a PowerShell deployment script:

```powershell
.\scripts\deploy_local.ps1
```

The script performs the following operations:

1. Checks that the required model artifact exists.
2. Verifies Docker availability.
3. Builds the Docker image.
4. Starts a candidate container on a separate port.
5. Checks candidate API health and verifies model version 3.
6. Preserves the existing production container.
7. Starts and verifies the new production container.
8. Restores the previous container if deployment fails.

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

The project implements application-level monitoring using JSONL logs and Prometheus metrics.

### Application Monitoring

The API records:

- Prediction results and churn probabilities.
- Prediction confidence and latency.
- API request methods, endpoints, response status codes, and latency.
- Feature observations used for predictions.

Monitoring data is stored under:

```text
reports/monitoring/
```

The monitoring module also generates summary statistics, including prediction counts, average confidence, request latency, and API errors.

### Prometheus

Prometheus collects application metrics exposed by the FastAPI `/metrics` endpoint.

The metrics include:

- API request counts.
- API error counts.
- API request duration.
- Churn prediction counts.
- Prediction processing duration.

Prometheus is configured to scrape the API every five seconds.

### Grafana

Grafana provides dashboards for visualizing application performance and prediction activity using Prometheus metrics.

### Evidently AI

Evidently AI is used for data drift detection through two separate workflows.

**Baseline Data Drift Report**

- Uses the cleaned customer churn dataset.
- Removes the target and customer identifier columns.
- Creates independent reference and comparison samples.
- Generates an HTML data drift report.

**Production Data Drift Report**

- Uses the cleaned dataset as reference data.
- Loads feature observations recorded by the prediction API.
- Compares reference features against actual API observations.
- Generates an HTML production drift report.

Generated reports are available under:

```text
reports/evidently/
```

### Monitoring Reports

A separate monitoring script generates a JSON summary from the recorded monitoring logs:

```powershell
python scripts/run_monitoring_report.py
```

## Continuous Integration

GitHub Actions automates the project's CI workflow.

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
- [x] System architecture documentation

## Future Enhancements

- Automated model retraining and validation.
- Advanced model performance monitoring.
- Cloud-based deployment.
- Further model performance optimization.
- Persistent storage for production API monitoring logs.

## Author

**Kevin Raju**

GitHub: [kevinraju](https://github.com/kevinraju)