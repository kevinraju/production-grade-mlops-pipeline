# Production-Grade MLOps Pipeline for Customer Churn Prediction

[![Customer Churn CI](https://github.com/kevinraju/production-grade-mlops-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/kevinraju/production-grade-mlops-pipeline/actions/workflows/ci.yml)

An end-to-end MLOps project implementing the machine learning lifecycle for telecom customer churn prediction, covering data ingestion, data engineering, feature engineering, model development, evaluation, registration, deployment, monitoring, and continuous integration.

The project uses a telecom customer churn dataset containing **100,000 records**, with a stacking ensemble selected through validation-based model comparison and registered using MLflow.

## System Architecture

The following diagram illustrates the end-to-end architecture of the customer churn MLOps pipeline, from data engineering and model development to deployment, monitoring, and drift analysis.

![System Architecture](docs/images/system-architecture.png)

The editable Mermaid source is available at [`docs/images/system-architecture.mmd`](docs/images/system-architecture.mmd).

The pipeline consists of the following stages:

1. **Data Ingestion:** Loads the telecom customer churn dataset.
2. **Data Engineering:** Cleans and prepares the raw data.
3. **Feature Engineering:** Prepares numerical and categorical features and preprocessing pipelines.
4. **Model Training:** Trains and tunes six machine learning algorithms.
5. **Model Evaluation:** Compares candidate models using validation metrics and evaluates the selected model on an untouched test set.
6. **Model Registry:** Tracks experiments and registers the selected model using MLflow.
7. **Model Deployment:** Serves predictions through a Dockerized FastAPI application.
8. **Monitoring:** Uses JSONL logs, Prometheus, and Grafana to monitor application and prediction activity.
9. **Data Drift Detection:** Includes Evidently AI workflows for baseline and production feature drift analysis.
10. **Continuous Integration:** Uses GitHub Actions to automate testing, Docker Compose validation, and Docker image builds.

### CI/CD and Deployment Workflow

- **Continuous Integration:** GitHub Actions installs development dependencies, runs automated tests, validates Docker Compose configuration, and builds the Docker image.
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
- **Feature Count:** 98 model input features.

The data engineering stage validates the dataset, handles missing values, checks identifiers and target labels, and produces a cleaned dataset.

The feature engineering module separates the target variable from model inputs and builds preprocessing pipelines.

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

The dataset is divided into:

| Dataset | Records |
|---|---:|
| Training | 60,000 |
| Validation | 20,000 |
| Test | 20,000 |
| **Total** | **100,000** |

Two model candidates are developed.

### Candidate A — Best Individual Model

XGBoost was selected as the best-performing individual model based on cross-validation results.

### Candidate B — Stacking Ensemble

The stacking ensemble combines three base estimators:

- XGBoost
- Gradient Boosting
- Random Forest

Logistic Regression is used as the final estimator.

Candidate A and Candidate B are compared using validation F1. Candidate B achieves the higher validation F1 and is selected for final evaluation.

## Model Evaluation

### Validation Performance Comparison

Both candidates are evaluated on the same validation dataset. Candidate selection is based on validation F1 rather than the final test results.

| Metric | Candidate A: XGBoost | Candidate B: Stacking |
|---|---:|---:|
| Accuracy | 63.66% | **63.78%** |
| Precision | 62.88% | **62.93%** |
| Recall | 65.09% | **65.52%** |
| F1 Score | 63.97% | **64.20%** |
| ROC-AUC | 69.02% | **69.12%** |
| Average Precision | 67.48% | **67.62%** |

**Selected Model:** Candidate B — Stacking Ensemble.

Candidate B achieved a validation F1 score of **0.6420**, compared with 0.6397 for Candidate A.

### Final Test Performance

After selecting Candidate B using validation results, the model is evaluated once on the untouched test dataset.

| Metric | Candidate B |
|---|---:|
| Accuracy | 63.47% |
| Precision | 62.52% |
| Recall | 65.61% |
| F1 Score | 64.03% |
| ROC-AUC | 68.96% |
| Average Precision | 67.61% |

The final test confusion matrix is:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 6,190 | 3,898 |
| Actual Churn | 3,409 | 6,503 |

The untouched test results provide an estimate of the selected model's generalization performance.

## Model Registry

MLflow is used for experiment tracking and model registration.

- **Experiment Name:** `telecom-churn-classification`
- **Registered Model:** `telecom-churn-classifier`
- **Selected Model Version:** `4`
- **Model Type:** `StackingClassifier`
- **Deployment Artifact:** `models/telecom_churn_pipeline.joblib`

The registration workflow reads the evaluation report, identifies the winning candidate, and registers the selected model with MLflow.

The deployment application loads the exported Joblib artifact locally rather than fetching the model directly from the MLflow registry at startup.

The model version is provided to the API through deployment configuration and environment variables.

## Model Deployment

The selected model is deployed through a FastAPI application packaged using Docker.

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
5. Checks candidate API health and verifies model version 4.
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

The `/predict` endpoint accepts customer records containing exactly 98 expected model features.

The response includes:

- Predicted customer churn class.
- Churn probability.
- Prediction confidence.
- Model name and version.

Example response from a verified local API request:

```json
{
  "model_name": "telecom-churn-classifier",
  "model_version": "4",
  "total_records": 1,
  "predictions": [
    {
      "prediction": "NO_CHURN",
      "churn_prediction": 0,
      "probability_churn": 0.4298,
      "confidence": 0.5702
    }
  ]
}
```

This is an example prediction for one customer record, not a guarantee of future customer behaviour.

The API validates incoming feature sets before generating predictions.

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

Prediction logging, API request logging, and production feature observation logging have been verified.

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

Evidently AI is incorporated for data drift analysis through separate baseline and production workflows.

**Baseline Data Drift Report**

- Uses the cleaned customer churn dataset.
- Removes the target and customer identifier columns.
- Creates independent reference and comparison samples.
- Generates an HTML data drift report.

**Production Data Drift Analysis**

- Uses the cleaned dataset as reference data.
- Uses feature observations recorded by the prediction API.
- Compares reference features against production observations.
- Includes a workflow for generating a production drift report.

Production feature observation logging has been verified. The complete production drift analysis and its report still require validation.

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

The Docker build uses the selected production model artifact included in the repository.

The local test suite currently reports **8 passing tests**. The tests produce three dependency/framework deprecation warnings, which do not affect their passing status.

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
|       |-- system-architecture.mmd
|       |-- system-architecture.png
|
|-- models/
|   |-- candidate_b_stacking_ensemble.joblib
|   |-- telecom_churn_pipeline.joblib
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
- [x] Validation-based model selection
- [x] Final test evaluation
- [x] MLflow experiment tracking and model registration
- [x] FastAPI prediction service
- [x] Docker containerization
- [x] Docker Compose orchestration
- [x] Prometheus monitoring
- [x] Grafana dashboard
- [x] Prediction and API request logging
- [x] Production feature observation logging
- [x] Evidently AI baseline drift workflow
- [ ] Production drift analysis validation
- [x] Automated testing
- [x] GitHub Actions CI workflow
- [x] System architecture documentation

## Future Enhancements

- Automated model retraining and validation.
- Advanced model performance monitoring.
- Complete production drift validation and alerting.
- Cloud-based deployment.
- Further model performance optimization.
- Persistent storage for production API monitoring logs.

## Author

**Kevin Raju**

GitHub: [kevinraju](https://github.com/kevinraju)
