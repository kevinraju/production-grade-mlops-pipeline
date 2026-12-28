# Customer Churn Prediction – Production-Grade MLOps Pipeline

A production-oriented end-to-end Machine Learning Operations (MLOps) project that develops, evaluates, registers, deploys, and monitors a customer churn prediction model.

The project demonstrates how machine learning models can move from experimentation to a containerized prediction service using automated testing, model versioning, API deployment, and monitoring tools.

---

## Table of Contents

- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [MLOps Pipeline Workflow](#mlops-pipeline-workflow)
- [Technology Stack](#technology-stack)
- [Dataset and Feature Engineering](#dataset-and-feature-engineering)
- [Model Training](#model-training)
- [Model Evaluation](#model-evaluation)
- [MLflow Model Registry](#mlflow-model-registry)
- [Model Deployment](#model-deployment)
- [API Endpoints](#api-endpoints)
- [Monitoring and Observability](#monitoring-and-observability)
- [Continuous Integration](#continuous-integration)
- [Project Structure](#project-structure)
- [Current Project Status](#current-project-status)
- [Future Enhancements](#future-enhancements)
- [Author](#author)

---

## Project Overview

Customer churn prediction is the process of identifying customers who are likely to discontinue a service.

This project implements a machine learning pipeline that predicts customer churn using historical telecom customer data.

The objective is to establish a reproducible and maintainable ML workflow that covers:

- Data preprocessing and feature engineering.
- Model training and hyperparameter optimization.
- Model comparison and evaluation.
- Experiment tracking and model registration.
- Containerized API deployment.
- Prediction logging and performance monitoring.
- Automated testing and Docker image building through CI.

---

## System Architecture

The following workflow illustrates the complete process involved in developing and deploying the customer churn prediction system.

![Customer Churn MLOps Process Workflow](docs/images/process-workflow.png)

The architecture diagram provides an overview of the pipeline components, including data preparation, model development, evaluation, deployment, and monitoring.

An additional technical architecture diagram is available below:

![Customer Churn MLOps System Architecture](docs/images/system-architecture.png)

[View Mermaid Architecture Source](docs/images/system-architecture.mmd)

---

## MLOps Pipeline Workflow

The project follows a structured machine learning lifecycle.

### 1. Data Ingestion

- Load the telecom customer churn dataset.
- Inspect the available customer attributes.
- Prepare the raw dataset for preprocessing.

### 2. Data Preprocessing

- Handle missing and inconsistent values.
- Clean and transform customer records.
- Prepare the dataset for feature engineering.

### 3. Feature Engineering

- Transform customer attributes into meaningful machine learning features.
- Prepare 98 input features for model training.
- Maintain consistent feature representations for model inference.
- Exclude the customer identifier from model inputs.

### 4. Model Training and Hyperparameter Tuning

Six machine learning algorithms are trained and optimized:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. Support Vector Machine (SVM)
6. XGBoost

Two model candidates are prepared:

- **Candidate A:** Best individual model – XGBoost.
- **Candidate B:** Stacking Ensemble combining multiple machine learning algorithms.

Hyperparameter tuning uses cross-validation to identify suitable model configurations.

### 5. Model Evaluation and Selection

- Evaluate both candidates using the validation dataset.
- Compare Accuracy, Precision, Recall, F1-score, ROC-AUC, and Average Precision.
- Select the winning candidate using validation F1-score.
- Evaluate the selected model on the untouched test dataset.

### 6. Model Registration

- Track experiments using MLflow.
- Register the selected model in MLflow Model Registry.
- Maintain model version information and evaluation metrics.

### 7. Model Deployment

- Export the selected model as a Joblib artifact.
- Package the model and dependencies into a Docker image.
- Deploy the prediction service using FastAPI.
- Expose REST API endpoints for health checks and predictions.
- Verify the candidate deployment before replacing the running production container.

### 8. Monitoring and Observability

- Record model predictions and prediction probabilities.
- Capture feature observations through separate logging sources.
- Track API requests, errors, and latency.
- Expose operational metrics through Prometheus and Grafana.
- Use Evidently AI for reference-versus-observation data drift analysis.
- Run controlled API validation using a separate observation log.

Controlled validation has been completed using 5,000 records against the deployed model. This validates the API and observation-logging workflow, but does not represent actual live customer traffic.

### 9. Continuous Integration

- Execute automated tests using GitHub Actions.
- Validate the application and API.
- Build the Docker image automatically when changes are pushed to the repository.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Feature Engineering | Custom Python pipelines |
| Experiment Tracking | MLflow |
| Model Serialization | Joblib |
| API Development | FastAPI |
| API Server | Uvicorn |
| Containerization | Docker, Docker Compose |
| Monitoring | Prometheus, Grafana |
| Data Drift Analysis | Evidently AI |
| Testing | Pytest |
| Continuous Integration | GitHub Actions |
| Version Control | Git, GitHub |

---

## Dataset and Feature Engineering

The project uses a telecom customer churn dataset containing:

- **100,000 customer records**
- **100 original dataset columns**
- **98 model input features**

The dataset is processed to prepare consistent inputs for machine learning.

The feature engineering stage transforms customer information into numerical and categorical features suitable for model training.

The final model uses 98 input features to predict whether a customer is likely to churn.

The unique customer identifier is retained for identification purposes and excluded from model training and inference features.

---

## Model Training

Six machine learning algorithms are trained and evaluated using hyperparameter tuning.

The training process uses:

- Training dataset: 60,000 records.
- Validation dataset: 20,000 records.
- Test dataset: 20,000 records.

Cross-validation is used during hyperparameter tuning to identify suitable model configurations. The validation dataset is subsequently used for candidate selection, while the test dataset is reserved for final evaluation.

Two candidates are subsequently prepared for model comparison:

- Candidate A: XGBoost.
- Candidate B: Stacking Ensemble.

---

## Model Evaluation

Both candidates are evaluated using the validation dataset.

### Validation performance

| Metric | Candidate A – XGBoost | Candidate B – Stacking |
|---|---:|---:|
| Accuracy | 0.6365 | 0.6378 |
| Precision | 0.6288 | 0.6293 |
| Recall | 0.6509 | 0.6552 |
| F1-score | 0.6397 | **0.6420** |
| ROC-AUC | 0.6902 | 0.6912 |
| Average Precision | 0.6748 | 0.6762 |

### Selected Model

The Stacking Ensemble was selected based on its higher validation F1-score.

**Selected candidate:** Candidate B – Stacking Ensemble

### Final test performance

The selected model was evaluated on the untouched test dataset.

| Metric | Test Result |
|---|---:|
| Accuracy | 0.6347 |
| Precision | 0.6252 |
| Recall | 0.6561 |
| F1-score | 0.6403 |
| ROC-AUC | 0.6896 |
| Average Precision | 0.6761 |

The final evaluation results are saved in:

`reports/evaluation/candidate_comparison.json`

The selected production model is exported to:

`models/telecom_churn_pipeline.joblib`

---

## MLflow Model Registry

MLflow is used for experiment tracking and model registration.

The selected Stacking Ensemble has been registered in MLflow Model Registry.

| Property | Value |
|---|---|
| Registered Model | telecom-churn-classifier |
| Model Version | 4 |
| Selected Candidate | Stacking Ensemble |
| Validation F1-score | 0.6420 |
| Test F1-score | 0.6403 |

MLflow provides model version tracking and experiment metadata.

The deployed FastAPI service loads the exported Joblib model artifact. The registered MLflow version is supplied as deployment metadata.

---

## Model Deployment

The selected model is deployed locally using Docker and FastAPI.

### Deployment Architecture

1. Export the trained model as a Joblib artifact.
2. Build a Docker image containing the model and application dependencies.
3. Start a candidate container.
4. Verify the candidate API health and model version.
5. Replace the existing production container after successful validation.
6. Verify the production API.

### Run the API locally

Start the FastAPI application:

```bash
uvicorn src.deployment.api:app --host 0.0.0.0 --port 8000
```

### Build the Docker image

```bash
docker build -t customer-churn-api:local .
```

### Run the local deployment script

From PowerShell:

```powershell
.\scripts\deploy_local.ps1
```

The deployment script performs candidate deployment, health verification, and production container replacement.

### Verify API health

```powershell
Invoke-RestMethod http://localhost:8000/health
```

Verified production response:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "telecom-churn-classifier",
  "model_version": "4"
}
```

---

## API Endpoints

The FastAPI service exposes endpoints for prediction and operational monitoring.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Check API and model health |
| `/predict` | POST | Generate customer churn predictions |
| `/monitoring/summary` | GET | Retrieve monitoring statistics |

### Prediction Request

The `/predict` endpoint accepts customer records containing the 98 required model features.

Example request structure:

```json
{
  "records": [
    {
      "feature_1": "value",
      "feature_2": "value"
    }
  ]
}
```

The example above illustrates the request structure only. Actual requests must contain all 98 expected feature names with compatible values.

The API also supports an optional `observation_source` field:

| Value | Purpose |
|---|---|
| `dashboard` | Routes feature observations to the dashboard observation log (default). |
| `controlled_validation` | Routes feature observations to a separate controlled-validation log. |

This separation prevents controlled validation records from being mixed with dashboard observations.

### Prediction Response

The API returns:

- Model name and version.
- Total number of records processed.
- Predicted churn class.
- Churn probability.
- Prediction confidence.

---

## Monitoring and Observability

The project includes monitoring components to observe API activity and model predictions.

### Prediction Monitoring

The application records:

- Total predictions.
- Churn and non-churn predictions.
- Average churn probability.
- Average prediction confidence.
- Prediction latency.

### API Monitoring

The application tracks:

- Total API requests.
- API errors.
- Average API response latency.

### Feature Observation Logging

The application records feature observations containing the actual 98 model input features.

Observation logging supports separate sources:

- Dashboard observations.
- Controlled-validation observations.

Controlled validation uses a dedicated JSONL file:

`reports/monitoring/controlled_validation_observations.jsonl`

This keeps controlled test records separate from the dashboard observation log.

### Controlled API Validation

A controlled validation run was performed against the deployed API using the selected model version 4.

| Validation Property | Result |
|---|---|
| Model version | 4 |
| Validation records | 5,000 |
| Batch size | 250 |
| Successful API batches | 20 |
| Logged observations | 5,000 |
| Expected input features | 98 |
| Invalid observation schemas | 0 |
| Incorrect model versions | 0 |

The validation process used records sampled from the cleaned dataset, excluding the reference sample. Requests were submitted to the deployed API through the `/predict` endpoint.

The validation summary is saved in:

`reports/validation/controlled_validation_summary.json`

### Controlled Data Drift Analysis

Evidently AI was used to compare the 5,000 controlled-validation observations against a 20,000-record reference dataset.

The report is available at:

`reports/evidently/controlled_validation_data_drift_report.html`

**Results:**

| Property | Result |
|---|---|
| Reference records | 20,000 |
| Controlled-validation records | 5,000 |
| Features analyzed | 98 |
| Individually drifted features | 1 |
| Drifted feature share | 1.02% |
| Overall dataset drift | Not detected |

The `recv_sms_Mean` feature was individually flagged by Evidently. Its distribution contains mostly zero values, with a small number of unusually high values in the source dataset.

Despite this individual feature flag, the overall dataset drift test did not detect drift. The observed drift share of 1.02% remained below the configured dataset-level threshold of 50%.

This result demonstrates successful controlled drift analysis. It does not establish that live production customer data is stable or drift-free.

### Monitoring Technologies

- **Prometheus:** Collects operational metrics.
- **Grafana:** Provides monitoring dashboards.
- **Evidently AI:** Supports reference-versus-observation data drift analysis.

Feature observation logging, API monitoring, controlled API validation, and controlled data drift analysis have been verified locally.

Actual live production drift validation remains pending the availability of representative live customer traffic.

---

## Continuous Integration

GitHub Actions automates the project's CI workflow.

The workflow is configured to run when changes are pushed to the repository or when pull requests are created.

### CI Pipeline

1. Check out the repository.
2. Set up the Python environment.
3. Install project dependencies.
4. Execute automated tests.
5. Validate the Docker Compose configuration.
6. Build the Docker image.

### Latest CI Status

**Latest successful workflow:** Customer Churn CI

**Commit:** `78428cd`

**Status:** Successful

[View GitHub Actions Workflows](https://github.com/kevinraju/production-grade-mlops-pipeline/actions)

The latest recorded workflow successfully completed its configured automated checks, including the API tests and Docker image build.

---

## Project Structure

```text
production-grade-mlops-pipeline/
│
├── configs/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   └── images/
│       ├── process-workflow.png
│       ├── system-architecture.png
│       └── system-architecture.mmd
│
├── notebooks/
│
├── models/
│   ├── candidate_b_stacking_ensemble.joblib
│   └── telecom_churn_pipeline.joblib
│
├── monitoring/
│   └── prometheus/
│       └── prometheus.yml
│
├── reports/
│   ├── evaluation/
│   │   ├── candidate_comparison.json
│   │   └── metrics.json
│   │
│   ├── evidently/
│   │   └── controlled_validation_data_drift_report.html
│   │
│   ├── monitoring/
│   │   └── controlled_validation_observations.jsonl
│   │
│   └── validation/
│       └── controlled_validation_summary.json
│
├── scripts/
│   ├── run_training.py
│   ├── run_evaluation.py
│   ├── run_registration.py
│   ├── run_production_drift_report.py
│   ├── run_controlled_validation.py
│   ├── run_controlled_validation_drift_report.py
│   └── deploy_local.ps1
│
├── src/
│   ├── data/
│   ├── feature_engineering/
│   ├── model_training/
│   ├── model_evaluation/
│   ├── model_registry/
│   └── deployment/
│
├── tests/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── requirements-docker.txt
├── .dockerignore
├── .gitignore
└── README.md
```

---

## Current Project Status

| Component | Status |
|---|---|
| Data preprocessing | Completed |
| Feature engineering | Completed |
| Model training | Completed |
| Hyperparameter tuning | Completed |
| Candidate comparison | Completed |
| Final model evaluation | Completed |
| MLflow registration | Completed – Version 4 |
| Docker containerization | Completed |
| Local FastAPI deployment | Verified |
| Live API prediction | Verified |
| Prediction logging | Verified |
| Feature observation logging | Verified |
| Prometheus and Grafana integration | Configured |
| Automated API tests | 8 tests passing |
| GitHub Actions CI | Successful |
| Controlled API validation | Completed – 5,000 records |
| Controlled data drift analysis | Completed |
| Live production data drift validation | Pending representative live traffic |
| Automated model retraining | Planned |
| Cloud deployment | Planned |

---

## Future Enhancements

- Automated model retraining and validation.
- Advanced model performance monitoring.
- Live production data drift detection and alerting.
- Persistent storage for production API monitoring logs.
- Improved monitoring dashboards and alerting.
- Cloud-based deployment.
- Further model performance optimization.

---

## Author

**Kevin Raju**

GitHub: [kevinraju](https://github.com/kevinraju)

Project Repository: [production-grade-mlops-pipeline](https://github.com/kevinraju/production-grade-mlops-pipeline)