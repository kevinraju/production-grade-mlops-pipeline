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

### 8. Monitoring and Observability

- Record model predictions and prediction probabilities.
- Capture production feature observations.
- Track API requests, errors, and latency.
- Expose operational metrics through Prometheus and Grafana.
- Use Evidently for data drift analysis.

Production drift analysis is currently pending final validation.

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

---

## Model Training

Six machine learning algorithms are trained and evaluated using hyperparameter tuning.

The training process uses:

- Training dataset: 60,000 records.
- Validation dataset: 20,000 records.
- Test dataset: 20,000 records.

### Cross-validation results

| Model | Cross-validation F1-score |
|---|---:|
| XGBoost | 0.6400 |
| Gradient Boosting | 0.6376 |
| Random Forest | 0.6314 |
| Logistic Regression | 0.5933 |
| SVM | 0.5857 |
| Decision Tree | 0.5722 |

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

The application records production feature observations containing the actual 98 model input features.

### Monitoring Technologies

- **Prometheus:** Collects operational metrics.
- **Grafana:** Provides monitoring dashboards.
- **Evidently AI:** Supports reference-versus-production data drift analysis.

Feature observation logging and API monitoring have been verified locally.

Production drift analysis is still pending final validation against an appropriate reference dataset.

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

The latest workflow successfully completed its configured automated checks, including the API tests and Docker image build.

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
│   └── evidently/
│
├── scripts/
│   ├── run_training.py
│   ├── run_evaluation.py
│   ├── run_registration.py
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
| Production data drift validation | Pending |
| Automated model retraining | Planned |
| Cloud deployment | Planned |

---

## Future Enhancements

- Automated model retraining and validation.
- Advanced model performance monitoring.
- Production data drift detection and alerting.
- Persistent storage for production API monitoring logs.
- Improved monitoring dashboards and alerting.
- Cloud-based deployment.
- Further model performance optimization.

---

## Author

**Kevin Raju**

GitHub: [kevinraju](https://github.com/kevinraju)

Project Repository: [production-grade-mlops-pipeline](https://github.com/kevinraju/production-grade-mlops-pipeline)