# Production-Grade MLOps Pipeline

![Customer Churn CI](https://github.com/kevinraju/production-grade-mlops-pipeline/actions/workflows/ci.yml/badge.svg)

An end-to-end MLOps project implementing a complete machine learning lifecycle for telecom customer churn prediction, from data ingestion and feature engineering to model training, evaluation, registration, deployment, monitoring, and continuous integration.

The project uses a telecom customer churn dataset containing **100,000 records** and a stacking ensemble model registered with MLflow.

## Architecture

The implemented pipeline consists of the following stages:

1. Data Ingestion
2. Data Engineering
3. Feature Engineering
4. Model Training
5. Model Evaluation and Candidate Comparison
6. Model Registration using MLflow
7. Model Deployment using FastAPI
8. Containerization using Docker
9. API and Model Monitoring
10. Data Drift Detection using Evidently AI
11. Metrics Collection using Prometheus
12. Monitoring Dashboards using Grafana
13. Continuous Integration using GitHub Actions

### CI/CD Workflow

- **Continuous Integration (CI):** GitHub Actions automatically installs development dependencies, runs automated tests, validates the Docker Compose configuration, and builds the Docker image.
- **Container Deployment:** Docker Compose runs the API, Prometheus, and Grafana services locally.
- **Deployment Environment:** The application runs locally through Docker Desktop. GitHub Actions handles CI; the workflow does not automatically deploy to a cloud environment.

## Technology Stack

- **Programming:** Python 3.11
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Experiment Tracking and Model Registry:** MLflow
- **API Development:** FastAPI, Uvicorn
- **Model Serialization:** Joblib
- **Containerization:** Docker, Docker Compose
- **Monitoring:** Prometheus, Grafana
- **Data Drift Detection:** Evidently AI
- **Testing:** Pytest
- **CI/CD:** GitHub Actions, PowerShell
- **Version Control:** Git and GitHub

## Dataset and Feature Engineering

The project uses a telecom customer churn dataset containing:

- 100,000 customer records
- 98 model input features
- A binary target representing customer churn

The feature engineering stage transforms the cleaned dataset into model-ready features for training and evaluation.

## Model Development

Two model candidates were evaluated:

**Candidate A — Best Individual Model**
- XGBoost Classifier

**Candidate B — Stacking Ensemble**
- XGBoost
- Gradient Boosting
- Random Forest
- Logistic Regression as the final estimator

Candidate B achieved better results across the evaluated metrics and was selected for deployment.

### Model Registry

- Registry: MLflow
- Registered model: `telecom-churn-classifier`
- Deployed model version: `3`
- Selected model: Stacking Classifier
- Training dataset: 100,000 records
- Input features: 98

## Model Evaluation

The following results were obtained from the held-out evaluation dataset.

| Metric