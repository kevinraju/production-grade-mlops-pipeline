# Production-Grade MLOps Pipeline

## Overview

An end-to-end MLOps project implementing the machine learning lifecycle for customer churn prediction, from data ingestion and preprocessing to model training, evaluation, registration, deployment, monitoring, and containerization.

The project uses a Random Forest classifier trained on a telecom customer churn dataset containing 100,000 records.

## Architecture

The implemented pipeline consists of the following stages:

1. Data Ingestion
2. Data Engineering
3. Feature Engineering
4. Model Training
5. Model Evaluation
6. Model Registry using MLflow
7. Model Deployment using FastAPI
8. Model Monitoring
9. Docker Containerization

CI/CD automation and additional infrastructure integrations are planned extensions.

## Technology Stack

- Python 3.11
- Pandas and NumPy
- Scikit-learn
- MLflow
- FastAPI
- Uvicorn
- Docker
- PostgreSQL / SQLite for supporting data and tracking workflows
- Git and GitHub

## Model Information

- Algorithm: Random Forest Classifier
- Dataset: Telecom Customer Churn
- Training records: 100,000
- Input features: 98
- Model registry: MLflow
- Registered model: `telecom-churn-classifier`
- Deployed model version: `2`

## Model Evaluation

| Metric | Score |
|---|---:|
| Accuracy | 62.07% |
| Precision | 60.88% |
| Recall | 65.61% |
| F1-score | 63.16% |
| ROC-AUC | 67.47% |

These results represent the current baseline model and are not intended to imply a fully optimized production model.

## Deployment

The prediction service is built using FastAPI and containerized using Docker.

The Docker image uses a portable Joblib export of the registered MLflow model rather than requiring access to the development machine's MLflow tracking database.

### Build the Docker image

```bash
docker build -t customer-churn-api:1.0 .
```

### Run the container

```bash
docker run -d --name customer-churn-container -p 8000:8000 customer-churn-api:1.0
```

### API documentation

Once the container is running:

- Health endpoint: `http://localhost:8000/health`
- Interactive API documentation: `http://localhost:8000/docs`

## Model Artifact Requirement

The exported model is intentionally excluded from Git because of its size.

Before building the Docker image, ensure the following file is available:

```text
models/telecom_churn_classifier_v2.joblib
```

This artifact is exported from MLflow registered model version 2.

The Docker build requires this file because it is copied into the container image.

## Monitoring

The monitoring component records prediction activity, API requests, response latency, and prediction statistics.

Monitoring reports are generated from the recorded activity.

## Project Status

- [x] Data ingestion
- [x] Data engineering
- [x] Feature engineering
- [x] Model training
- [x] Model evaluation
- [x] MLflow model registry
- [x] FastAPI deployment
- [x] Model monitoring
- [x] Docker containerization

## Future Enhancements

- Feature Store integration with Feast
- CI/CD automation using GitHub Actions
- Advanced model monitoring with Evidently AI
- Prometheus and Grafana integration
- Model performance optimization

## Author

Kevin Raju