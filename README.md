# Production-Grade MLOps Pipeline

[![Customer Churn CI](https://github.com/kevinraju/production-grade-mlops-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/kevinraju/production-grade-mlops-pipeline/actions/workflows/ci.yml)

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

Two model candidates were evaluated.

### Candidate A — Best Individual Model

- XGBoost Classifier

### Candidate B — Stacking Ensemble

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

| Metric | Stacking Ensemble |
|---|---:|
| Accuracy | 63.26% |
| Precision | 62.24% |
| Recall | 65.76% |
| F1-score | 63.95% |
| ROC-AUC | 68.74% |
| Average Precision | 67.43% |

The stacking ensemble outperformed the individual XGBoost candidate across the reported evaluation metrics.

These results represent the current model performance and provide a baseline for further optimization.

## Model Deployment

The prediction service is developed using FastAPI and packaged into a Docker image.

The deployed application uses a portable Joblib export of MLflow registered model version 3. This allows the API to load the model without requiring access to the development machine's MLflow tracking database.

### Model Artifact

The deployment model is stored at:

```text
models/candidate_b_stacking_ensemble.joblib
```

This artifact is included in the Git repository and copied into the Docker image during the build process.

### Run with Docker Compose

Start the complete application:

```powershell
docker compose up -d --build
```

Check running services:

```powershell
docker compose ps
```

View service logs:

```powershell
docker compose logs -f
```

Stop the services:

```powershell
docker compose down
```

The application runs the following services:

| Service | URL |
|---|---|
| FastAPI | http://localhost:8000 |
| Swagger API Documentation | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

Docker volumes are used to preserve Prometheus and Grafana data across container replacements.

## API Endpoints

The prediction API is available at `http://localhost:8000`.

| Endpoint | Description |
|---|---|
| `/` | API information |
| `/health` | Service and model health |
| `/predict` | Customer churn prediction |
| `/metrics` | Prometheus metrics |
| `/monitoring/summary` | Prediction and API monitoring statistics |
| `/docs` | Interactive Swagger API documentation |

The `/predict` endpoint accepts customer feature data and returns the predicted churn class along with prediction probabilities and confidence information.

## Monitoring and Observability

The project implements monitoring at multiple levels.

### Application Monitoring

The API records:

- Prediction activity
- Churn and no-churn predictions
- Churn probabilities and prediction confidence
- Prediction latency
- API request activity
- API errors and response latency

### Prometheus

Prometheus collects application metrics from the FastAPI `/metrics` endpoint.

### Grafana

Grafana provides dashboards for monitoring prediction activity and application performance.

### Evidently AI

Evidently is used to generate data drift reports by comparing reference data with production data.

Generated reports are available under:

```text
reports/evidently/
```

## Continuous Integration

GitHub Actions is configured in:

```text
.github/workflows/ci.yml
```

The workflow is triggered by:

- Pushes to the `main` branch
- Pull requests targeting the `main` branch

### CI Pipeline Steps

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs development dependencies.
4. Runs automated tests using Pytest.
5. Validates the Docker Compose configuration.
6. Builds the Docker image.

The CI workflow has successfully completed on GitHub Actions.

## Project Structure

```text
production-grade-mlops-pipeline/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── features/
│
├── models/
│   └── candidate_b_stacking_ensemble.joblib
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
│
├── src/
│   ├── data_engineering/
│   ├── data_ingestion/
│   ├── deployment/
│   ├── feature_engineering/
│   ├── feature_store/
│   ├── model_evaluation/
│   ├── model_registry/
│   ├── model_training/
│   └── monitoring/
│
├── tests/
│
├── .dockerignore
├── .gitignore
├── compose.yaml
├── Dockerfile
├── requirements-dev.txt
├── requirements-docker.txt
└── README.md
```

## Project Status

- [x] Data ingestion
- [x] Data engineering
- [x] Feature engineering
- [x] Model training
- [x] Individual model evaluation
- [x] Stacking ensemble development
- [x] Candidate model comparison
- [x] MLflow experiment tracking
- [x] MLflow model registration
- [x] FastAPI deployment
- [x] Docker containerization
- [x] Docker Compose orchestration
- [x] Automated API tests using Pytest
- [x] Prometheus metrics collection
- [x] Grafana monitoring dashboards
- [x] Evidently data drift reports
- [x] GitHub Actions continuous integration
- [x] Docker image build verification through CI

## Future Enhancements

- Feature Store integration using Feast
- Automated model retraining and validation
- Advanced model performance monitoring
- Cloud-based deployment
- Improved model performance and optimization

## Author

**Kevin Raju**