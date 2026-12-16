# Production-Grade MLOps Pipeline

## Overview

An end-to-end MLOps project implementing the machine learning lifecycle for customer churn prediction, from data ingestion and preprocessing to model training, evaluation, registration, deployment, monitoring, and containerization.

The project uses a Random Forest classifier trained on a telecom customer churn dataset containing 100,000 records.

The pipeline also includes automated testing through GitHub Actions and a local Docker-based continuous deployment workflow.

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
10. Continuous Integration using GitHub Actions
11. Local Continuous Deployment using PowerShell and Docker

### CI/CD Workflow

- **Continuous Integration (CI):** GitHub Actions automatically installs development dependencies and runs automated API tests when code is pushed to `main` or a pull request targets `main`.
- **Continuous Deployment (CD):** A local PowerShell deployment script builds the Docker image, starts a candidate container, verifies its health, and replaces the existing production container only after successful validation.
- **Deployment environment:** The application runs locally through Docker Desktop. GitHub Actions is used for CI; no cloud hosting is required.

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
- GitHub Actions
- PowerShell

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

### Model Artifact Requirement

The exported model is intentionally excluded from Git because of its size.

Before building the Docker image, ensure the following file is available:

```text
models/telecom_churn_classifier_v2.joblib
```

This artifact is exported from MLflow registered model version 2 and is copied into the Docker image during the build.

### Manual Docker Deployment

Build the Docker image:

```powershell
docker build -t customer-churn-api:local .
```

Run the container:

```powershell
docker run -d --name customer-churn-container -p 8000:8000 --restart unless-stopped customer-churn-api:local
```

### Automated Local Deployment

The project includes a PowerShell deployment script:

```text
scripts/deploy_local.ps1
```

Run it from the project root:

```powershell
.\scripts\deploy_local.ps1
```

The script performs the following operations:

1. Checks the model artifact and Docker availability.
2. Builds the Docker image.
3. Starts a candidate container on port 8001.
4. Verifies the candidate API health and model version.
5. Preserves the existing production container.
6. Starts the new production container on port 8000.
7. Verifies production health.
8. Removes the old backup after successful deployment.

If the new production container fails its health check, the script attempts to restore the previous production container.

### API Endpoints

Once deployed, the API is available at `http://localhost:8000`.

| Endpoint | Description |
|---|---|
| `/` | API information |
| `/health` | Model and service health |
| `/predict` | Customer churn prediction |
| `/monitoring/summary` | Prediction and API monitoring statistics |
| `/docs` | Interactive Swagger API documentation |

## Continuous Integration

GitHub Actions is configured in:

```text
.github/workflows/ci.yml
```

The workflow:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs development dependencies.
4. Runs automated tests using pytest.

CI is triggered by pushes to `main` and pull requests targeting `main`.

## Monitoring

The monitoring component records:

- Prediction activity
- Churn and no-churn predictions
- Churn probabilities and prediction confidence
- Prediction latency
- API request activity
- API errors and response latency

The monitoring summary is available through:

```text
http://localhost:8000/monitoring/summary
```

Monitoring data is currently stored in local JSONL files inside the application container. Persistent storage across container replacements can be added through Docker volumes.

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
- [x] Automated API tests using pytest
- [x] Continuous Integration using GitHub Actions
- [x] Local Continuous Deployment using Docker and PowerShell
- [x] Candidate deployment health verification
- [x] Production deployment verification

## Future Enhancements

- Feature Store integration with Feast
- Advanced model monitoring with Evidently AI
- Prometheus and Grafana integration
- Persistent monitoring storage using Docker volumes
- Model performance optimization
- Automated model retraining and validation

## Author

Kevin Raju