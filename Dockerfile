
# Use Python 3.11 on a lightweight Linux image
FROM python:3.11-slim

# Prevent Python from creating cache files
ENV PYTHONDONTWRITEBYTECODE=1

# Display Python logs immediately
ENV PYTHONUNBUFFERED=1

# Set application directory
WORKDIR /app

# Install Python dependencies
COPY requirements-docker.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-docker.txt

# Copy application source code
COPY src/ ./src/

# Copy the version 3 stacking ensemble
COPY models/candidate_b_stacking_ensemble.joblib ./models/

# Create monitoring directory
RUN mkdir -p /app/reports/monitoring

# Expose FastAPI port
EXPOSE 8000

# Start the API
CMD ["uvicorn", "src.deployment.api:app", "--host", "0.0.0.0", "--port", "8000"]
