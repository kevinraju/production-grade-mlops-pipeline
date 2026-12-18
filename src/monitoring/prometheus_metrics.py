
"""Prometheus metrics for the customer churn prediction API."""

from prometheus_client import Counter, Histogram


# Total HTTP requests received by the API.
API_REQUESTS = Counter(
    "api_requests_total",
    "Total number of API requests.",
    ["method", "endpoint", "status_code"],
)

# Total HTTP requests that returned an error.
API_ERRORS = Counter(
    "api_errors_total",
    "Total number of API requests returning an error.",
    ["method", "endpoint", "status_code"],
)

# HTTP request processing time.
API_REQUEST_DURATION = Histogram(
    "api_request_duration_seconds",
    "HTTP request processing time in seconds.",
    ["method", "endpoint"],
)

# Total predictions grouped by prediction outcome.
CHURN_PREDICTIONS = Counter(
    "churn_predictions_total",
    "Total customer churn predictions.",
    ["prediction", "model_version"],
)

# Time taken by the model to generate predictions.
PREDICTION_DURATION = Histogram(
    "prediction_duration_seconds",
    "Model prediction processing time in seconds.",
)
