"""Prometheus metrics used by the API."""
from __future__ import annotations

from prometheus_client import Counter, Histogram

API_REQUESTS = Counter(
    "wbmlops_api_requests_total",
    "Total API requests handled by the Economic Causal Inference service.",
    ["method", "path", "status"],
)
API_EXCEPTIONS = Counter(
    "wbmlops_api_exceptions_total",
    "Unhandled API exceptions.",
    ["path", "exception_type"],
)
REQUEST_LATENCY = Histogram(
    "wbmlops_request_latency_seconds",
    "Request latency in seconds.",
    ["method", "path"],
)
PREDICTIONS = Counter(
    "wbmlops_predictions_total",
    "Prediction requests served by the current model.",
    ["model_name"],
)
TRAINING_RUNS = Counter(
    "wbmlops_training_runs_total",
    "Training runs triggered through the API.",
    ["status"],
)
