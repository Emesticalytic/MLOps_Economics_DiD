"""Evaluation metrics for regression models."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return standard regression metrics in JSON-friendly form."""

    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    denominator = np.where(np.asarray(y_true) == 0, 1.0, np.asarray(y_true))
    mape = np.mean(np.abs((np.asarray(y_true) - np.asarray(y_pred)) / denominator)) * 100
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(rmse),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(mape),
    }
