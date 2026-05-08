"""Optional MLflow integration."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from world_bank_mlops.config.settings import Settings

logger = logging.getLogger(__name__)


def _flatten_metrics(metrics: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        composed_key = f"{prefix}{key}" if not prefix else f"{prefix}_{key}"
        if isinstance(value, dict):
            flat.update(_flatten_metrics(value, composed_key))
        elif isinstance(value, (int, float)):
            flat[composed_key] = float(value)
    return flat


def log_training_run(
    settings: Settings,
    *,
    selected_model: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    model: Any,
    artifact_paths: list[Path],
    sample_input: pd.DataFrame,
) -> None:
    """Log the final training run to MLflow when available."""

    if not settings.enable_mlflow:
        logger.info("MLflow logging disabled. Set ENABLE_MLFLOW=true to enable tracking.")
        return

    try:
        import mlflow
        from mlflow.models import infer_signature
        import mlflow.sklearn
    except ImportError:
        logger.warning("MLflow is not installed. Skipping experiment tracking.")
        return

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name=f"{selected_model}-economic-causal-inference") as run:
        logger.info("Logging MLflow run %s", run.info.run_id)
        mlflow.set_tag("selected_model", selected_model)
        mlflow.set_tag("project", "economic_causal_inference")
        mlflow.log_params(params)
        mlflow.log_metrics(_flatten_metrics(metrics))

        for artifact_path in artifact_paths:
            if artifact_path.exists():
                mlflow.log_artifact(str(artifact_path), artifact_path.parent.name)

        if not sample_input.empty:
            prediction_sample = model.predict(sample_input.head(5))
            signature = infer_signature(sample_input.head(5), prediction_sample)
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                signature=signature,
                input_example=sample_input.head(3),
            )
