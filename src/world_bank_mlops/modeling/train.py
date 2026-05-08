"""Model comparison, final training, and local model persistence."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import shutil
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from world_bank_mlops.config.settings import Settings
from world_bank_mlops.features.preprocessing import DatasetSplit, build_preprocessor, split_features_target
from world_bank_mlops.modeling.evaluate import calculate_regression_metrics
from world_bank_mlops.modeling.tracking import log_training_run
from world_bank_mlops.utils.io import save_json


@dataclass(frozen=True)
class TrainingResult:
    """Structured output from the training stage."""

    selected_model: str
    run_id: str
    model_path: Path
    metadata_path: Path
    metrics: dict[str, dict[str, float]]
    comparison_path: Path


def _candidate_models(settings: Settings) -> dict[str, object]:
    return {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=settings.random_state,
        ),
    }


def _build_pipeline(settings: Settings, estimator: object) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(settings)),
            ("model", estimator),
        ]
    )


def train_and_select_model(
    split: DatasetSplit,
    settings: Settings,
    artifact_paths: Optional[List[Path]] = None,
) -> TrainingResult:
    """Train candidate models, select the best, and save the production artifact."""

    artifact_paths = artifact_paths or []
    X_train, y_train = split_features_target(split.train, settings)
    X_val, y_val = split_features_target(split.validation, settings)
    X_test, y_test = split_features_target(split.test, settings)
    comparison: dict[str, dict[str, dict[str, float]]] = {}

    best_model_name = ""
    best_validation_mae = float("inf")

    for model_name, estimator in _candidate_models(settings).items():
        pipeline = _build_pipeline(settings, estimator)
        pipeline.fit(X_train, y_train)
        train_predictions = pipeline.predict(X_train)
        validation_predictions = pipeline.predict(X_val)
        comparison[model_name] = {
            "train": calculate_regression_metrics(y_train.to_numpy(), train_predictions),
            "validation": calculate_regression_metrics(y_val.to_numpy(), validation_predictions),
        }

        if comparison[model_name]["validation"]["mae"] < best_validation_mae:
            best_validation_mae = comparison[model_name]["validation"]["mae"]
            best_model_name = model_name

    combined_train = pd.concat([split.train, split.validation], ignore_index=True)
    X_combined, y_combined = split_features_target(combined_train, settings)
    final_estimator = _candidate_models(settings)[best_model_name]
    final_pipeline = _build_pipeline(settings, final_estimator)
    final_pipeline.fit(X_combined, y_combined)
    test_predictions = final_pipeline.predict(X_test)

    final_metrics = {
        "comparison": comparison,
        "test": calculate_regression_metrics(y_test.to_numpy(), test_predictions),
    }

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = settings.models_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / settings.latest_model_filename
    metadata_path = run_dir / settings.latest_metadata_filename
    comparison_path = run_dir / "metrics.json"

    joblib.dump(final_pipeline, model_path)
    save_json(final_metrics, comparison_path)
    save_json(
        {
            "run_id": run_id,
            "selected_model": best_model_name,
            "feature_columns": settings.feature_columns,
            "target_column": settings.target_column,
            "split_strategy": {
                "train_end_year": settings.train_end_year,
                "validation_end_year": settings.validation_end_year,
                "test_start_year": settings.test_start_year,
            },
            "metrics": final_metrics,
        },
        metadata_path,
    )

    settings.latest_model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model_path, settings.latest_model_dir / settings.latest_model_filename)
    shutil.copy2(metadata_path, settings.latest_model_dir / settings.latest_metadata_filename)

    log_training_run(
        settings,
        selected_model=best_model_name,
        params={
            "countries": ",".join(settings.countries),
            "indicators": ",".join(settings.indicator_map.keys()),
            "train_end_year": settings.train_end_year,
            "validation_end_year": settings.validation_end_year,
            "test_start_year": settings.test_start_year,
        },
        metrics=final_metrics,
        model=final_pipeline,
        artifact_paths=artifact_paths + [comparison_path, metadata_path],
        sample_input=X_test if not X_test.empty else X_combined,
    )

    return TrainingResult(
        selected_model=best_model_name,
        run_id=run_id,
        model_path=model_path,
        metadata_path=metadata_path,
        metrics=final_metrics,
        comparison_path=comparison_path,
    )
