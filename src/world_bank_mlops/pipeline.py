"""Top-level training pipeline orchestration."""
from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd

from world_bank_mlops.analysis.eda import create_eda_artifacts
from world_bank_mlops.config.settings import Settings, get_settings
from world_bank_mlops.data.world_bank_client import WorldBankClient, build_wide_dataset, clean_panel_dataset
from world_bank_mlops.features.engineering import add_derived_features
from world_bank_mlops.features.preprocessing import build_outlier_report, split_dataset
from world_bank_mlops.modeling.train import train_and_select_model
from world_bank_mlops.utils.io import read_json, save_json

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def _load_or_download_raw_data(settings: Settings, refresh_data: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    if refresh_data or not settings.raw_long_data_path.exists():
        logger.info("Downloading raw World Bank data")
        client = WorldBankClient(settings=settings)
        raw_df, metadata = client.download_panel()
        raw_df.to_csv(settings.raw_long_data_path, index=False)
        save_json(metadata, settings.raw_metadata_path)
        return raw_df, metadata

    logger.info("Loading cached raw data from %s", settings.raw_long_data_path)
    raw_df = pd.read_csv(settings.raw_long_data_path)
    metadata = read_json(settings.raw_metadata_path)
    return raw_df, metadata


def run_training_pipeline(
    refresh_data: bool = False,
    create_eda: bool = True,
    settings: Optional[Settings] = None,
) -> dict[str, Any]:
    """Run the complete MLOps pipeline and return a summary payload."""

    settings = settings or get_settings()
    raw_df, raw_metadata = _load_or_download_raw_data(settings, refresh_data=refresh_data)
    wide_df = build_wide_dataset(raw_df)
    clean_df, quality_report = clean_panel_dataset(wide_df, settings)
    feature_df = add_derived_features(clean_df, settings)
    feature_df = feature_df[settings.modeling_columns].copy()
    feature_df.to_csv(settings.processed_panel_path, index=False)

    outlier_report = build_outlier_report(feature_df, settings.outlier_columns)
    save_json(quality_report, settings.data_quality_report_path)
    save_json(outlier_report, settings.outlier_report_path)

    eda_artifacts = create_eda_artifacts(feature_df, settings) if create_eda else []
    split = split_dataset(feature_df, settings)
    training_result = train_and_select_model(
        split,
        settings,
        artifact_paths=[
            settings.raw_metadata_path,
            settings.processed_panel_path,
            settings.data_quality_report_path,
            settings.outlier_report_path,
            *eda_artifacts,
        ],
    )

    summary = {
        "status": "completed",
        "raw_rows": int(len(raw_df)),
        "processed_rows": int(len(feature_df)),
        "selected_model": training_result.selected_model,
        "run_id": training_result.run_id,
        "test_metrics": training_result.metrics["test"],
        "data_source": raw_metadata.get("source", "World Bank Open Data"),
        "model_path": str(training_result.model_path),
        "processed_data_path": str(settings.processed_panel_path),
    }
    save_json(summary, settings.latest_run_path)
    return summary
