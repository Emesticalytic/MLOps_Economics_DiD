"""Application settings for the Economic Causal Inference project."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass
class Settings:
    """Central configuration shared across the pipeline and API."""

    app_name: str = "Economic Causal Inference API"
    app_description: str = (
        "Production API for macroeconomic modeling and causal-inference-style analysis "
        "using public indicator data."
    )
    api_version: str = "1.0.0"
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[3])
    world_bank_base_url: str = "https://api.worldbank.org/v2/country/{country}/indicators/{indicator}"
    source_url: str = "https://data.worldbank.org"
    license_name: str = "CC BY 4.0"
    start_year: int = 2010
    end_year: int = 2024
    policy_year: int = 2021
    train_end_year: int = 2021
    validation_end_year: int = 2023
    test_start_year: int = 2024
    timeout_seconds: int = 15
    random_state: int = 42
    enable_mlflow: bool = field(
        default_factory=lambda: os.getenv("ENABLE_MLFLOW", "false").lower()
        in {"1", "true", "yes", "on"}
    )
    mlflow_tracking_uri: str = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    )
    mlflow_experiment_name: str = "economic-causal-inference-pipeline"
    model_name: str = "economic_causal_inference_regressor"
    latest_model_filename: str = "model.joblib"
    latest_metadata_filename: str = "model_metadata.json"
    countries: list[str] = field(
        default_factory=lambda: [
            "USA",
            "GBR",
            "FRA",
            "DEU",
            "ITA",
            "ESP",
            "NLD",
            "BEL",
            "SWE",
            "DNK",
        ]
    )
    treatment_countries: list[str] = field(default_factory=lambda: ["USA", "GBR", "FRA"])
    indicator_map: dict[str, str] = field(
        default_factory=lambda: {
            "NY.GDP.PCAP.CD": "gdp_per_capita",
            "SP.DYN.LE00.IN": "life_expectancy",
            "SP.POP.TOTL": "population_total",
            "EG.FEC.RNEW.ZS": "renewable_energy_pct",
            "SL.UEM.TOTL.ZS": "unemployment_pct",
            "FP.CPI.TOTL.ZG": "inflation_pct",
        }
    )

    def __post_init__(self) -> None:
        self.base_dir = Path(self.base_dir)

    @property
    def raw_data_dir(self) -> Path:
        return self.base_dir / "data" / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.base_dir / "data" / "processed"

    @property
    def artifacts_dir(self) -> Path:
        return self.base_dir / "artifacts"

    @property
    def eda_dir(self) -> Path:
        return self.artifacts_dir / "eda"

    @property
    def models_dir(self) -> Path:
        return self.base_dir / "models"

    @property
    def latest_model_dir(self) -> Path:
        return self.models_dir / "latest"

    @property
    def raw_long_data_path(self) -> Path:
        return self.raw_data_dir / "world_bank_indicator_long.csv"

    @property
    def raw_metadata_path(self) -> Path:
        return self.raw_data_dir / "metadata.json"

    @property
    def processed_panel_path(self) -> Path:
        return self.processed_data_dir / "world_bank_modeling_panel.csv"

    @property
    def data_quality_report_path(self) -> Path:
        return self.artifacts_dir / "data_quality_report.json"

    @property
    def outlier_report_path(self) -> Path:
        return self.artifacts_dir / "outlier_report.json"

    @property
    def latest_run_path(self) -> Path:
        return self.artifacts_dir / "latest_run.json"

    @property
    def target_column(self) -> str:
        return "gdp_per_capita"

    @property
    def categorical_features(self) -> list[str]:
        return ["country"]

    @property
    def numeric_features(self) -> list[str]:
        return [
            "year",
            "life_expectancy",
            "renewable_energy_pct",
            "unemployment_pct",
            "inflation_pct",
            "log_population_total",
            "treatment",
            "post_treatment",
            "did_term",
        ]

    @property
    def feature_columns(self) -> list[str]:
        return self.categorical_features + self.numeric_features

    @property
    def modeling_columns(self) -> list[str]:
        return list(
            dict.fromkeys(
                ["country", "country_name", "year"]
                + self.feature_columns
                + [self.target_column, "population_total"]
            )
        )

    @property
    def outlier_columns(self) -> list[str]:
        return [
            "gdp_per_capita",
            "life_expectancy",
            "renewable_energy_pct",
            "unemployment_pct",
            "inflation_pct",
            "log_population_total",
        ]

    def ensure_directories(self) -> None:
        for path in (
            self.raw_data_dir,
            self.processed_data_dir,
            self.artifacts_dir,
            self.eda_dir,
            self.models_dir,
            self.latest_model_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings object."""

    settings = Settings()
    settings.ensure_directories()
    return settings
