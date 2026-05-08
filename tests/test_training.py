from __future__ import annotations

from pathlib import Path

import pandas as pd

from world_bank_mlops.config.settings import Settings
from world_bank_mlops.features.engineering import add_derived_features
from world_bank_mlops.features.preprocessing import split_dataset
from world_bank_mlops.modeling.train import train_and_select_model


def _sample_panel() -> pd.DataFrame:
    rows = []
    for country, country_name, multiplier in [
        ("USA", "United States", 1.30),
        ("GBR", "United Kingdom", 1.15),
        ("FRA", "France", 1.10),
        ("DEU", "Germany", 1.00),
    ]:
        for year in range(2010, 2025):
            rows.append(
                {
                    "country": country,
                    "country_name": country_name,
                    "year": year,
                    "gdp_per_capita": 20000 + (year - 2010) * 1100 * multiplier,
                    "life_expectancy": 74 + (year - 2010) * 0.15,
                    "population_total": 8_000_000 + (year - 2010) * 150_000 * multiplier,
                    "renewable_energy_pct": 8 + (year - 2010) * 0.6,
                    "unemployment_pct": 9 - (year - 2010) * 0.12,
                    "inflation_pct": 1.5 + ((year - 2010) % 4) * 0.15,
                }
            )
    return pd.DataFrame(rows)


def test_training_produces_model_artifacts(tmp_path: Path) -> None:
    settings = Settings(
        base_dir=tmp_path,
        train_end_year=2020,
        validation_end_year=2023,
        test_start_year=2024,
    )
    settings.ensure_directories()
    modeled = add_derived_features(_sample_panel(), settings)
    split = split_dataset(modeled, settings)

    result = train_and_select_model(split, settings)

    assert result.selected_model in {"ridge", "random_forest"}
    assert result.model_path.exists()
    assert result.metadata_path.exists()
    assert (settings.latest_model_dir / settings.latest_model_filename).exists()
