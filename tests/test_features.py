from __future__ import annotations

import pandas as pd

from world_bank_mlops.config.settings import Settings
from world_bank_mlops.features.engineering import add_derived_features
from world_bank_mlops.features.preprocessing import build_outlier_report, split_dataset


def _sample_panel() -> pd.DataFrame:
    rows = []
    for country, country_name, multiplier in [
        ("USA", "United States", 1.3),
        ("GBR", "United Kingdom", 1.1),
        ("DEU", "Germany", 1.0),
    ]:
        for year in range(2010, 2025):
            rows.append(
                {
                    "country": country,
                    "country_name": country_name,
                    "year": year,
                    "gdp_per_capita": 25000 + (year - 2010) * 900 * multiplier,
                    "life_expectancy": 75 + (year - 2010) * 0.1,
                    "population_total": 5_000_000 + (year - 2010) * 125_000 * multiplier,
                    "renewable_energy_pct": 10 + (year - 2010) * 0.5,
                    "unemployment_pct": 8 - (year - 2010) * 0.08,
                    "inflation_pct": 2 + ((year - 2010) % 3) * 0.2,
                }
            )
    return pd.DataFrame(rows)


def test_feature_engineering_adds_did_columns() -> None:
    settings = Settings(treatment_countries=["USA", "GBR"], policy_year=2021)
    engineered = add_derived_features(_sample_panel(), settings)

    assert {"treatment", "post_treatment", "did_term", "log_population_total"}.issubset(
        engineered.columns
    )
    assert engineered.loc[(engineered["country"] == "USA") & (engineered["year"] == 2024), "did_term"].item() == 1
    assert engineered.loc[(engineered["country"] == "DEU") & (engineered["year"] == 2024), "did_term"].item() == 0


def test_time_split_produces_non_empty_sets() -> None:
    settings = Settings(train_end_year=2020, validation_end_year=2023, test_start_year=2024)
    engineered = add_derived_features(_sample_panel(), settings)
    split = split_dataset(engineered, settings)

    assert split.train["year"].max() == 2020
    assert split.validation["year"].min() == 2021
    assert split.test["year"].min() == 2024
    assert not split.train.empty
    assert not split.validation.empty
    assert not split.test.empty


def test_outlier_report_returns_expected_keys() -> None:
    settings = Settings()
    engineered = add_derived_features(_sample_panel(), settings)
    report = build_outlier_report(engineered, settings.outlier_columns)

    assert "gdp_per_capita" in report
    assert "count" in report["gdp_per_capita"]
    assert "ratio" in report["gdp_per_capita"]
