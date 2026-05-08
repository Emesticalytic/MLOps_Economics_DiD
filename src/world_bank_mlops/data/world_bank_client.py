"""World Bank API client and dataset preparation helpers."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd
import requests

from world_bank_mlops.config.settings import Settings

logger = logging.getLogger(__name__)


class WorldBankClient:
    """Thin client for downloading indicator data from the World Bank API."""

    def __init__(self, settings: Settings, session: Optional[requests.Session] = None) -> None:
        self.settings = settings
        self.session = session or requests.Session()

    def fetch_indicator(self, country: str, indicator_code: str) -> list[dict[str, Any]]:
        """Fetch one indicator for one country across the configured date range."""

        url = self.settings.world_bank_base_url.format(
            country=country,
            indicator=indicator_code,
        )
        params = {
            "format": "json",
            "date": f"{self.settings.start_year}:{self.settings.end_year}",
            "per_page": 20000,
        }
        response = self.session.get(url, params=params, timeout=self.settings.timeout_seconds)
        response.raise_for_status()
        payload = response.json()
        return payload[1] if len(payload) > 1 and payload[1] else []

    def download_panel(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Download all configured indicators and return a long-format dataframe."""

        records: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []

        for country in self.settings.countries:
            for indicator_code, feature_name in self.settings.indicator_map.items():
                try:
                    for record in self.fetch_indicator(country, indicator_code):
                        value = record.get("value")
                        if value is None:
                            continue

                        records.append(
                            {
                                "country": country,
                                "country_name": record.get("country", {}).get("value", country),
                                "year": int(record["date"]),
                                "indicator_code": indicator_code,
                                "feature_name": feature_name,
                                "value": float(value),
                                "indicator_name": record.get("indicator", {}).get(
                                    "value", indicator_code
                                ),
                                "data_source": "World Bank",
                                "license": self.settings.license_name,
                            }
                        )
                except requests.RequestException as exc:
                    logger.warning(
                        "Failed to download %s for %s: %s",
                        indicator_code,
                        country,
                        exc,
                    )
                    failures.append({"country": country, "indicator_code": indicator_code})

        if not records:
            raise RuntimeError("No data was downloaded from the World Bank API.")

        df = pd.DataFrame(records).sort_values(["country", "year", "indicator_code"])
        metadata = {
            "source": "World Bank Open Data",
            "source_url": self.settings.source_url,
            "license": self.settings.license_name,
            "countries": self.settings.countries,
            "indicator_map": self.settings.indicator_map,
            "time_range": f"{self.settings.start_year}-{self.settings.end_year}",
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "row_count": int(len(df)),
            "failed_requests": failures,
        }
        return df, metadata


def build_wide_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot the long-format indicator table into a modeling panel."""

    wide_df = (
        raw_df.pivot_table(
            index=["country", "country_name", "year"],
            columns="feature_name",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
        .sort_values(["country", "year"])
    )
    wide_df.columns.name = None
    return wide_df


def clean_panel_dataset(df: pd.DataFrame, settings: Settings) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Basic cleaning, missing-value treatment, and quality reporting."""

    initial_rows = len(df)
    working = df.copy()
    working = working.drop_duplicates(subset=["country", "year"], keep="last")

    numeric_columns = [column for column in working.columns if column not in {"country", "country_name"}]
    for column in numeric_columns:
        working[column] = pd.to_numeric(working[column], errors="coerce")

    working = working[working["year"].between(settings.start_year, settings.end_year)]
    fill_columns = [column for column in working.columns if column not in {"country", "country_name", settings.target_column}]
    for column in fill_columns:
        working[column] = working.groupby("country")[column].transform(lambda series: series.ffill().bfill())

    working = working.dropna(subset=[settings.target_column]).sort_values(["country", "year"])
    quality_report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(working)),
        "duplicates_removed": int(initial_rows - len(df.drop_duplicates(subset=["country", "year"], keep="last"))),
        "countries": sorted(working["country"].unique().tolist()),
        "year_range": [int(working["year"].min()), int(working["year"].max())],
        "missing_by_column": {
            column: int(value) for column, value in working.isna().sum().sort_values(ascending=False).items()
        },
    }
    return working.reset_index(drop=True), quality_report
