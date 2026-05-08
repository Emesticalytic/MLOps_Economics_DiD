"""Exploratory plots and data profiling artifacts."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from world_bank_mlops.config.settings import Settings
from world_bank_mlops.utils.io import save_json
from world_bank_mlops.visualization.style import PALETTE, set_project_style

matplotlib.use("Agg")


def create_eda_artifacts(df: pd.DataFrame, settings: Settings) -> list[Path]:
    """Generate a compact set of reusable EDA outputs."""

    settings.eda_dir.mkdir(parents=True, exist_ok=True)
    set_project_style()
    artifacts: list[Path] = []

    trend_path = settings.eda_dir / "gdp_trend_by_country.png"
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(
        data=df,
        x="year",
        y="gdp_per_capita",
        hue="country",
        marker="o",
        ax=ax,
    )
    ax.set_title("GDP Per Capita Trend by Country")
    ax.set_ylabel("GDP per capita (current US$)")
    fig.tight_layout()
    fig.savefig(trend_path, dpi=160)
    plt.close(fig)
    artifacts.append(trend_path)

    missing_path = settings.eda_dir / "missing_values.png"
    missing_summary = (
        df.isna().mean().sort_values(ascending=False).rename("missing_ratio").reset_index()
    )
    missing_summary.columns = ["column", "missing_ratio"]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=missing_summary, x="missing_ratio", y="column", color=PALETTE["world_bank_blue"], ax=ax)
    ax.set_title("Missing Value Ratio by Column")
    ax.set_xlabel("Missing ratio")
    fig.tight_layout()
    fig.savefig(missing_path, dpi=160)
    plt.close(fig)
    artifacts.append(missing_path)

    corr_path = settings.eda_dir / "feature_correlation_heatmap.png"
    numeric_columns = [
        "gdp_per_capita",
        "life_expectancy",
        "population_total",
        "renewable_energy_pct",
        "unemployment_pct",
        "inflation_pct",
        "log_population_total",
    ]
    corr = df[numeric_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f", ax=ax)
    ax.set_title("Numeric Feature Correlation")
    fig.tight_layout()
    fig.savefig(corr_path, dpi=160)
    plt.close(fig)
    artifacts.append(corr_path)

    boxplot_path = settings.eda_dir / "gdp_boxplot_by_country.png"
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=df, x="country", y="gdp_per_capita", color=PALETTE["teal"], ax=ax)
    ax.set_title("GDP Per Capita Distribution by Country")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(boxplot_path, dpi=160)
    plt.close(fig)
    artifacts.append(boxplot_path)

    profile_path = settings.eda_dir / "eda_profile.json"
    save_json(
        {
            "row_count": int(len(df)),
            "country_count": int(df["country"].nunique()),
            "year_min": int(df["year"].min()),
            "year_max": int(df["year"].max()),
            "target_mean": float(df["gdp_per_capita"].mean()),
            "target_std": float(df["gdp_per_capita"].std()),
        },
        profile_path,
    )
    artifacts.append(profile_path)

    return artifacts
