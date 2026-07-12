# Economic Causal Inference MLOps Project

This project turns a simple GDP analysis workflow into a clean, production-style MLOps system. It uses public World Bank indicator data, prepares a modeling dataset, runs EDA, trains and tracks models with MLflow, serves predictions with FastAPI, and exposes Prometheus metrics for Grafana dashboards.

## Problem Framing

- Goal: predict `gdp_per_capita` for a country-year panel using other public World Bank indicators.
- Data source: World Bank Open Data API.
- Target: `NY.GDP.PCAP.CD` (`gdp_per_capita`).
- Extra features: life expectancy, population, renewable energy share, unemployment, inflation, plus policy-style treatment indicators for DiD-inspired analysis.

## Stack

- Python package layout under `src/`
- `requests` + `pandas` for ingestion and cleaning
- `matplotlib` + `seaborn` for EDA
- `scikit-learn` for preprocessing, outlier clipping, training, and evaluation
- `mlflow` for experiment tracking
- `FastAPI` for serving
- `Prometheus` + `Grafana` for monitoring
- Docker and Docker Compose for local deployment

## Project Layout

```text
world_bank_mlops/
├── Dockerfile
├── docker-compose.yml
├── monitoring/
├── notebooks/
├── scripts/run_pipeline.py
├── src/world_bank_mlops/
│   ├── analysis/eda.py
│   ├── api/main.py
│   ├── config/settings.py
│   ├── data/world_bank_client.py
│   ├── features/
│   ├── modeling/
│   ├── monitoring/metrics.py
│   ├── pipeline.py
│   └── visualization/style.py
└── tests/
