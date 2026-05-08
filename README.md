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
```

## Learner Path

If you want to work through the project step by step in Jupyter, start here:

- `notebooks/01_world_bank_mlops_step_by_step.ipynb`

This notebook walks through:

- loading the cached World Bank data
- cleaning and feature engineering
- treatment and control variables
- EDA and visual generation
- training the model
- locating artifacts
- preparing MLflow, API, Docker, Prometheus, and Grafana

Phase 2 support documents:

- `docs/architecture.md`
- `docs/runbook.md`
- `docs/phase2-roadmap.md`

## Step-By-Step Workflow

1. Install dependencies.
2. Download raw indicator data from the World Bank API.
3. Build a wide panel dataset keyed by `country` and `year`.
4. Clean, validate, and enrich the panel with policy and modeling features.
5. Create EDA artifacts and data quality reports.
6. Split data by year into train, validation, and test sets.
7. Clip outliers inside the preprocessing pipeline.
8. Compare multiple regression models.
9. Log metrics and artifacts to MLflow.
10. Save the latest production model locally.
11. Serve predictions with FastAPI.
12. Scrape API metrics with Prometheus and visualize them in Grafana.

## Local Setup

```bash
cd world_bank_mlops
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Recommended Python version:

- Use Python `3.11` or `3.12`
- Do not use Python `3.14` for this project yet, because some ML dependencies such as `pyarrow` may fail to install

Helpful commands:

```bash
make install
make train
make train-mlflow
make api
make notebook
make docker-up
```

## Run The Pipeline

```bash
python scripts/run_pipeline.py --refresh-data
```

If you already have cached raw data and just want to generate visuals and the trained model again, run:

```bash
python scripts/run_pipeline.py
```

If you want MLflow tracking enabled for that run, use:

```bash
ENABLE_MLFLOW=true python scripts/run_pipeline.py --enable-mlflow
```

Outputs include:

- `data/raw/world_bank_indicator_long.csv`
- `data/raw/metadata.json`
- `data/processed/world_bank_modeling_panel.csv`
- `artifacts/data_quality_report.json`
- `artifacts/outlier_report.json`
- `artifacts/eda/*.png`
- `models/latest/model.joblib`
- `models/latest/model_metadata.json`
- `artifacts/latest_run.json`

Current visual output location:

- `artifacts/eda/`

## Run The API

```bash
PYTHONPATH=src uvicorn world_bank_mlops.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Useful endpoints:

- `GET /`
- `GET /health`
- `GET /model/summary`
- `GET /data/latest`
- `POST /train`
- `POST /predict`
- `GET /metrics`

## Docker Compose

```bash
docker compose up --build
```

Services:

- Host API for learning mode: [http://localhost:8000/docs](http://localhost:8000/docs)
- Container API: [http://localhost:8001/docs](http://localhost:8001/docs)
- Host MLflow UI: [http://localhost:5000](http://localhost:5000)
- Container MLflow: [http://localhost:5001](http://localhost:5001)
- Prometheus: [http://localhost:9090](http://localhost:9090)
- Grafana: [http://localhost:3000](http://localhost:3000)

Grafana defaults:

- Username: `admin`
- Password: `admin`

## Notes

- The training split is time-aware to avoid random leakage across years.
- Outlier handling is implemented as a reusable scikit-learn transformer.
- MLflow logging is optional at runtime: if the package is missing, training still completes and logs a warning.
- The Docker monitoring stack is intended to watch the container API on port `8001`.
