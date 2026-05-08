# Architecture

This Phase 2 document explains how the project fits together as one system.

## Flow

```mermaid
flowchart LR
    A["World Bank API or cached raw CSV"] --> B["Data ingestion layer"]
    B --> C["Cleaning and validation"]
    C --> D["Feature engineering"]
    D --> E["EDA artifacts"]
    D --> F["Train/validation/test split"]
    F --> G["Model training and selection"]
    G --> H["Saved model artifacts"]
    G --> I["MLflow experiment tracking"]
    H --> J["FastAPI prediction service"]
    J --> K["Prometheus metrics scrape"]
    K --> L["Grafana dashboard"]
```

## Layers

- `data/world_bank_client.py`: downloads and reshapes indicator data.
- `features/`: creates treatment, post-treatment, DiD, and preprocessing logic.
- `analysis/eda.py`: saves visual artifacts and data profiles.
- `modeling/train.py`: compares models and saves the winning pipeline.
- `modeling/tracking.py`: logs runs and artifacts to MLflow when enabled.
- `api/main.py`: exposes `/predict`, `/train`, `/metrics`, and inspection endpoints.
- `monitoring/prometheus/prometheus.yml`: tells Prometheus where to scrape metrics.
- `monitoring/grafana/dashboards/world-bank-mlops.json`: dashboard definition.

## Local Modes

There are two useful ways to run the project:

1. Host mode
   Use the notebook, local `uvicorn`, and local MLflow UI for learning and debugging.

2. Container mode
   Use Docker Compose to bring up the API, Prometheus, Grafana, and a containerized MLflow service.

## Why This Matters

Phase 1 proved the project works.

Phase 2 makes the system easier to explain, maintain, test, and present as an MLOps portfolio project.
