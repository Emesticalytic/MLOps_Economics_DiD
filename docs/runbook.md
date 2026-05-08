# Runbook

This runbook is the practical guide for starting, testing, and troubleshooting the project.

## 1. Local Python Setup

```bash
cd world_bank_mlops
/opt/homebrew/bin/python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## 2. Run The Pipeline

Use cached data:

```bash
python scripts/run_pipeline.py
```

Refresh from source when network access is available:

```bash
python scripts/run_pipeline.py --refresh-data
```

Track the run in MLflow:

```bash
ENABLE_MLFLOW=true python scripts/run_pipeline.py --enable-mlflow
```

## 3. Start Learning Mode

```bash
python -m jupyter lab
```

Notebook:

- `notebooks/01_world_bank_mlops_step_by_step.ipynb`

## 4. Start Local API

```bash
PYTHONPATH=src uvicorn world_bank_mlops.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Useful URLs:

- Swagger: `http://127.0.0.1:8000/docs`
- MLflow UI: `http://127.0.0.1:5000`

## 5. Start Container Stack

```bash
docker compose up --build
```

Container URLs:

- Docker API: `http://127.0.0.1:8001/docs`
- Docker MLflow: `http://127.0.0.1:5001`
- Prometheus: `http://127.0.0.1:9090`
- Grafana: `http://127.0.0.1:3000`

Grafana login:

- username: `admin`
- password: `admin`

## 6. Verify End-To-End

1. Run `POST /predict` in Swagger.
2. Open MLflow and confirm the run exists.
3. Open Grafana and confirm request traffic appears.

## 7. Troubleshooting

### Grafana shows no data

- Confirm Prometheus is up.
- Confirm you are testing the Docker API on port `8001`, not the host API on `8000`, when using the Docker monitoring stack.
- Refresh the Grafana dashboard after making a few requests.

### `pyarrow` install fails

- Use Python `3.11` or `3.12`.
- Avoid Python `3.14` for this project.

### World Bank refresh fails

- That usually means no internet access or DNS resolution issues.
- Use cached data by running `python scripts/run_pipeline.py` without `--refresh-data`.
