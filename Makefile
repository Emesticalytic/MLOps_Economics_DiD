PYTHON ?= python3

.PHONY: install train train-mlflow api notebook test lint docker-up docker-down mlflow-ui

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

train:
	$(PYTHON) scripts/run_pipeline.py

train-mlflow:
	ENABLE_MLFLOW=true $(PYTHON) scripts/run_pipeline.py --enable-mlflow

api:
	PYTHONPATH=src uvicorn world_bank_mlops.api.main:app --host 0.0.0.0 --port 8000 --reload

notebook:
	$(PYTHON) -m jupyter lab

test:
	PYTHONPATH=src $(PYTHON) -m pytest

lint:
	ruff check src tests scripts

docker-up:
	docker compose up --build

docker-down:
	docker compose down

mlflow-ui:
	mlflow ui --backend-store-uri ./mlruns --port 5000
