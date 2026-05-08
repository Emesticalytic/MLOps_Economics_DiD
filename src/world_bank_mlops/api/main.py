"""FastAPI serving layer for the Economic Causal Inference project."""
from __future__ import annotations

from time import perf_counter
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from world_bank_mlops.config.settings import get_settings
from world_bank_mlops.monitoring.metrics import (
    API_EXCEPTIONS,
    API_REQUESTS,
    PREDICTIONS,
    REQUEST_LATENCY,
    TRAINING_RUNS,
)
from world_bank_mlops.pipeline import run_training_pipeline
from world_bank_mlops.utils.io import read_json

settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.api_version,
)


class TrainRequest(BaseModel):
    refresh_data: bool = False
    create_eda: bool = True


class PredictionRecord(BaseModel):
    country: str = Field(min_length=3, max_length=3)
    year: int = Field(ge=1960, le=2100)
    life_expectancy: Optional[float] = None
    population_total: Optional[float] = None
    renewable_energy_pct: Optional[float] = None
    unemployment_pct: Optional[float] = None
    inflation_pct: Optional[float] = None


class PredictionRequest(BaseModel):
    records: list[PredictionRecord]


def _load_latest_model() -> Any:
    model_path = settings.latest_model_dir / settings.latest_model_filename
    if not model_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No trained model found yet. Run the training pipeline first.",
        )
    return joblib.load(model_path)


def _load_model_metadata() -> dict[str, Any]:
    metadata_path = settings.latest_model_dir / settings.latest_metadata_filename
    return read_json(metadata_path)


def _records_to_frame(records: list[PredictionRecord]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in records:
        population_total = record.population_total
        log_population_total = (
            float(np.log1p(population_total)) if population_total is not None else float("nan")
        )
        treatment = 1 if record.country.upper() in settings.treatment_countries else 0
        post_treatment = 1 if record.year >= settings.policy_year else 0
        rows.append(
            {
                "country": record.country.upper(),
                "year": record.year,
                "life_expectancy": record.life_expectancy,
                "renewable_energy_pct": record.renewable_energy_pct,
                "unemployment_pct": record.unemployment_pct,
                "inflation_pct": record.inflation_pct,
                "log_population_total": log_population_total,
                "treatment": treatment,
                "post_treatment": post_treatment,
                "did_term": treatment * post_treatment,
            }
        )
    return pd.DataFrame(rows, columns=settings.feature_columns)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):  # type: ignore[override]
    path = request.url.path
    method = request.method
    start = perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        API_EXCEPTIONS.labels(path=path, exception_type=type(exc).__name__).inc()
        API_REQUESTS.labels(method=method, path=path, status="500").inc()
        REQUEST_LATENCY.labels(method=method, path=path).observe(perf_counter() - start)
        raise

    API_REQUESTS.labels(method=method, path=path, status=str(response.status_code)).inc()
    REQUEST_LATENCY.labels(method=method, path=path).observe(perf_counter() - start)
    return response


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": settings.app_name,
        "version": settings.api_version,
        "data_source": "World Bank Open Data",
        "docs": "/docs",
        "endpoints": [
            "/health",
            "/model/summary",
            "/data/latest",
            "/train",
            "/predict",
            "/metrics",
        ],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_available": (settings.latest_model_dir / settings.latest_model_filename).exists(),
        "processed_data_available": settings.processed_panel_path.exists(),
    }


@app.get("/model/summary")
def model_summary() -> dict[str, Any]:
    metadata = _load_model_metadata()
    if not metadata:
        raise HTTPException(status_code=404, detail="No model metadata found yet.")
    return metadata


@app.get("/data/latest")
def data_latest(limit: int = 10) -> dict[str, Any]:
    if not settings.processed_panel_path.exists():
        raise HTTPException(status_code=404, detail="No processed dataset found yet.")

    df = pd.read_csv(settings.processed_panel_path)
    preview = df.head(limit).to_dict(orient="records")
    return {
        "rows": int(len(df)),
        "columns": df.columns.tolist(),
        "preview": preview,
    }


@app.post("/train")
def train_model(payload: TrainRequest) -> dict[str, Any]:
    try:
        summary = run_training_pipeline(
            refresh_data=payload.refresh_data,
            create_eda=payload.create_eda,
        )
    except Exception as exc:
        TRAINING_RUNS.labels(status="failed").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    TRAINING_RUNS.labels(status="success").inc()
    return summary


@app.post("/predict")
def predict(payload: PredictionRequest) -> JSONResponse:
    if not payload.records:
        raise HTTPException(status_code=400, detail="At least one record is required.")

    model = _load_latest_model()
    metadata = _load_model_metadata()
    frame = _records_to_frame(payload.records)
    predictions = model.predict(frame)
    model_name = metadata.get("selected_model", "unknown")
    PREDICTIONS.labels(model_name=model_name).inc(len(predictions))

    response = [
        {
            "country": record.country.upper(),
            "year": record.year,
            "predicted_gdp_per_capita": round(float(prediction), 2),
        }
        for record, prediction in zip(payload.records, predictions)
    ]
    return JSONResponse(content={"model_name": model_name, "predictions": response})


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
