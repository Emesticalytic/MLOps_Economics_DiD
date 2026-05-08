FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --upgrade pip && pip install .

COPY scripts ./scripts
COPY monitoring ./monitoring

RUN mkdir -p /app/data/raw /app/data/processed /app/artifacts /app/models/latest /app/mlruns

EXPOSE 8000
EXPOSE 5000

CMD ["uvicorn", "world_bank_mlops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
