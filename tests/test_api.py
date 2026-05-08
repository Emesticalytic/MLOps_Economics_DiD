from __future__ import annotations

from fastapi.testclient import TestClient

from world_bank_mlops.api.main import app


def test_root_endpoint_lists_core_routes() -> None:
    client = TestClient(app)
    response = client.get("/")

    assert response.status_code == 200
    payload = response.json()
    assert payload["service"] == "Economic Causal Inference API"
    assert "/predict" in payload["endpoints"]
