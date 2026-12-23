import pytest
import api.main as api_module
from fastapi.testclient import TestClient
from api.main import app, limiter

TEST_KEY = "test-key-only"

HEADERS = {"X-API-Key": TEST_KEY}


@pytest.fixture
def client(monkeypatch, ci_artifacts):

    monkeypatch.setenv("API_KEY", TEST_KEY)

    if ci_artifacts is not None:
        monkeypatch.setattr(
            api_module, "ROOT", ci_artifacts
        )

    limiter.reset()

    with TestClient(app) as client:
        yield client


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_missing_key(client):

    response = client.get("/v1/forecast")

    assert response.status_code == 401


def test_wrong_key(client):

    response = client.get(
        "/v1/forecast",
        headers={"X-API-Key": "wrong-key"}
    )

    assert response.status_code == 401


def test_forecast(client):

    response = client.get(
        "/v1/forecast",
        headers=HEADERS
    )

    assert response.status_code == 200
    assert response.json()["predicted_ipc"] > 0


def test_model_info(client):

    response = client.get(
        "/v1/model-info",
        headers=HEADERS
    )

    assert response.status_code == 200
    assert "version" in response.json()


def test_prediction(client):

    response = client.post(
        "/v1/predict",
        headers=HEADERS,
        json={"lag_1": 119.6, "lag_2": 118.8}
    )

    assert response.status_code == 200
    assert "predicted_ipc" in response.json()


def test_negative_value(client):

    response = client.post(
        "/v1/predict",
        headers=HEADERS,
        json={"lag_1": -10, "lag_2": 100}
    )

    assert response.status_code == 422


def test_missing_field(client):

    response = client.post(
        "/v1/predict",
        headers=HEADERS,
        json={"lag_1": 119.6}
    )

    assert response.status_code == 422


def test_unknown_field(client):

    response = client.post(
        "/v1/predict",
        headers=HEADERS,
        json={
            "lag_1": 119.6,
            "lag_2": 118.8,
            "unknown": 123
        }
    )

    assert response.status_code == 422


def test_rate_limit(client):

    for _ in range(10):

        response = client.get(
            "/v1/forecast",
            headers=HEADERS
        )

        assert response.status_code == 200

    response = client.get(
        "/v1/forecast",
        headers=HEADERS
    )

    assert response.status_code == 429