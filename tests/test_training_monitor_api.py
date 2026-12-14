"""
NeuralForge AI — Training Monitor API Tests.

CPU-only integration tests.
No real GPU allocation or training.
"""

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import training_monitor_api


MODEL = "qwen25_1_5b_lora_v2"
PREFIX = "/api/training-monitor"


@pytest.fixture
def client(monkeypatch):

    service = training_monitor_api.service

    monkeypatch.setattr(
        service,
        "get_processes",
        lambda: {
            "status": "online",
            "active_training_processes": 1,
            "training_detected": True,
            "processes": [
                {
                    "pid": 12345,
                    "model_name": MODEL,
                    "status": "running",
                    "device": "cuda",
                }
            ],
        },
    )

    monkeypatch.setattr(
        service,
        "get_gpu",
        lambda: {
            "status": "online",
            "gpu_count": 1,
            "gpus": [
                {
                    "name": "Test GPU",
                    "temperature_c": 40,
                    "memory_total_mb": 8192,
                    "memory_used_mb": 6000,
                    "gpu_utilization": 38,
                }
            ],
        },
    )

    monkeypatch.setattr(
        service,
        "get_models",
        lambda: {
            "status": "online",
            "total_models": 1,
            "models": [
                {
                    "model_name": MODEL,
                    "global_step": 900,
                    "max_steps": 1200,
                }
            ],
        },
    )

    monkeypatch.setattr(
        service,
        "get_metrics",
        lambda model_name: {
            "status": "online",
            "model_name": model_name,
            "global_step": 900,
            "max_steps": 1200,
            "remaining_steps": 300,
            "progress": 75.0,
            "training_loss": 0.165,
            "validation_loss": 0.173,
            "history": [],
        },
    )

    monkeypatch.setattr(
        service,
        "get_eta",
        lambda model_name: {
            "status": "online",
            "model_name": model_name,
            "current_step": 900,
            "target_steps": 1200,
            "remaining_steps": 300,
            "progress": 75.0,
            "seconds_per_step": 5.71,
            "steps_per_minute": 10.51,
            "estimated_remaining_seconds": 1713,
        },
    )

    app = FastAPI()

    app.include_router(
        training_monitor_api.router,
    )

    with TestClient(app) as test_client:
        yield test_client


# ==========================================
# STATUS
# ==========================================


def test_monitor_status(client):
    response = client.get(f"{PREFIX}/status")
    assert response.status_code == 200
    assert response.json()["status"] == "online"


def test_monitor_version(client):
    response = client.get(f"{PREFIX}/status")
    assert response.json()["version"] == "1.0.0"


def test_monitor_read_only(client):
    response = client.get(f"{PREFIX}/status")
    assert response.json()["mode"] == "read_only"


def test_monitor_capabilities(client):
    response = client.get(f"{PREFIX}/status")
    capabilities = response.json()["capabilities"]

    assert capabilities["process_monitoring"] is True
    assert capabilities["gpu_monitoring"] is True
    assert capabilities["checkpoint_metrics"] is True
    assert capabilities["eta_estimation"] is True


def test_monitor_safety_capabilities(client):
    response = client.get(f"{PREFIX}/status")
    capabilities = response.json()["capabilities"]

    assert capabilities["automatic_training"] is False
    assert capabilities["automatic_recovery"] is False
    assert capabilities["process_termination"] is False
    assert capabilities["live_step_tracking"] is False


# ==========================================
# PROCESS MONITOR
# ==========================================


def test_monitor_processes(client):
    response = client.get(f"{PREFIX}/processes")
    assert response.status_code == 200
    data = response.json()

    assert data["active_training_processes"] == 1
    assert data["training_detected"] is True


def test_monitor_process_details(client):
    response = client.get(f"{PREFIX}/processes")
    process = response.json()["processes"][0]

    assert process["pid"] == 12345
    assert process["device"] == "cuda"
    assert process["status"] == "running"


# ==========================================
# GPU MONITOR
# ==========================================


def test_monitor_gpu(client):
    response = client.get(f"{PREFIX}/gpu")

    assert response.status_code == 200
    assert response.json()["gpu_count"] == 1


def test_monitor_gpu_details(client):
    response = client.get(f"{PREFIX}/gpu")
    gpu = response.json()["gpus"][0]

    assert gpu["temperature_c"] == 40
    assert gpu["memory_total_mb"] == 8192
    assert gpu["memory_used_mb"] == 6000


# ==========================================
# MODELS
# ==========================================


def test_monitor_models(client):
    response = client.get(f"{PREFIX}/models")
    assert response.status_code == 200
    assert response.json()["total_models"] == 1


# ==========================================
# METRICS
# ==========================================


def test_monitor_metrics(client):
    response = client.get(
        f"{PREFIX}/metrics/{MODEL}"
    )

    assert response.status_code == 200
    data = response.json()

    assert data["model_name"] == MODEL
    assert data["global_step"] == 900
    assert data["max_steps"] == 1200


def test_monitor_metrics_progress(client):
    response = client.get(
        f"{PREFIX}/metrics/{MODEL}"
    )

    data = response.json()
    assert data["progress"] == 75.0
    assert data["remaining_steps"] == 300


# ==========================================
# ETA
# ==========================================


def test_monitor_eta(client):
    response = client.get(
        f"{PREFIX}/eta/{MODEL}"
    )

    assert response.status_code == 200
    data = response.json()

    assert data["current_step"] == 900
    assert data["remaining_steps"] == 300


def test_monitor_eta_speed(client):
    response = client.get(
        f"{PREFIX}/eta/{MODEL}"
    )

    data = response.json()

    assert data["seconds_per_step"] == 5.71
    assert data["steps_per_minute"] == 10.51


# ==========================================
# MODEL SUMMARY
# ==========================================


def test_monitor_model_summary(client):
    response = client.get(
        f"{PREFIX}/model/{MODEL}"
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert data["model_name"] == MODEL
    assert "metrics" in data
    assert "eta" in data


# ==========================================
# FULL SUMMARY
# ==========================================


def test_monitor_full_summary(client):
    response = client.get(f"{PREFIX}/summary")
    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "online"
    assert data["selected_model"] == MODEL
    assert data["failed_components"] == []

    assert "processes" in data
    assert "gpu" in data
    assert "model" in data


def test_monitor_custom_model(client):
    response = client.get(
        f"{PREFIX}/summary",
        params={"model_name": "custom_model"},
    )

    assert response.status_code == 200

    assert (
        response.json()["selected_model"]
        == "custom_model"
    )


def test_monitor_summary_safety(client):
    response = client.get(f"{PREFIX}/summary")
    safety = response.json()["safety"]

    assert safety["read_only"] is True
    assert safety["training_started"] is False
    assert safety["processes_modified"] is False
    assert safety["model_weights_loaded"] is False

@pytest.mark.parametrize(
    "endpoint",
    ["metrics", "eta", "model"],
)
def test_invalid_model_name(client, endpoint):
    response = client.get(
        f"{PREFIX}/{endpoint}/invalid!model"
    )
    assert response.status_code == 400


def test_invalid_summary_model(client):
    response = client.get(
        f"{PREFIX}/summary",
        params={"model_name": "../invalid"},
    )
    assert response.status_code == 400


def test_empty_summary_model(client):
    response = client.get(
        f"{PREFIX}/summary",
        params={"model_name": ""},
    )

    assert response.status_code == 422


def test_long_summary_model(client):
    response = client.get(
        f"{PREFIX}/summary",
        params={"model_name": "a" * 129},
    )

    assert response.status_code == 422


def test_gpu_unavailable(client, monkeypatch):

    monkeypatch.setattr(
        training_monitor_api.service,
        "get_gpu",
        lambda: {
            "status": "unavailable",
            "gpus": [],
        },
    )

    response = client.get(f"{PREFIX}/summary")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "degraded"
    assert "gpu" in data["failed_components"]
    assert data["model"]["status"] == "online"


def test_metrics_failure(client, monkeypatch):
    monkeypatch.setattr(
        training_monitor_api.service,
        "get_metrics",
        lambda model_name: {
            "status": "error",
            "error": "Checkpoint unavailable",
        },
    )

    response = client.get(
        f"{PREFIX}/model/{MODEL}"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "degraded"
    assert "metrics" in data["failed_components"]





def test_monitor_rejects_post(client):
    response = client.post(f"{PREFIX}/summary")
    assert response.status_code == 405


def test_monitor_rejects_delete(client):
    response = client.delete(f"{PREFIX}/processes")
    assert response.status_code == 405
