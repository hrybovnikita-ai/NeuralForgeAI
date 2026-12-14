from __future__ import annotations
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend import training_recovery_api as api
from ai_engine.training_recovery.checkpoint_manager import (
    CheckpointManager,
)
from ai_engine.training_recovery.session_manager import (
    SessionManager,
)
from ai_engine.training_recovery.recovery import (
    TrainingRecovery,
)
from ai_engine.training_recovery import recovery as recovery_module
from ai_engine.training_recovery.test_recovery import (
    create_lora_checkpoint,
)

BASE = "/api/training-recovery"

@pytest.fixture
def client(tmp_path, monkeypatch):

    manager = CheckpointManager(
        tmp_path / "models"
    )

    sessions = SessionManager(
        tmp_path / "sessions.sqlite3"
    )

    create_lora_checkpoint(
        manager.models_dir,
        step=400,
    )

    recovery = TrainingRecovery()
    recovery.manager = manager

    monkeypatch.setattr(
        api,
        "CheckpointManager",
        lambda: manager,
    )

    monkeypatch.setattr(
        api,
        "SessionManager",
        lambda: sessions,
    )

    monkeypatch.setattr(
        api,
        "TrainingRecovery",
        lambda: recovery,
    )

    monkeypatch.setattr(
        recovery_module,
        "get_gpu_python",
        lambda: "mock-gpu-python",
    )

    app = FastAPI()
    app.include_router(api.router)

    with TestClient(app) as test_client:
        yield test_client


def test_recovery_status(client):
    response = client.get(
        f"{BASE}/status"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "online"
    assert data["mode"] == "dry_run"
    assert data["automatic_resume"] is False


def test_list_checkpoints(client):
    response = client.get(
        f"{BASE}/checkpoints"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_checkpoints"] == 1
    assert data["structurally_complete"] == 1


def test_latest_checkpoint(client):
    response = client.get(
        f"{BASE}/checkpoints/"
        "qwen25_1_5b_lora_v2/latest"
    )

    assert response.status_code == 200
    assert response.json()["step"] == 400


def test_latest_checkpoint_not_found(client):
    response = client.get(
        f"{BASE}/checkpoints/unknown/latest"
    )

    assert response.status_code == 404


def test_validate_checkpoint(client):
    response = client.post(
        f"{BASE}/validate",
        json={
            "model_name": "qwen25_1_5b_lora_v2",
            "checkpoint_name": "checkpoint-400",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["valid"] is True
    assert data["step"] == 400
    assert data["errors"] == []


def test_validate_missing_checkpoint(client):
    response = client.post(
        f"{BASE}/validate",
        json={
            "model_name": "unknown",
            "checkpoint_name": "checkpoint-999",
        },
    )

    assert response.status_code == 404


def test_recovery_plan(client):
    response = client.post(
        f"{BASE}/plan",
        json={
            "model": "qwen",
            "target_steps": 1200,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["current_step"] == 400
    assert data["remaining_steps"] == 800
    assert data["progress"] == 33.33
    assert data["dry_run"] is True
    assert data["training_started"] is False

    assert data["command"][0] == "mock-gpu-python"


def test_invalid_target_steps(client):
    response = client.post(
        f"{BASE}/plan",
        json={
            "model": "qwen",
            "target_steps": 0,
        },
    )

    assert response.status_code == 422


def test_invalid_model(client):
    response = client.post(
        f"{BASE}/plan",
        json={
            "model": "unknown",
            "target_steps": 1200,
        },
    )

    assert response.status_code == 422


def test_target_mismatch(client):
    response = client.post(
        f"{BASE}/plan",
        json={
            "model": "qwen",
            "target_steps": 1500,
        },
    )

    assert response.status_code == 422


def test_sessions(client):
    response = client.get(
        f"{BASE}/sessions"
    )

    assert response.status_code == 200
    assert response.json()["total_sessions"] == 0


def test_active_session(client):
    response = client.get(
        f"{BASE}/sessions/active"
    )

    assert response.status_code == 200
    data = response.json()

    assert data["active"] is False
    assert data["session"] is None
    assert data["external_processes_checked"] is False


def test_session_not_found(client):
    response = client.get(
        f"{BASE}/sessions/unknown"
    )

    assert response.status_code == 404


def test_recovery_plan_does_not_start_session(client):
    response = client.post(
        f"{BASE}/plan",
        json={
            "model": "qwen",
            "target_steps": 1200,
        },
    )

    assert response.status_code == 200

    sessions = client.get(
        f"{BASE}/sessions"
    ).json()

    assert sessions["total_sessions"] == 0
    assert sessions["running"] == 0
