from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ai_engine import MLEngine
from backend.main import create_app


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    engine = MLEngine(
        datasets_dir=tmp_path / "datasets",
        models_dir=tmp_path / "models",
    )
    return TestClient(create_app(engine))


def sample_records(size: int = 24) -> list[dict[str, Any]]:
    return [
        {
            "signal": index % 2,
            "category": "positive" if index % 2 else "negative",
            "label": "yes" if index % 2 else "no",
        }
        for index in range(size)
    ]


def training_payload(name: str = "demo") -> dict[str, Any]:
    return {
        "model_name": name,
        "target": "label",
        "records": sample_records(),
        "n_estimators": 12,
        "random_state": 7,
    }


def test_existing_home_and_health_contracts(client: TestClient) -> None:
    assert client.get("/").json() == {
        "project": "NeuralForge AI",
        "status": "online",
        "version": "1.0.0",
    }
    assert client.get("/api/health").json() == {
        "status": "healthy",
        "ai_engine": "ready",
    }


def test_dataset_validation_rejects_bad_data_and_path_escape(
    client: TestClient,
) -> None:
    invalid_rows = sample_records(4)
    too_small = client.post(
        "/api/datasets/validate",
        json={"target": "label", "records": invalid_rows},
    )
    traversal = client.post(
        "/api/datasets/validate",
        json={"target": "label", "dataset_path": "../outside.csv"},
    )

    assert too_small.status_code == 422
    assert "at least 5 rows" in too_small.json()["detail"]
    assert traversal.status_code == 422
    assert "inside the datasets directory" in traversal.json()["detail"]


def test_csv_loading_and_dataset_validation(client: TestClient, tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir()
    (datasets_dir / "training.csv").write_text(
        "signal,label\n0,no\n1,yes\n0,no\n1,yes\n0,no\n1,yes\n",
        encoding="utf-8",
    )

    result = client.post(
        "/api/datasets/validate",
        json={"target": "label", "dataset_path": "training.csv"},
    )

    assert result.status_code == 200
    assert result.json()["rows"] == 6
    assert result.json()["features"] == ["signal"]
    assert result.json()["classes"] == ["no", "yes"]


def test_random_forest_training_metrics_prediction_and_versions(
    client: TestClient,
) -> None:
    first = client.post("/api/train", json=training_payload())
    second = client.post("/api/train", json=training_payload())

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["id"] == "demo:v1"
    assert second.json()["id"] == "demo:v2"
    assert first.json()["algorithm"] == "random_forest"
    for metric in ("accuracy", "loss", "precision", "recall", "f1_score"):
        assert math.isfinite(first.json()["metrics"][metric])

    listed = client.get("/api/models")
    versions = client.get("/api/models/demo/versions")
    detail = client.get("/api/models/demo/versions/1")
    prediction = client.post(
        "/api/predict",
        json={
            "model_name": "demo",
            "version": 1,
            "records": [{"signal": 1, "category": "positive"}],
        },
    )

    assert listed.status_code == 200
    assert listed.json()[0]["id"] == "demo:v2"
    assert [item["version"] for item in versions.json()] == [2, 1]
    assert detail.status_code == 200
    assert detail.json()["id"] == "demo:v1"
    assert prediction.status_code == 200
    assert prediction.json() == {"model_id": "demo:v1", "predictions": ["yes"]}


def test_neural_network_training_with_configurable_binary_loss(
    client: TestClient,
) -> None:
    payload = training_payload("neural")
    payload.update(
        {
            "algorithm": "neural_network",
            "epochs": 3,
            "learning_rate": 0.01,
            "hidden_units": 8,
            "loss_function": "bce_with_logits",
        }
    )

    trained = client.post("/api/train", json=payload)
    prediction = client.post(
        "/api/predict",
        json={
            "model_name": "neural",
            "records": [{"signal": 0, "category": "negative"}],
        },
    )

    assert trained.status_code == 200
    assert trained.json()["algorithm"] == "neural_network"
    assert trained.json()["metrics"]["loss"] >= 0
    assert trained.json()["architecture"] == {
        "input_units": 3,
        "hidden_units": 8,
        "output_units": 1,
        "loss_function": "bce_with_logits",
    }
    assert prediction.status_code == 200
    assert prediction.json()["predictions"][0] in {"no", "yes"}


def test_neural_network_supports_cross_entropy_loss(client: TestClient) -> None:
    payload = training_payload("neural-ce")
    payload.update(
        {
            "algorithm": "neural_network",
            "epochs": 2,
            "hidden_units": 8,
            "loss_function": "cross_entropy",
        }
    )

    trained = client.post("/api/train", json=payload)

    assert trained.status_code == 200
    assert trained.json()["algorithm"] == "neural_network"
    assert trained.json()["metrics"]["loss"] >= 0


def test_request_validation_and_missing_model_errors(client: TestClient) -> None:
    missing_source = client.post(
        "/api/train",
        json={"model_name": "demo", "target": "label"},
    )
    invalid_options = client.post(
        "/api/train",
        json={**training_payload(), "epochs": 0},
    )
    missing_model = client.post(
        "/api/predict",
        json={
            "model_name": "unknown",
            "records": [{"signal": 0, "category": "negative"}],
        },
    )

    assert missing_source.status_code == 422
    assert invalid_options.status_code == 422
    assert missing_model.status_code == 404


def test_multiclass_bce_loss_is_rejected(client: TestClient) -> None:
    rows = [
        {"signal": index % 3, "label": f"class-{index % 3}"}
        for index in range(24)
    ]
    payload = {
        "model_name": "multiclass",
        "target": "label",
        "records": rows,
        "algorithm": "neural_network",
        "epochs": 2,
        "loss_function": "bce_with_logits",
    }

    response = client.post("/api/train", json=payload)

    assert response.status_code == 422
    assert "only supported for binary targets" in response.json()["detail"]
