from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import pytest
import pandas as pd
from fastapi.testclient import TestClient

from ai_engine import MLEngine
from ai_engine import advanced_training
from backend.main import create_app


def records(size: int = 40) -> list[dict[str, Any]]:
    return [
        {
            "signal": index % 2,
            "trend": index / size,
            "category": "event" if index % 2 else "normal",
            "label": "anomaly" if index % 2 else "normal",
        }
        for index in range(size)
    ]


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    engine = MLEngine(tmp_path / "datasets", tmp_path / "models")
    return TestClient(create_app(engine))


@pytest.mark.parametrize(
    "algorithm",
    ["xgboost", "pytorch_mlp", "lstm", "isolation_forest", "autoencoder"],
)
def test_advanced_algorithms_train_persist_and_predict(
    client: TestClient, algorithm: str
) -> None:
    payload: dict[str, Any] = {
        "model_name": algorithm.replace("_", "-"),
        "target": "label",
        "records": records(),
        "algorithm": algorithm,
        "n_estimators": 8,
        "max_depth": 3,
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 0.01,
        "hidden_units": 8,
        "sequence_length": 3,
        "early_stopping_patience": 2,
        "anomaly_class": "anomaly",
        "contamination": 0.2,
    }

    trained = client.post("/api/train", json=payload)

    assert trained.status_code == 200, trained.text
    result = trained.json()
    assert result["algorithm"] == algorithm
    assert result["mlflow_run_id"]
    assert result["checkpoint_available"]
    assert result["training_parameters"]["device"] == "cpu"
    if algorithm in {"pytorch_mlp", "lstm", "autoencoder"}:
        assert result["training_parameters"]["batch_size"] == 8
    assert all(
        math.isfinite(result["metrics"][metric])
        for metric in ("accuracy", "loss", "precision", "recall", "f1_score")
    )

    prediction = client.post(
        "/api/predict",
        json={
            "model_name": payload["model_name"],
            "records": records(8),
        },
    )
    assert prediction.status_code == 200, prediction.text
    assert prediction.json()["predictions"]


def test_training_job_reports_progress_and_persists_checkpoint(
    client: TestClient,
) -> None:
    payload = {
        "model_name": "background",
        "target": "label",
        "records": records(),
        "algorithm": "pytorch_mlp",
        "epochs": 4,
        "hidden_units": 8,
        "learning_rate": 0.01,
        "early_stopping_patience": 0,
    }
    started = client.post("/api/training-jobs", json=payload)
    assert started.status_code == 202
    job_id = started.json()["id"]

    for _ in range(100):
        state = client.get(f"/api/training-jobs/{job_id}").json()
        if state["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)

    assert state["status"] == "completed", state
    assert state["progress"] == 100
    assert state["result"]["id"] == "background:v1"
    assert state["checkpoint_available"]
    assert state["history"]


def test_random_forest_training_job_reports_incremental_progress(
    client: TestClient,
) -> None:
    started = client.post(
        "/api/training-jobs",
        json={
            "model_name": "forest-progress",
            "target": "label",
            "records": records(),
            "algorithm": "random_forest",
            "n_estimators": 20,
        },
    )
    assert started.status_code == 202
    job_id = started.json()["id"]

    for _ in range(100):
        state = client.get(f"/api/training-jobs/{job_id}").json()
        if state["status"] in {"completed", "failed"}:
            break
        time.sleep(0.05)

    assert state["status"] == "completed", state
    assert len(state["history"]) >= 2
    assert state["progress"] == 100


def test_torch_batch_size_must_be_positive(client: TestClient) -> None:
    response = client.post(
        "/api/train",
        json={
            "model_name": "invalid-batch",
            "target": "label",
            "records": records(),
            "algorithm": "pytorch_mlp",
            "batch_size": 0,
        },
    )

    assert response.status_code == 422


def test_shap_explanation_returns_ranked_local_feature_values(
    client: TestClient,
) -> None:
    trained = client.post(
        "/api/train",
        json={
            "model_name": "explainable",
            "target": "label",
            "records": records(),
            "algorithm": "random_forest",
            "n_estimators": 8,
        },
    )
    assert trained.status_code == 200, trained.text

    explanation = client.post(
        "/api/models/explainable/explain",
        json={"records": records(4)},
    )

    assert explanation.status_code == 200, explanation.text
    result = explanation.json()
    assert result["model_id"] == "explainable:v1"
    assert result["explainer"] == "SHAP KernelExplainer"
    assert result["sample_count"] == 4
    assert result["features"]
    assert result["features"][0]["mean_absolute_shap"] >= 0


def test_optuna_tuning_logs_best_parameters(client: TestClient) -> None:
    trained = client.post(
        "/api/train",
        json={
            "model_name": "tuned",
            "target": "label",
            "records": records(),
            "algorithm": "random_forest",
            "tune": True,
            "tuning_trials": 2,
        },
    )

    assert trained.status_code == 200, trained.text
    parameters = trained.json()["training_parameters"]
    assert parameters["tuned"] is True
    assert parameters["n_estimators"] >= 25
    assert parameters["max_depth"] >= 2


def test_optuna_tuning_uses_training_validation_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = MLEngine(tmp_path / "datasets", tmp_path / "models")
    dataset = engine.dataset_loader.load("label", records(), None)
    labels = pd.factorize(dataset.labels, sort=True)[0]
    prepared = advanced_training._prepare(dataset, labels, "random_forest", 0.2, 42, 8)
    holdout_count = len(prepared["test_x"])
    validation_counts: list[int] = []

    def fake_fit(**options: Any) -> tuple[None, dict[str, float], list[Any], dict[str, Any]]:
        validation_counts.append(len(options["prepared"]["test_x"]))
        return None, {"f1_score": 0.5}, [], {}

    monkeypatch.setattr(advanced_training, "_fit", fake_fit)
    advanced_training._tune(
        dataset=dataset,
        algorithm="random_forest",
        prepared=prepared,
        base_parameters={},
        trials=2,
        study_name="training-validation",
        random_state=42,
        device="cpu",
        sequence_length=8,
        anomaly_class=None,
        contamination=0.05,
        loss_function="cross_entropy",
        storage=tmp_path / "optuna.db",
        callback=None,
    )

    assert len(validation_counts) == 2
    assert all(count < holdout_count for count in validation_counts)
