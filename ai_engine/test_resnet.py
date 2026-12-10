from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from torch import Tensor, nn

from ai_engine import resnet_evaluate, resnet_predict
from backend import vision_api


class TinyClassifier(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        values = torch.zeros(num_classes)
        values[3] = 8.0
        self.logits = nn.Parameter(values)

    def forward(self, images: Tensor) -> Tensor:
        return self.logits.unsqueeze(0).expand(images.shape[0], -1)


class StubPredictor:
    def predict_image(self, image: Any) -> dict[str, Any]:
        assert image is not None
        return {
            "prediction": 3,
            "class_name": "cat",
            "confidence": 0.9,
            "probabilities": {name: 0.01 for name in resnet_predict.CLASS_NAMES}
            | {"cat": 0.9},
        }


class StubMnistPredictor:
    device = torch.device("cpu")

    def predict_image(self, image: Any) -> dict[str, Any]:
        assert image is not None
        return {
            "prediction": 7,
            "confidence": 0.95,
            "probabilities": {str(digit): 0.01 for digit in range(10)}
            | {"7": 0.95},
        }


@pytest.fixture
def vision_client() -> TestClient:
    app = FastAPI()
    app.include_router(vision_api.router)
    return TestClient(app)


def image_bytes(format: str = "PNG") -> bytes:
    output = BytesIO()
    Image.new("RGB", (48, 36), color=(160, 90, 40)).save(output, format=format)
    return output.getvalue()


def test_preprocess_resizes_and_normalizes_rgb_image() -> None:
    tensor = resnet_predict.preprocess_image(
        Image.new("RGB", (64, 48), color=(255, 255, 255))
    )

    assert tuple(tensor.shape) == (1, 3, 32, 32)
    expected = (1.0 - resnet_predict.MEAN[0]) / resnet_predict.STD[0]
    assert tensor[0, 0, 0, 0].item() == pytest.approx(expected)


def test_predictor_loads_checkpoint_and_returns_all_class_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "temporary-resnet.pt"
    torch.save(TinyClassifier().state_dict(), checkpoint)
    monkeypatch.setattr(resnet_predict, "ResNetClassifier", TinyClassifier)

    predictor = resnet_predict.ResNetPredictor(checkpoint, device="cpu")
    result = predictor.predict_image(BytesIO(image_bytes()))

    assert result["prediction"] == 3
    assert result["class_name"] == "cat"
    assert result["confidence"] > 0.9
    assert set(result["probabilities"]) == set(resnet_predict.CLASS_NAMES)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


def test_predictor_reports_missing_checkpoint_without_creating_one(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "missing-resnet.pt"

    with pytest.raises(FileNotFoundError, match="ResNet checkpoint not found"):
        resnet_predict.ResNetPredictor(checkpoint, device="cpu")

    assert not checkpoint.exists()


def test_cifar_evaluation_metrics_include_confusion_matrix() -> None:
    metrics = resnet_evaluate.calculate_metrics([0, 1, 1], [0, 1, 0])

    assert metrics["samples"] == 3
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["average"] == "macro"
    assert metrics["precision"] == pytest.approx(0.15)
    assert metrics["recall"] == pytest.approx(0.15)
    assert len(metrics["confusion_matrix"]) == 10
    assert metrics["confusion_matrix"][1][:2] == [1, 1]


def test_evaluate_requires_existing_dataset_without_downloading(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="CIFAR-10 test data not found"):
        resnet_evaluate.evaluate(dataset_path=tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_cifar_status_reports_checkpoint_readiness(
    vision_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "not-trained.pt"
    monkeypatch.setattr(vision_api, "RESNET_MODEL_PATH", checkpoint)

    response = vision_client.get("/api/vision/cifar10/status")

    assert response.status_code == 200
    assert response.json()["available"] is False
    assert response.json()["status"] == "unavailable"
    assert response.json()["input_size"] == [32, 32]


def test_cifar_prediction_endpoint_uses_checkpoint_and_returns_probabilities(
    vision_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "placeholder.pt"
    checkpoint.write_bytes(b"temporary test checkpoint marker")
    monkeypatch.setattr(vision_api, "RESNET_MODEL_PATH", checkpoint)
    monkeypatch.setattr(vision_api, "get_resnet_predictor", StubPredictor)

    response = vision_client.post(
        "/api/vision/cifar10/predict",
        files={"file": ("sample.png", image_bytes(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["class_name"] == "cat"
    assert response.json()["prediction"] == 3
    assert response.json()["filename"] == "sample.png"
    assert len(response.json()["probabilities"]) == 10


def test_cifar_prediction_requires_a_checkpoint(
    vision_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        vision_api, "RESNET_MODEL_PATH", tmp_path / "not-trained.pt"
    )

    response = vision_client.post(
        "/api/vision/cifar10/predict",
        files={"file": ("sample.png", image_bytes(), "image/png")},
    )

    assert response.status_code == 503


def test_existing_mnist_prediction_endpoint_is_preserved(
    vision_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vision_api, "get_predictor", StubMnistPredictor)

    response = vision_client.post(
        "/api/vision/predict",
        files={"file": ("digit.png", image_bytes(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["model"] == "NeuralForge CNN v2"
    assert response.json()["prediction"] == 7


def test_cifar_evaluation_endpoint_returns_metrics(
    vision_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "placeholder.pt"
    checkpoint.write_bytes(b"temporary test checkpoint marker")
    monkeypatch.setattr(vision_api, "RESNET_MODEL_PATH", checkpoint)

    def fake_evaluation(model_path: Path) -> dict[str, float]:
        assert model_path == checkpoint
        return {"precision": 0.8, "recall": 0.7, "f1_score": 0.75}

    monkeypatch.setattr(vision_api, "evaluate_cifar10", fake_evaluation)

    response = vision_client.get("/api/vision/cifar10/evaluate")

    assert response.status_code == 200
    assert response.json()["f1_score"] == 0.75