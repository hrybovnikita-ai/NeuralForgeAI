from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ai_engine.classification_metrics import calculate_classification_metrics
from ai_engine.transfer_predict import (
    CLASS_NAMES,
    IMAGE_SIZE,
    MEAN,
    MODEL_PATH,
    TransferPredictor,
    STD,
)


ROOT = Path(__file__).resolve().parents[1]


def calculate_metrics(
    actual: list[int], predicted: list[int]
) -> dict[str, Any]:
    return calculate_classification_metrics(actual, predicted, CLASS_NAMES)


@torch.inference_mode()
def evaluate(
    model_path: Path = MODEL_PATH,
    dataset_path: Path = ROOT / "datasets",
    batch_size: int = 32,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")

    dataset_root = Path(dataset_path)
    if not (dataset_root / "cifar-10-batches-py").is_dir():
        raise FileNotFoundError(
            f"CIFAR-10 test data not found in {dataset_root}; "
            "run the training workflow to download the dataset first."
        )

    evaluation_device = torch.device(
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    test_data = datasets.CIFAR10(
        root=str(dataset_root),
        train=False,
        download=False,
        transform=transform,
    )
    loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=evaluation_device.type == "cuda",
    )
    predictor = TransferPredictor(model_path=model_path, device=evaluation_device)
    actual: list[int] = []
    predicted: list[int] = []

    for images, labels in loader:
        logits = predictor.predict_logits(images)
        predicted.extend(logits.argmax(dim=1).cpu().tolist())
        actual.extend(labels.tolist())

    return calculate_metrics(actual, predicted)


if __name__ == "__main__":
    import json

    print(json.dumps(evaluate(), indent=2))