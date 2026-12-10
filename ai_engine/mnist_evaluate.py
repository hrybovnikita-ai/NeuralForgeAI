from pathlib import Path

import torch

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from ai_engine.mnist_predict import MNISTPredictor


ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def evaluate():

    predictor = MNISTPredictor()

    dataset = datasets.MNIST(
        root=str(ROOT / "datasets"),
        train=False,
        download=False,
        transform=transforms.ToTensor()
    )

    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False
    )

    actual = []
    predicted = []

    for images, labels in loader:

        images = images.to(predictor.device)

        outputs = predictor.model(images)

        predictions = outputs.argmax(dim=1)

        actual.extend(labels.tolist())
        predicted.extend(predictions.cpu().tolist())

    print("\nAccuracy:")
    print(f"{accuracy_score(actual, predicted):.2%}")

    print("\nClassification Report:")
    print(classification_report(actual, predicted))

    print("\nConfusion Matrix:")
    print(confusion_matrix(actual, predicted))


if __name__ == "__main__":
    evaluate()