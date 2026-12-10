from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from ai_engine.vision_model import CNNClassifier


def train_vision_model(epochs=30, batch_size=64):

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")

    dataset = load_digits()

    X = dataset.images / 16.0
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_train = torch.tensor(
        X_train, dtype=torch.float32
    ).unsqueeze(1)

    X_test = torch.tensor(
        X_test, dtype=torch.float32
    ).unsqueeze(1)

    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    )

    model = CNNClassifier().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {total_loss / len(loader):.4f}"
        )

    model.eval()

    with torch.no_grad():

        outputs = model(X_test.to(device))
        predictions = outputs.argmax(dim=1)

        accuracy = (
            predictions == y_test.to(device)
        ).float().mean().item()

    root = Path(__file__).resolve().parents[1]

    model_path = root / "models" / "cnn_model.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), model_path)

    print(f"Accuracy: {accuracy:.2%}")
    print(f"Model saved: {model_path}")

    return model, accuracy


if __name__ == "__main__":
    train_vision_model()