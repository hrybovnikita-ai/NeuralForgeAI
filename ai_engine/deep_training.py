import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def train_model(model, X_train, y_train, epochs=100):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)

    X = torch.as_tensor(X_train, dtype=torch.float32)
    y = torch.as_tensor(y_train, dtype=torch.long)

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            predictions = model(features)
            loss = criterion(predictions, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {total_loss / len(loader):.4f}"
        )

    return model