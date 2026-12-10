from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

from ai_engine.mnist_model import MNISTClassifier


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "mnist_model.pt"


def evaluate(model, loader, device):
    model.eval()

    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def train(epochs=10, batch_size=128, patience=3):

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")

    transform = transforms.ToTensor()

    dataset = datasets.MNIST(
        root=str(ROOT / "datasets"),
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=str(ROOT / "datasets"),
        train=False,
        download=True,
        transform=transform
    )

    train_dataset, val_dataset = random_split(
        dataset,
        [55000, 5000],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size
    )

    model = MNISTClassifier().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    writer = SummaryWriter(
        log_dir=str(ROOT / "runs" / "mnist")
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    best_accuracy = -1.0
    patience_counter = 0

    for epoch in range(epochs):

        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for step, (images, labels) in enumerate(train_loader):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            if (step + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Batch {step + 1}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = total_loss / total
        train_accuracy = correct / total

        val_accuracy = evaluate(
            model, val_loader, device
        )

        writer.add_scalar(
            "Loss/Train", train_loss, epoch + 1
        )

        writer.add_scalar(
            "Accuracy/Train", train_accuracy, epoch + 1
        )

        writer.add_scalar(
            "Accuracy/Validation", val_accuracy, epoch + 1
        )

        writer.flush()

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Train: {train_accuracy:.2%} | "
            f"Validation: {val_accuracy:.2%}"
        )

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy
            patience_counter = 0

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("Best model saved!")

        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping activated")
            break

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

    test_accuracy = evaluate(
        model, test_loader, device
    )

    writer.close()

    print(f"Best validation: {best_accuracy:.2%}")
    print(f"Test accuracy: {test_accuracy:.2%}")
    print(f"Model saved: {MODEL_PATH}")


if __name__ == "__main__":
    train()