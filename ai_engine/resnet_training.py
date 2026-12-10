from pathlib import Path
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

from ai_engine.cifar10_data import ensure_cifar10_dataset
from ai_engine.resnet_model import ResNetClassifier


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "resnet_model.pt"

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()

    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total


def train(epochs=3, batch_size=64, limit=5000):

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    dataset_root = ensure_cifar10_dataset(ROOT / "datasets")

    train_data = datasets.CIFAR10(
        root=str(dataset_root),
        train=True,
        download=False,
        transform=train_transform
    )

    val_data = datasets.CIFAR10(
        root=str(dataset_root),
        train=True,
        download=False,
        transform=eval_transform
    )

    test_data = datasets.CIFAR10(
        root=str(dataset_root),
        train=False,
        download=False,
        transform=eval_transform
    )

    indices = torch.randperm(
        len(train_data)
    ).tolist()

    val_indices = indices[:5000]
    train_indices = indices[5000:]

    if limit > 0:
        train_indices = train_indices[:limit]

    train_loader = DataLoader(
        Subset(train_data, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        Subset(val_data, val_indices),
        batch_size=batch_size,
        num_workers=0
    )

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        num_workers=0
    )

    model = ResNetClassifier().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    writer = SummaryWriter(
        log_dir=str(ROOT / "runs" / "resnet")
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    best_accuracy = -1.0
    patience = 5
    patience_counter = 0

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0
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

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            if (step + 1) % 20 == 0:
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

        scheduler.step()

        writer.add_scalar(
            "Loss/Train", train_loss, epoch + 1
        )

        writer.add_scalar(
            "Accuracy/Train", train_accuracy, epoch + 1
        )

        writer.add_scalar(
            "Accuracy/Validation", val_accuracy, epoch + 1
        )

        writer.add_scalar(
            "LearningRate",
            optimizer.param_groups[0]["lr"],
            epoch + 1
        )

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

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=5000)

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        limit=args.limit
    )