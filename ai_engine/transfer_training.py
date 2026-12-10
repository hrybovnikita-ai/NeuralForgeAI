import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

from ai_engine.cifar10_data import ensure_cifar10_dataset
from ai_engine.transfer_model import TransferClassifier


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "transfer_model.pt"

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@torch.inference_mode()
def evaluate(model, loader, device):

    model.eval()

    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        predictions = model(images).argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total


def train(epochs=5, batch_size=32, limit=5000,
          freeze_epochs=2):

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Training device: {device}")

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize((96, 96)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((96, 96)),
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

    indices = torch.randperm(len(train_data)).tolist()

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

    model = TransferClassifier(
        pretrained=True
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=0.001
    )

    writer = SummaryWriter(
        log_dir=str(ROOT / "runs" / "transfer")
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    best_accuracy = -1.0

    for epoch in range(epochs):

        if epoch == freeze_epochs:

            print("\nStarting Fine-Tuning")

            model.unfreeze_backbone()

            optimizer = torch.optim.AdamW([
                {
                    "params": model.model.features.parameters(),
                    "lr": 0.00001
                },
                {
                    "params": model.model.classifier.parameters(),
                    "lr": 0.0001
                }
            ])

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

        writer.add_scalar(
            "Loss/Train", train_loss, epoch + 1
        )

        writer.add_scalar(
            "Accuracy/Train", train_accuracy, epoch + 1
        )

        writer.add_scalar(
            "Accuracy/Validation", val_accuracy, epoch + 1
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Train: {train_accuracy:.2%} | "
            f"Validation: {val_accuracy:.2%}"
        )

        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print("Best model saved!")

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

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--freeze-epochs", type=int, default=2)

    args = parser.parse_args()

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        limit=args.limit,
        freeze_epochs=args.freeze_epochs
    )