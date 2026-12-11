from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CIFAR10_CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

RESNET_MODEL_PATH = PROJECT_ROOT / "models" / "resnet_model.pt"
RESNET_IMAGE_SIZE = (32, 32)

TRANSFER_MODEL_PATH = PROJECT_ROOT / "models" / "transfer_model.pt"
TRANSFER_IMAGE_SIZE = (96, 96)
