from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from pickle import UnpicklingError
from time import sleep
from typing import BinaryIO

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor

from ai_engine.transfer_model import TransferClassifier


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "transfer_model.pt"
CLASS_NAMES = (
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
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = (96, 96)


class TransferCheckpointError(RuntimeError):
    pass


def preprocess_image(image: Image.Image) -> Tensor:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.array(image, dtype=np.float32, copy=True) / 255.0
    tensor = torch.from_numpy(pixels).permute(2, 0, 1)
    mean = torch.tensor(MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(STD, dtype=tensor.dtype).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0)


def _read_checkpoint(
    model_path: Path, device: torch.device
) -> Mapping[str, Tensor]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Transfer checkpoint not found: {model_path}")

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            before = model_path.stat()
            checkpoint = torch.load(
                model_path,
                map_location=device,
                weights_only=True,
            )
            after = model_path.stat()
            if (before.st_size, before.st_mtime_ns) != (
                after.st_size,
                after.st_mtime_ns,
            ):
                last_error = TransferCheckpointError(
                    "Checkpoint changed while it was being loaded."
                )
                if attempt < 2:
                    sleep(0.1 * (attempt + 1))
                    continue
                raise last_error

            if isinstance(checkpoint, Mapping):
                state_dict = checkpoint.get(
                    "state_dict",
                    checkpoint.get("model_state_dict", checkpoint),
                )
                if isinstance(state_dict, Mapping) and all(
                    isinstance(key, str) and isinstance(value, Tensor)
                    for key, value in state_dict.items()
                ):
                    return state_dict
            raise TransferCheckpointError(
                "Checkpoint does not contain a valid model state dictionary."
            )
        except (OSError, EOFError, RuntimeError, UnpicklingError) as error:
            last_error = error
            if attempt < 2:
                sleep(0.1 * (attempt + 1))
                continue
            raise TransferCheckpointError(
                f"Could not load transfer checkpoint: {model_path}"
            ) from error

    raise TransferCheckpointError(
        f"Could not load a stable transfer checkpoint: {model_path}"
    ) from last_error


class TransferPredictor:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        device: torch.device | str | None = None,
    ) -> None:
        self.device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = TransferClassifier(
            num_classes=len(CLASS_NAMES),
            pretrained=False,
        ).to(self.device)
        try:
            self.model.load_state_dict(
                _read_checkpoint(Path(model_path), self.device)
            )
        except RuntimeError as error:
            raise TransferCheckpointError(
                "Transfer checkpoint weights do not match the model architecture."
            ) from error
        self.model.eval()

    @torch.inference_mode()
    def predict_logits(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, *IMAGE_SIZE):
            raise ValueError("Expected image batches with shape (N, 3, 96, 96).")
        logits = self.model(
            images.to(self.device, non_blocking=self.device.type == "cuda")
        )
        if logits.ndim != 2 or logits.shape[1] != len(CLASS_NAMES):
            raise RuntimeError("MobileNetV3 returned an unexpected output shape.")
        return logits

    def predict_image(
        self, image: Image.Image | str | Path | BinaryIO
    ) -> dict[str, int | float | str | dict[str, float]]:
        with Image.open(image) as source:
            tensor = preprocess_image(source)

        logits = self.predict_logits(tensor)
        probabilities = torch.softmax(logits, dim=1)[0].cpu()
        confidence, prediction = probabilities.max(dim=0)
        class_index = int(prediction.item())
        return {
            "prediction": class_index,
            "class_name": CLASS_NAMES[class_index],
            "confidence": float(confidence.item()),
            "probabilities": {
                name: float(probabilities[index].item())
                for index, name in enumerate(CLASS_NAMES)
            },
        }