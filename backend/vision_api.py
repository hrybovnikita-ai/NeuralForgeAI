from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import APIRouter, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError

from ai_engine.vision_config import (
    CIFAR10_CLASS_NAMES as CIFAR10_CLASSES,
    RESNET_IMAGE_SIZE as CIFAR10_IMAGE_SIZE,
    RESNET_MODEL_PATH,
    TRANSFER_IMAGE_SIZE,
    TRANSFER_MODEL_PATH,
    CIFAR10_CLASS_NAMES as TRANSFER_CLASSES,
)

if TYPE_CHECKING:
    from ai_engine.resnet_predict import ResNetPredictor
    from ai_engine.transfer_predict import TransferPredictor


router = APIRouter(
    prefix="/api/vision",
    tags=["Computer Vision"]
)

MAX_SIZE = 5 * 1024 * 1024


class VisionDependencyError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def get_predictor():
    try:
        from ai_engine.mnist_predict import MNISTPredictor
    except (ImportError, RuntimeError) as error:
        raise VisionDependencyError(
            "Computer-vision dependencies are unavailable in this environment."
        ) from error
    return MNISTPredictor()


@lru_cache(maxsize=1)
def _load_resnet_predictor(
    model_path: str, _checkpoint_size: int, _modified_ns: int
) -> ResNetPredictor:
    try:
        from ai_engine.resnet_predict import ResNetCheckpointError, ResNetPredictor
    except (ImportError, RuntimeError) as error:
        raise VisionDependencyError(
            "Computer-vision dependencies are unavailable in this environment."
        ) from error
    checkpoint = Path(model_path)
    current = checkpoint.stat()
    if (current.st_size, current.st_mtime_ns) != (
        _checkpoint_size,
        _modified_ns,
    ):
        raise ResNetCheckpointError(
            "Checkpoint changed before it could be loaded; retry the request."
        )
    return ResNetPredictor(model_path=checkpoint)


def get_resnet_predictor() -> ResNetPredictor:
    checkpoint = RESNET_MODEL_PATH.stat()
    return _load_resnet_predictor(
        str(RESNET_MODEL_PATH),
        checkpoint.st_size,
        checkpoint.st_mtime_ns,
    )


@lru_cache(maxsize=1)
def _load_transfer_predictor(
    model_path: str, checkpoint_size: int, modified_ns: int
) -> TransferPredictor:
    try:
        from ai_engine.transfer_predict import TransferCheckpointError, TransferPredictor
    except (ImportError, RuntimeError) as error:
        raise VisionDependencyError(
            "Computer-vision dependencies are unavailable in this environment."
        ) from error
    checkpoint = Path(model_path)
    current = checkpoint.stat()
    if (current.st_size, current.st_mtime_ns) != (
        checkpoint_size,
        modified_ns,
    ):
        raise TransferCheckpointError(
            "Checkpoint changed before it could be loaded; retry the request."
        )
    return TransferPredictor(model_path=checkpoint)


def get_transfer_predictor() -> TransferPredictor:
    checkpoint = TRANSFER_MODEL_PATH.stat()
    return _load_transfer_predictor(
        str(TRANSFER_MODEL_PATH),
        checkpoint.st_size,
        checkpoint.st_mtime_ns,
    )


def _validated_image_content(file: UploadFile) -> bytes:
    if file.content_type not in ("image/png", "image/jpeg"):
        raise HTTPException(
            status_code=400,
            detail="Only PNG and JPG are supported",
        )

    content = file.file.read(MAX_SIZE + 1)
    if len(content) > MAX_SIZE:
        raise HTTPException(status_code=413, detail="Maximum file size is 5 MB")

    try:
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > 10_000_000:
                raise ValueError("Image is too large")
            if image.format not in ("PNG", "JPEG"):
                raise ValueError("Unsupported image format")
            image.verify()
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        ValueError,
        OSError,
    ) as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image",
        ) from error
    return content


@router.get("/status")
def vision_status():
    # Status polling must never instantiate a predictor or allocate GPU memory.
    try:
        from ai_engine.mnist_predict import MODEL_PATH
    except (ImportError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=(
            "Computer-vision dependencies are unavailable in this environment."
        )) from error
    from ai_engine.registry import check

    available = check(MODEL_PATH) is None
    return {
        "status": "online" if available else "unavailable",
        "available": available,
        "model": "NeuralForge CNN v2",
        "framework": "PyTorch",
        "device": "auto",
        "classes": 10,
        "input_size": [28, 28]
    }


@router.post("/predict")
def predict_image(file: UploadFile = File(...)):
    content = _validated_image_content(file)
    try:
        result = get_predictor().predict_image(
            BytesIO(content)
        )

        return {
            "model": "NeuralForge CNN v2",
            "filename": file.filename,
            **result
        }

    except VisionDependencyError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        ValueError,
        OSError
    ) as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image"
        ) from error


@router.get("/cifar10/status")
def cifar10_status():
    available = RESNET_MODEL_PATH.is_file()
    return {
        "status": "online" if available else "unavailable",
        "available": available,
        "model": "NeuralForge ResNet-18 · CIFAR-10",
        "framework": "PyTorch",
        "device": "auto",
        "classes": len(CIFAR10_CLASSES),
        "class_names": list(CIFAR10_CLASSES),
        "input_size": list(CIFAR10_IMAGE_SIZE),
    }


@router.post("/cifar10/predict")
def predict_cifar10_image(file: UploadFile = File(...)):
    if not RESNET_MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="CIFAR-10 ResNet checkpoint is not available yet.",
        )
    content = _validated_image_content(file)
    try:
        result = get_resnet_predictor().predict_image(BytesIO(content))
    except VisionDependencyError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (FileNotFoundError, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail="CIFAR-10 ResNet checkpoint is unavailable or still being written.",
        ) from error
    except (UnidentifiedImageError, ValueError, OSError) as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image",
        ) from error

    return {
        "model": "NeuralForge ResNet-18 · CIFAR-10",
        "filename": file.filename,
        **result,
    }


@router.get("/cifar10/evaluate")
def evaluate_cifar10_model():
    if not RESNET_MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="CIFAR-10 ResNet checkpoint is not available yet.",
        )
    try:
        from ai_engine.resnet_evaluate import evaluate as evaluate_cifar10
    except (ImportError, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail="Computer-vision dependencies are unavailable in this environment.",
        ) from error
    try:
        return evaluate_cifar10(model_path=RESNET_MODEL_PATH)
    except (FileNotFoundError, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail="CIFAR-10 checkpoint or test dataset is unavailable.",
        ) from error


@router.get("/transfer/status")
def transfer_status():
    available = TRANSFER_MODEL_PATH.is_file()
    return {
        "status": "online" if available else "unavailable",
        "available": available,
        "model": "NeuralForge MobileNetV3 Small · CIFAR-10",
        "framework": "PyTorch",
        "device": "auto",
        "classes": len(TRANSFER_CLASSES),
        "class_names": list(TRANSFER_CLASSES),
        "input_size": list(TRANSFER_IMAGE_SIZE),
    }


@router.post("/transfer/predict")
def predict_transfer_image(file: UploadFile = File(...)):
    if not TRANSFER_MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="MobileNetV3 transfer checkpoint is not available yet.",
        )
    content = _validated_image_content(file)
    try:
        result = get_transfer_predictor().predict_image(BytesIO(content))
    except VisionDependencyError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except (FileNotFoundError, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail="MobileNetV3 transfer checkpoint is unavailable or still being written.",
        ) from error
    except (UnidentifiedImageError, ValueError, OSError) as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid or unsupported image",
        ) from error

    return {
        "model": "NeuralForge MobileNetV3 Small · CIFAR-10",
        "filename": file.filename,
        **result,
    }


@router.get("/transfer/evaluate")
def evaluate_transfer_model():
    if not TRANSFER_MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="MobileNetV3 transfer checkpoint is not available yet.",
        )
    try:
        from ai_engine.transfer_evaluate import evaluate as evaluate_transfer
    except (ImportError, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail="Computer-vision dependencies are unavailable in this environment.",
        ) from error
    try:
        return evaluate_transfer(model_path=TRANSFER_MODEL_PATH)
    except (FileNotFoundError, RuntimeError) as error:
        raise HTTPException(
            status_code=503,
            detail="Transfer checkpoint or CIFAR-10 test dataset is unavailable.",
        ) from error