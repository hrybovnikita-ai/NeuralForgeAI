from pathlib import Path

import numpy as np
import torch

from ai_engine.vision_model import CNNClassifier


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "cnn_model.pt"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = CNNClassifier(num_classes=10).to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.eval()


def predict_image(image):

    image = np.asarray(image, dtype=np.float32)

    if image.shape != (8, 8):
        raise ValueError("Expected an 8x8 image")

    if not np.isfinite(image).all():
        raise ValueError("Invalid pixel values")

    if image.min() < 0 or image.max() > 16:
        raise ValueError("Pixels must be between 0 and 16")

    image = image / 16.0

    tensor = torch.tensor(
        image,
        dtype=torch.float32
    ).reshape(1, 1, 8, 8).to(device)

    with torch.inference_mode():

        outputs = model(tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, prediction = probabilities.max(dim=1)

    return {
        "prediction": prediction.item(),
        "confidence": confidence.item(),
        "probabilities": probabilities[0].cpu().tolist()
    }