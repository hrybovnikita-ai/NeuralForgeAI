from pathlib import Path
import torch
from ai_engine.mnist_model import MNISTClassifier
from ai_engine.image_processor import process_image


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "mnist_model.pt"


class MNISTPredictor:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = MNISTClassifier().to(self.device)

        self.model.load_state_dict(
            torch.load(
                MODEL_PATH,
                map_location=self.device,
                weights_only=True
            )
        )

        self.model.eval()

    @torch.inference_mode()
    def predict_tensor(self, tensor):

        tensor = tensor.to(self.device)

        outputs = self.model(tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )[0]

        confidence, prediction = probabilities.max(dim=0)

        return {
            "prediction": prediction.item(),
            "confidence": confidence.item(),
            "probabilities": {
                str(i): value.item()
                for i, value in enumerate(probabilities)
            }
        }

    def predict_image(self, image_path):

        tensor = process_image(image_path)

        return self.predict_tensor(tensor)