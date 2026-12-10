from pathlib import Path
from torchvision import datasets, transforms
from ai_engine.mnist_predict import MNISTPredictor


ROOT = Path(__file__).resolve().parents[1]


def main():

    predictor = MNISTPredictor()

    dataset = datasets.MNIST(
        root=str(ROOT / "datasets"),
        train=False,
        download=False,
        transform=transforms.ToTensor()
    )

    correct = 0

    for i in range(20):

        image, label = dataset[i]

        result = predictor.predict_tensor(
            image.unsqueeze(0)
        )

        prediction = result["prediction"]
        confidence = result["confidence"]

        if prediction == label:
            correct += 1

        print(
            f"Actual: {label} | "
            f"Prediction: {prediction} | "
            f"Confidence: {confidence:.2%}"
        )

    print(f"Accuracy: {correct / 20:.2%}")


if __name__ == "__main__":
    main()