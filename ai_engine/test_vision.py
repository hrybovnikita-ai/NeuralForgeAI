from sklearn.datasets import load_digits
from ai_engine.vision_predict import predict_image


dataset = load_digits()

for index in range(10):

    image = dataset.images[index]
    actual = dataset.target[index]

    result = predict_image(image)

    print(
        f"Actual: {actual} | "
        f"Prediction: {result['prediction']} | "
        f"Confidence: {result['confidence']:.2%}"
    )