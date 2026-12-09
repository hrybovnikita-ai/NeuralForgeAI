import json
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

from .dataset import generate_dataset
from .evaluation import evaluate_model
from .preprocessing import preprocess_data


MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "security"


def train_security_model(samples=10000):
    print("Generating dataset...")

    data = generate_dataset(samples=samples)

    X_train, X_test, y_train, y_test, scaler = (
        preprocess_data(data)
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    print("Training security model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = evaluate_model(y_test, predictions)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        MODEL_DIR / "random_forest.pkl"
    )

    joblib.dump(
        scaler,
        MODEL_DIR / "scaler.pkl"
    )

    with (MODEL_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("Training completed!")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    return metrics


if __name__ == "__main__":
    train_security_model()
