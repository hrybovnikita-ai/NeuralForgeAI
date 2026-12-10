import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report
)


def evaluate_model(model, X_test, y_test):
    device = next(model.parameters()).device

    model.eval()

    X = torch.as_tensor(
        X_test,
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():
        outputs = model(X)
        predictions = outputs.argmax(dim=1)

    predictions = predictions.cpu().numpy()

    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy: {accuracy * 100:.2f}%")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    return accuracy