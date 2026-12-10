from __future__ import annotations

from typing import Any, Sequence

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def calculate_classification_metrics(
    actual: list[int],
    predicted: list[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    if not actual or len(actual) != len(predicted):
        raise ValueError("Actual and predicted labels must have the same non-zero length.")

    labels = list(range(len(class_names)))
    report = classification_report(
        actual,
        predicted,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    macro = report["macro avg"]
    return {
        "samples": len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(macro["precision"]),
        "recall": float(macro["recall"]),
        "f1_score": float(macro["f1-score"]),
        "average": "macro",
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1_score": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in class_names
        },
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=labels
        ).tolist(),
    }
