from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from torch import nn

from ai_engine.datasets import Dataset


class NeuralClassifier(nn.Module):
    def __init__(
        self, input_size: int, output_size: int, hidden_units: int
    ) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, output_size),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


def train_model(
    dataset: Dataset,
    algorithm: Literal["random_forest", "neural_network"],
    test_size: float,
    random_state: int,
    n_estimators: int,
    max_depth: int | None,
    epochs: int,
    learning_rate: float,
    hidden_units: int,
    loss_function: Literal["cross_entropy", "bce_with_logits"],
) -> tuple[dict[str, Any], dict[str, float]]:
    labels, _ = pd.factorize(dataset.labels, sort=True)
    class_count = len(dataset.class_names)
    train_indices, test_indices = _split_indices(
        labels, test_size, random_state, class_count
    )
    preprocessor = _build_preprocessor(dataset.features)
    train_frame = dataset.features.iloc[train_indices]
    test_frame = dataset.features.iloc[test_indices]
    train_features = preprocessor.fit_transform(train_frame).astype(np.float32)
    test_features = preprocessor.transform(test_frame).astype(np.float32)
    train_labels = labels[train_indices]
    test_labels = labels[test_indices]

    if algorithm == "random_forest":
        metrics = _train_random_forest(
            train_features,
            test_features,
            train_labels,
            test_labels,
            class_count,
            n_estimators,
            max_depth,
            random_state,
        )
        final_preprocessor = _build_preprocessor(dataset.features)
        final_features = final_preprocessor.fit_transform(dataset.features)
        final_estimator = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=1,
        )
        final_estimator.fit(final_features, labels)
        bundle = {
            "algorithm": algorithm,
            "preprocessor": final_preprocessor,
            "estimator": final_estimator,
            "feature_names": dataset.feature_names,
            "class_names": dataset.class_names,
        }
        return bundle, metrics

    if algorithm == "neural_network":
        metrics = _train_neural_network(
            train_features,
            test_features,
            train_labels,
            test_labels,
            class_count,
            epochs,
            learning_rate,
            hidden_units,
            loss_function,
            random_state,
        )
        final_preprocessor = _build_preprocessor(dataset.features)
        final_features = final_preprocessor.fit_transform(dataset.features).astype(
            np.float32
        )
        final_network = NeuralClassifier(
            final_features.shape[1],
            _output_size(class_count, loss_function),
            hidden_units,
        )
        final_network.load_state_dict(
            _fit_neural_network(
                final_network,
                final_features,
                labels,
                epochs,
                learning_rate,
                loss_function,
            )
        )
        bundle = {
            "algorithm": algorithm,
            "preprocessor": final_preprocessor,
            "state_dict": {
                key: value.detach().cpu().numpy().copy()
                for key, value in final_network.state_dict().items()
            },
            "input_size": int(final_features.shape[1]),
            "output_size": _output_size(class_count, loss_function),
            "hidden_units": hidden_units,
            "loss_function": loss_function,
            "feature_names": dataset.feature_names,
            "class_names": dataset.class_names,
        }
        return bundle, metrics

    raise ValueError(f"Unsupported algorithm '{algorithm}'.")


def predict(bundle: dict[str, Any], records: list[dict[str, Any]]) -> list[str]:
    if not records:
        raise ValueError("Prediction requires at least one input row.")
    feature_names: list[str] = bundle["feature_names"]
    frame = pd.DataFrame.from_records(records)
    missing_features = [name for name in feature_names if name not in frame.columns]
    if missing_features:
        raise ValueError(f"Missing required features: {', '.join(missing_features)}.")
    frame = frame.loc[:, feature_names]
    features = bundle["preprocessor"].transform(frame)

    if bundle["algorithm"] == "random_forest":
        predictions = bundle["estimator"].predict(features).astype(int)
    else:
        network = NeuralClassifier(
            bundle["input_size"], bundle["output_size"], bundle["hidden_units"]
        )
        state_dict = {
            key: torch.from_numpy(value)
            for key, value in bundle["state_dict"].items()
        }
        network.load_state_dict(state_dict)
        network.eval()
        with torch.no_grad():
            logits = network(torch.from_numpy(np.asarray(features, dtype=np.float32)))
            if bundle["loss_function"] == "bce_with_logits":
                predictions = (torch.sigmoid(logits).flatten() >= 0.5).long().numpy()
            else:
                predictions = logits.argmax(dim=1).numpy()

    class_names: list[str] = bundle["class_names"]
    return [class_names[int(prediction)] for prediction in predictions]


def _build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__missing__",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")


def _split_indices(
    labels: np.ndarray, test_size: float, random_state: int, class_count: int
) -> tuple[np.ndarray, np.ndarray]:
    test_count = max(1, int(np.ceil(len(labels) * test_size)))
    train_count = len(labels) - test_count
    class_counts = np.bincount(labels, minlength=class_count)
    stratify = (
        labels
        if class_counts.min() >= 2
        and test_count >= class_count
        and train_count >= class_count
        else None
    )
    return train_test_split(
        np.arange(len(labels)),
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )


def _metrics(
    expected: np.ndarray, predicted: np.ndarray, loss: float
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "loss": float(loss),
        "precision": float(
            precision_score(expected, predicted, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(expected, predicted, average="weighted", zero_division=0)
        ),
        "f1_score": float(
            f1_score(expected, predicted, average="weighted", zero_division=0)
        ),
    }


def _train_random_forest(
    train_features: np.ndarray,
    test_features: np.ndarray,
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    class_count: int,
    n_estimators: int,
    max_depth: int | None,
    random_state: int,
) -> dict[str, float]:
    estimator = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=1,
    )
    estimator.fit(train_features, train_labels)
    probabilities = np.zeros((len(test_labels), class_count), dtype=np.float64)
    probabilities[:, estimator.classes_.astype(int)] = estimator.predict_proba(
        test_features
    )
    predicted = estimator.predict(test_features)
    metrics = _metrics(
        test_labels,
        predicted,
        float(log_loss(test_labels, probabilities, labels=np.arange(class_count))),
    )
    return metrics


def _output_size(class_count: int, loss_function: str) -> int:
    if loss_function == "bce_with_logits":
        if class_count != 2:
            raise ValueError("bce_with_logits is only supported for binary targets.")
        return 1
    return class_count


def _loss(
    logits: torch.Tensor, labels: torch.Tensor, loss_function: str
) -> torch.Tensor:
    if loss_function == "bce_with_logits":
        return nn.BCEWithLogitsLoss()(logits.flatten(), labels.float())
    return nn.CrossEntropyLoss()(logits, labels)


def _fit_neural_network(
    network: NeuralClassifier,
    features: np.ndarray,
    labels: np.ndarray,
    epochs: int,
    learning_rate: float,
    loss_function: str,
) -> dict[str, torch.Tensor]:
    inputs = torch.from_numpy(np.asarray(features, dtype=np.float32))
    targets = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    for _ in range(epochs):
        network.train()
        optimizer.zero_grad()
        loss = _loss(network(inputs), targets, loss_function)
        loss.backward()
        optimizer.step()
    return network.state_dict()


def _train_neural_network(
    train_features: np.ndarray,
    test_features: np.ndarray,
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    class_count: int,
    epochs: int,
    learning_rate: float,
    hidden_units: int,
    loss_function: Literal["cross_entropy", "bce_with_logits"],
    random_state: int,
) -> dict[str, float]:
    output_size = _output_size(class_count, loss_function)
    torch.manual_seed(random_state)
    network = NeuralClassifier(train_features.shape[1], output_size, hidden_units)
    _fit_neural_network(
        network, train_features, train_labels, epochs, learning_rate, loss_function
    )
    network.eval()
    with torch.no_grad():
        test_inputs = torch.from_numpy(np.asarray(test_features, dtype=np.float32))
        test_targets = torch.from_numpy(np.asarray(test_labels, dtype=np.int64))
        logits = network(test_inputs)
        loss = float(_loss(logits, test_targets, loss_function).item())
        if loss_function == "bce_with_logits":
            predicted = (torch.sigmoid(logits).flatten() >= 0.5).long().numpy()
        else:
            predicted = logits.argmax(dim=1).numpy()
    return _metrics(test_labels, predicted, loss)
