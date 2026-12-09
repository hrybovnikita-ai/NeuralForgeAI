from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Literal

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ai_engine.advanced_models import Autoencoder, LSTMClassifier, MLPClassifier
from ai_engine.datasets import Dataset
from ai_engine.trainer import _build_preprocessor, _metrics, _output_size, _split_indices

Algorithm = Literal[
    "random_forest",
    "isolation_forest",
    "xgboost",
    "neural_network",
    "pytorch_mlp",
    "lstm",
    "autoencoder",
]
ProgressCallback = Callable[[dict[str, Any]], None]
logger = logging.getLogger(__name__)
_CLASSIFIERS = {"random_forest", "xgboost", "neural_network", "pytorch_mlp", "lstm"}
_ANOMALY_MODELS = {"isolation_forest", "autoencoder"}
_TORCH_MODELS = {"neural_network", "pytorch_mlp", "lstm", "autoencoder"}
_MAX_EXPLAIN_ROWS = 10
_MAX_EXPLAIN_FEATURES = 100


class _XGBoostProgress:
    def __init__(
        self, callback: ProgressCallback | None, total: int, progress_start: int
    ) -> None:
        import xgboost as xgb

        class IterationCallback(xgb.callback.TrainingCallback):
            def __init__(self) -> None:
                self.history: list[dict[str, float]] = []

            def after_iteration(
                self, model: Any, epoch: int, evals_log: dict[str, Any]
            ) -> bool:
                validation = evals_log.get("validation_0", {})
                loss_values = next(iter(validation.values()), [])
                if loss_values:
                    metric = {"loss": float(loss_values[-1])}
                    self.history.append(metric)
                    if callback:
                        callback(
                            {
                                "stage": "training",
                                "progress": progress_start
                                + int((epoch + 1) / total * (75 if progress_start else 95)),
                                "epoch": epoch + 1,
                                "total_epochs": total,
                                "message": f"Boosting round {epoch + 1}/{total}",
                                "metrics": metric,
                            }
                        )
                return False

        self.callback = IterationCallback()
        self.history = self.callback.history


def train_advanced_model(
    dataset: Dataset,
    *,
    algorithm: Algorithm,
    test_size: float,
    random_state: int,
    n_estimators: int,
    max_depth: int | None,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    hidden_units: int,
    loss_function: Literal["cross_entropy", "bce_with_logits"],
    device: Literal["auto", "cpu", "cuda"],
    early_stopping_patience: int,
    sequence_length: int,
    contamination: float,
    anomaly_class: str | None,
    tune: bool,
    tuning_trials: int,
    study_name: str,
    checkpoint_path: Path,
    optuna_storage: Path,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], dict[str, float], dict[str, Any]]:
    if algorithm not in _CLASSIFIERS | _ANOMALY_MODELS:
        raise ValueError(f"Unsupported algorithm '{algorithm}'.")
    if algorithm in _ANOMALY_MODELS and anomaly_class not in dataset.class_names:
        raise ValueError("Select an anomaly class present in the dataset target.")
    if algorithm not in _ANOMALY_MODELS and loss_function == "bce_with_logits":
        if len(dataset.class_names) != 2:
            raise ValueError("bce_with_logits is only supported for binary targets.")
    if algorithm == "lstm" and len(dataset.features) <= sequence_length:
        raise ValueError(
            f"LSTM training needs more than {sequence_length} dataset rows."
        )

    actual_device = _resolve_device(algorithm, device)
    labels = pd.factorize(dataset.labels, sort=True)[0].astype(np.int64)
    prepared = _prepare(dataset, labels, algorithm, test_size, random_state, sequence_length)
    parameters: dict[str, Any] = {
        "algorithm": algorithm,
        "random_state": random_state,
        "test_size": test_size,
        "device": actual_device,
        "early_stopping_patience": early_stopping_patience,
        "sequence_length": sequence_length if algorithm == "lstm" else None,
        "contamination": contamination if algorithm in _ANOMALY_MODELS else None,
        "anomaly_class": anomaly_class,
        "loss_function": loss_function if algorithm in _TORCH_MODELS else None,
        "n_estimators": n_estimators if algorithm in {"random_forest", "xgboost", "isolation_forest"} else None,
        "max_depth": max_depth if algorithm in {"random_forest", "xgboost"} else None,
        "epochs": epochs if algorithm in _TORCH_MODELS else None,
        "batch_size": batch_size if algorithm in _TORCH_MODELS else None,
        "learning_rate": learning_rate if algorithm in _TORCH_MODELS | {"xgboost"} else None,
        "hidden_units": hidden_units if algorithm in _TORCH_MODELS else None,
        "tuned": tune,
    }

    if tune:
        parameters.update(
            _tune(
                dataset=dataset,
                algorithm=algorithm,
                prepared=prepared,
                base_parameters=parameters,
                trials=tuning_trials,
                study_name=study_name,
                random_state=random_state,
                device=actual_device,
                sequence_length=sequence_length,
                anomaly_class=anomaly_class,
                contamination=contamination,
                loss_function=loss_function,
                storage=optuna_storage,
                callback=progress_callback,
            )
        )
        n_estimators = int(parameters.get("n_estimators", n_estimators))
        max_depth = parameters.get("max_depth") or max_depth
        batch_size = int(parameters.get("batch_size") or batch_size)
        learning_rate = float(parameters.get("learning_rate") or learning_rate)
        hidden_units = int(parameters.get("hidden_units") or hidden_units)
        contamination = float(parameters.get("contamination") or contamination)

    model, metrics, history, model_data = _fit(
        algorithm=algorithm,
        prepared=prepared,
        class_names=dataset.class_names,
        random_state=random_state,
        device=actual_device,
        n_estimators=n_estimators,
        max_depth=max_depth,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        hidden_units=hidden_units,
        loss_function=loss_function,
        early_stopping_patience=early_stopping_patience,
        sequence_length=sequence_length,
        contamination=contamination,
        anomaly_class=anomaly_class,
        checkpoint_path=checkpoint_path,
        callback=progress_callback,
        progress_start=20 if tune else 0,
    )
    preprocessor = prepared["preprocessor"]
    bundle: dict[str, Any] = {
        "algorithm": algorithm,
        "preprocessor": preprocessor,
        "feature_names": dataset.feature_names,
        "transformed_feature_names": preprocessor.get_feature_names_out().tolist(),
        "class_names": dataset.class_names,
        "device": actual_device,
        "anomaly_class": anomaly_class,
        **model_data,
    }
    if algorithm in {"random_forest", "xgboost", "isolation_forest"}:
        bundle["estimator"] = model
    else:
        bundle["state_dict"] = {
            key: value.detach().cpu().numpy().copy()
            for key, value in model.state_dict().items()
        }
    if progress_callback:
        progress_callback(
            {
                "stage": "completed",
                "progress": 100,
                "message": "Training and evaluation complete",
                "metrics": metrics,
            }
        )
    parameters.update(
        {
            "device": actual_device,
            "best_epoch": model_data.get("best_epoch"),
            "best_iteration": model_data.get("best_iteration"),
            "checkpoint": str(checkpoint_path),
        }
    )
    return bundle, metrics, parameters


def predict_advanced_model(
    bundle: dict[str, Any], records: list[dict[str, Any]]
) -> list[str]:
    if not records:
        raise ValueError("Prediction requires at least one input row.")
    frame = pd.DataFrame.from_records(records)
    feature_names: list[str] = bundle["feature_names"]
    missing = [name for name in feature_names if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}.")
    features = np.asarray(
        bundle["preprocessor"].transform(frame.loc[:, feature_names]),
        dtype=np.float32,
    )
    algorithm = bundle["algorithm"]
    classes: list[str] = bundle["class_names"]

    if algorithm in {"random_forest", "xgboost"}:
        predicted = bundle["estimator"].predict(features).astype(int)
    elif algorithm == "isolation_forest":
        is_anomaly = bundle["estimator"].predict(features) == -1
        normal_class = next(name for name in classes if name != bundle["anomaly_class"])
        return [
            bundle["anomaly_class"] if bool(value) else normal_class
            for value in is_anomaly
        ]
    elif algorithm == "autoencoder":
        network = _load_network(bundle, torch.device("cpu"))
        with torch.no_grad():
            residual = (
                network(torch.from_numpy(features)) - torch.from_numpy(features)
            ).pow(2).mean(dim=1).numpy()
        is_anomaly = residual > float(bundle["threshold"])
        normal_class = next(name for name in classes if name != bundle["anomaly_class"])
        return [
            bundle["anomaly_class"] if bool(value) else normal_class
            for value in is_anomaly
        ]
    elif algorithm in {"neural_network", "pytorch_mlp"}:
        network = _load_network(bundle, torch.device("cpu"))
        with torch.no_grad():
            logits = network(torch.from_numpy(features))
            predicted = _class_predictions(logits, bundle["loss_function"])
    elif algorithm == "lstm":
        sequence_length = int(bundle["sequence_length"])
        if len(features) < sequence_length:
            raise ValueError(
                f"LSTM prediction needs at least {sequence_length} input rows."
            )
        windows = _windows(features, sequence_length)
        network = _load_network(bundle, torch.device("cpu"))
        with torch.no_grad():
            predicted = network(torch.from_numpy(windows)).argmax(dim=1).numpy()
    else:
        raise ValueError(f"Unsupported model algorithm '{algorithm}'.")

    return [classes[int(index)] for index in predicted]


def explain_advanced_model(
    bundle: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    if not records:
        raise ValueError("Explainability requires at least one input row.")
    frame = pd.DataFrame.from_records(records)
    feature_names: list[str] = bundle["feature_names"]
    missing = [name for name in feature_names if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}.")
    features = np.asarray(
        bundle["preprocessor"].transform(frame.loc[:, feature_names]),
        dtype=np.float32,
    )
    algorithm = bundle["algorithm"]
    transformed_names = bundle.get("transformed_feature_names", feature_names)

    if algorithm == "lstm":
        sequence_length = int(bundle["sequence_length"])
        if len(features) < sequence_length:
            raise ValueError(
                f"LSTM explanations need at least {sequence_length} input rows."
            )
        features = _windows(features, sequence_length).reshape(
            -1, sequence_length * features.shape[1]
        )
        transformed_names = [
            f"step_{step}_{name}"
            for step in range(sequence_length)
            for name in transformed_names
        ]
    if features.shape[1] > _MAX_EXPLAIN_FEATURES:
        raise ValueError(
            f"SHAP explanations are limited to {_MAX_EXPLAIN_FEATURES} transformed features."
        )

    explain_rows = features[:_MAX_EXPLAIN_ROWS]
    background = features[: min(20, len(features))]

    def score(values: np.ndarray) -> np.ndarray:
        matrix = np.asarray(values, dtype=np.float32)
        if algorithm == "lstm":
            matrix = matrix.reshape(-1, sequence_length, len(transformed_names) // sequence_length)
        if algorithm in {"random_forest", "xgboost"}:
            estimator = bundle["estimator"]
            if hasattr(estimator, "predict_proba"):
                probabilities = estimator.predict_proba(matrix)
                return probabilities[:, min(1, probabilities.shape[1] - 1)]
            return np.asarray(estimator.decision_function(matrix), dtype=np.float64)
        if algorithm == "isolation_forest":
            return -np.asarray(bundle["estimator"].decision_function(matrix))

        network = _load_network(bundle, torch.device("cpu"))
        inputs = torch.from_numpy(matrix)
        with torch.no_grad():
            output = network(inputs)
            if algorithm == "autoencoder":
                return (output - inputs).pow(2).mean(dim=1).numpy()
            if algorithm == "lstm":
                output = output.softmax(dim=1)
            elif bundle["loss_function"] == "bce_with_logits":
                output = output.sigmoid()
            else:
                output = output.softmax(dim=1)
            return output[:, min(1, output.shape[1] - 1)].numpy()

    import shap

    explainer = shap.KernelExplainer(score, background)
    values = np.asarray(
        explainer.shap_values(
            explain_rows,
            nsamples=max(100, 2 * features.shape[1] + 1),
            silent=True,
        )
    )
    if values.ndim == 3:
        values = values.mean(axis=0)
    importance = np.abs(values).mean(axis=0)
    ranked = sorted(
        (
            {"feature": str(name), "mean_absolute_shap": float(value)}
            for name, value in zip(transformed_names, importance, strict=True)
        ),
        key=lambda item: item["mean_absolute_shap"],
        reverse=True,
    )
    return {
        "explainer": "SHAP KernelExplainer",
        "sample_count": len(explain_rows),
        "features": ranked,
    }


def _prepare(
    dataset: Dataset,
    labels: np.ndarray,
    algorithm: Algorithm,
    test_size: float,
    random_state: int,
    sequence_length: int,
) -> dict[str, Any]:
    if algorithm == "lstm":
        split_at = int(len(labels) * (1 - test_size))
        split_at = min(max(split_at, sequence_length + 1), len(labels) - 1)
        preprocessor = _build_preprocessor(dataset.features.iloc[:split_at])
        features = np.asarray(
            preprocessor.fit_transform(dataset.features.iloc[:split_at]),
            dtype=np.float32,
        )
        remaining = np.asarray(
            preprocessor.transform(dataset.features.iloc[split_at:]),
            dtype=np.float32,
        )
        all_features = np.concatenate((features, remaining))
        windows = _windows(all_features, sequence_length)
        end_indices = np.arange(sequence_length - 1, len(labels))
        train_mask = end_indices < split_at
        return {
            "preprocessor": preprocessor,
            "train_x": windows[train_mask],
            "train_y": labels[end_indices[train_mask]],
            "test_x": windows[~train_mask],
            "test_y": labels[end_indices[~train_mask]],
        }

    train_indices, test_indices = _split_indices(
        labels, test_size, random_state, len(np.unique(labels))
    )
    preprocessor = _build_preprocessor(dataset.features.iloc[train_indices])
    train_x = np.asarray(
        preprocessor.fit_transform(dataset.features.iloc[train_indices]),
        dtype=np.float32,
    )
    test_x = np.asarray(
        preprocessor.transform(dataset.features.iloc[test_indices]),
        dtype=np.float32,
    )
    return {
        "preprocessor": preprocessor,
        "train_x": train_x,
        "train_y": labels[train_indices],
        "test_x": test_x,
        "test_y": labels[test_indices],
    }


def _fit(
    *,
    algorithm: Algorithm,
    prepared: dict[str, Any],
    class_names: list[str],
    random_state: int,
    device: str,
    n_estimators: int,
    max_depth: int | None,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    hidden_units: int,
    loss_function: str,
    early_stopping_patience: int,
    sequence_length: int,
    contamination: float,
    anomaly_class: str | None,
    checkpoint_path: Path | None,
    callback: ProgressCallback | None,
    progress_start: int,
) -> tuple[Any, dict[str, float], list[dict[str, float]], dict[str, Any]]:
    train_x = prepared["train_x"]
    test_x = prepared["test_x"]
    train_y = prepared["train_y"]
    test_y = prepared["test_y"]
    data: dict[str, Any] = {}
    history: list[dict[str, float]] = []

    if algorithm == "random_forest":
        model = RandomForestClassifier(
            n_estimators=min(n_estimators, 10) if callback else n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=1,
            warm_start=callback is not None,
        )
        if callback:
            step = max(1, n_estimators // 10)
            for tree_count in range(step, n_estimators + step, step):
                current_count = min(tree_count, n_estimators)
                model.set_params(n_estimators=current_count)
                model.fit(train_x, train_y)
                current_probabilities = _aligned_probabilities(
                    model, test_x, len(class_names)
                )
                current_predictions = model.predict(test_x).astype(int)
                current_metrics = _metrics(
                    test_y,
                    current_predictions,
                    float(
                        log_loss(
                            test_y,
                            current_probabilities,
                            labels=np.arange(len(class_names)),
                        )
                    ),
                )
                history.append(current_metrics)
                callback(
                    {
                        "stage": "training",
                        "progress": progress_start
                        + int(current_count / n_estimators * (75 if progress_start else 95)),
                        "epoch": current_count,
                        "total_epochs": n_estimators,
                        "message": f"Trees {current_count}/{n_estimators}",
                        "metrics": current_metrics,
                    }
                )
                if current_count == n_estimators:
                    break
            model.set_params(warm_start=False)
        else:
            model.fit(train_x, train_y)
        probabilities = _aligned_probabilities(model, test_x, len(class_names))
        predicted = model.predict(test_x).astype(int)
        metrics = _metrics(
            test_y,
            predicted,
            float(log_loss(test_y, probabilities, labels=np.arange(len(class_names)))),
        )
        _save_joblib_checkpoint(checkpoint_path, model)
        _notify(callback, progress_start + 95, "evaluation", "Random Forest evaluated")
        return model, metrics, history, data

    if algorithm == "xgboost":
        import xgboost as xgb

        fit_x, valid_x, fit_y, valid_y = _validation_split(
            train_x, train_y, random_state
        )
        progress = _XGBoostProgress(callback, n_estimators, progress_start)
        objective = "binary:logistic" if len(class_names) == 2 else "multi:softprob"
        xgb_options: dict[str, Any] = {
            "n_estimators": n_estimators,
            "max_depth": max_depth or 6,
            "learning_rate": learning_rate,
            "objective": objective,
            "eval_metric": "logloss" if len(class_names) == 2 else "mlogloss",
            "random_state": random_state,
            "n_jobs": 1,
            "tree_method": "hist",
            "device": device,
            "early_stopping_rounds": early_stopping_patience or None,
            "callbacks": [progress.callback],
        }
        if len(class_names) > 2:
            xgb_options["num_class"] = len(class_names)
        model = xgb.XGBClassifier(
            **xgb_options,
        )
        model.fit(fit_x, fit_y, eval_set=[(valid_x, valid_y)], verbose=False)
        model.set_params(callbacks=None)
        probabilities = _aligned_probabilities(model, test_x, len(class_names))
        predicted = model.predict(test_x).astype(int)
        metrics = _metrics(
            test_y,
            predicted,
            float(log_loss(test_y, probabilities, labels=np.arange(len(class_names)))),
        )
        _save_joblib_checkpoint(checkpoint_path, model)
        data["best_iteration"] = int(getattr(model, "best_iteration", n_estimators - 1))
        return model, metrics, progress.history, data

    if algorithm == "isolation_forest":
        anomaly_index = class_names.index(anomaly_class or "")
        train_anomaly = (train_y == anomaly_index).astype(np.int64)
        test_anomaly = (test_y == anomaly_index).astype(np.int64)
        normal_features = train_x[train_anomaly == 0]
        if len(normal_features) < 2:
            raise ValueError("Isolation Forest needs at least two normal training rows.")
        model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=1,
        )
        _notify(callback, progress_start, "training", "Fitting Isolation Forest")
        model.fit(normal_features)
        predicted = (model.predict(test_x) == -1).astype(np.int64)
        metrics = _metrics(test_anomaly, predicted, float(1 - np.mean(test_anomaly == predicted)))
        _save_joblib_checkpoint(checkpoint_path, model)
        data["loss_kind"] = "holdout_error"
        _notify(callback, progress_start + 95, "evaluation", "Anomaly scores evaluated")
        return model, metrics, history, data

    if algorithm in _TORCH_MODELS:
        torch.manual_seed(random_state)
        input_size = int(train_x.shape[-1])
        if algorithm == "autoencoder":
            model: nn.Module = Autoencoder(input_size, hidden_units).to(device)
            anomaly_index = class_names.index(anomaly_class or "")
            normal_train = train_x[train_y != anomaly_index]
            normal_test = test_x[test_y != anomaly_index]
            if len(normal_train) < 2:
                raise ValueError("Autoencoder needs at least two normal training rows.")
            if len(normal_test) == 0:
                normal_test = normal_train
            fit_x, valid_x, _, _ = _validation_split(
                normal_train, np.zeros(len(normal_train), dtype=np.int64), random_state
            )
            train_tensor = fit_x
            validation_tensor = valid_x
            loss_function_for_training = "mse"
        else:
            output_size = _output_size(len(class_names), loss_function)
            model = (
                LSTMClassifier(input_size, output_size, hidden_units).to(device)
                if algorithm == "lstm"
                else MLPClassifier(input_size, output_size, hidden_units).to(device)
            )
            fit_x, valid_x, fit_y, valid_y = _validation_split(
                train_x, train_y, random_state
            )
            train_tensor = fit_x
            validation_tensor = valid_x
            loss_function_for_training = loss_function

        best_epoch, torch_history = _fit_torch(
            model=model,
            train_x=train_tensor,
            train_y=fit_y if algorithm != "autoencoder" else train_tensor,
            validation_x=validation_tensor,
            validation_y=valid_y if algorithm != "autoencoder" else validation_tensor,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            loss_function=loss_function_for_training,
            device=device,
            patience=early_stopping_patience,
            checkpoint_path=checkpoint_path,
            callback=callback,
            progress_start=progress_start,
        )
        data.update(
            {
                "input_size": input_size,
                "hidden_units": hidden_units,
                "device": device,
                "best_epoch": best_epoch,
            }
        )

        if algorithm == "autoencoder":
            with torch.no_grad():
                normal_errors = _reconstruction_errors(
                    model, torch.from_numpy(normal_train).to(device)
                )
                threshold = float(np.quantile(normal_errors, 1 - contamination))
                all_errors = _reconstruction_errors(
                    model, torch.from_numpy(test_x).to(device)
                )
            anomaly_labels = (test_y == anomaly_index).astype(np.int64)
            predictions = (all_errors > threshold).astype(np.int64)
            metrics = _metrics(
                anomaly_labels,
                predictions,
                float(np.mean(all_errors[test_y != anomaly_index]))
                if np.any(test_y != anomaly_index)
                else float(np.mean(all_errors)),
            )
            data.update({"threshold": threshold, "loss_kind": "reconstruction"})
            history = torch_history
        else:
            with torch.no_grad():
                test_inputs = torch.from_numpy(test_x).to(device)
                test_targets = torch.from_numpy(test_y).to(device)
                logits = model(test_inputs)
                loss = float(_torch_loss(logits, test_targets, loss_function).item())
                predicted = _class_predictions(logits, loss_function)
            metrics = _metrics(test_y, predicted, loss)
            history = torch_history
            data.update(
                {
                    "output_size": _output_size(len(class_names), loss_function),
                    "loss_function": loss_function,
                    "sequence_length": sequence_length if algorithm == "lstm" else None,
                }
            )
        return model, metrics, history, data

    raise ValueError(f"Unsupported algorithm '{algorithm}'.")


def _tune(
    *,
    dataset: Dataset,
    algorithm: Algorithm,
    prepared: dict[str, Any],
    base_parameters: dict[str, Any],
    trials: int,
    study_name: str,
    random_state: int,
    device: str,
    sequence_length: int,
    anomaly_class: str | None,
    contamination: float,
    loss_function: str,
    storage: Path,
    callback: ProgressCallback | None,
) -> dict[str, Any]:
    import optuna

    if len(prepared["train_x"]) < 5:
        raise ValueError(
            "Hyperparameter tuning needs at least five training rows."
        )
    tuning_train_x, tuning_valid_x, tuning_train_y, tuning_valid_y = (
        _validation_split(prepared["train_x"], prepared["train_y"], random_state)
    )
    tuning_prepared = {
        **prepared,
        "train_x": tuning_train_x,
        "train_y": tuning_train_y,
        "test_x": tuning_valid_x,
        "test_y": tuning_valid_y,
    }

    storage.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=f"sqlite:///{storage.as_posix()}",
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        candidate = dict(base_parameters)
        if algorithm in {"random_forest", "xgboost"}:
            candidate["n_estimators"] = trial.suggest_int("n_estimators", 25, 150)
            candidate["max_depth"] = trial.suggest_int("max_depth", 2, 12)
        elif algorithm == "isolation_forest":
            candidate["contamination"] = trial.suggest_float(
                "contamination", 0.01, 0.25
            )
        elif algorithm in _TORCH_MODELS:
            candidate["learning_rate"] = trial.suggest_float(
                "learning_rate", 1e-4, 5e-2, log=True
            )
            candidate["hidden_units"] = trial.suggest_int(
                "hidden_units", 8, 128, step=8
            )
            candidate["batch_size"] = trial.suggest_categorical(
                "batch_size", [32, 64, 128]
            )
        model, metrics, _, _ = _fit(
            algorithm=algorithm,
            prepared=tuning_prepared,
            class_names=dataset.class_names,
            random_state=random_state,
            device=device,
            n_estimators=int(candidate.get("n_estimators") or 100),
            max_depth=candidate.get("max_depth"),
            epochs=min(30, int(candidate.get("epochs") or 30)),
            batch_size=int(candidate.get("batch_size") or 64),
            learning_rate=float(candidate.get("learning_rate") or 0.001),
            hidden_units=int(candidate.get("hidden_units") or 64),
            loss_function=loss_function,
            early_stopping_patience=min(5, int(candidate.get("early_stopping_patience") or 5)),
            sequence_length=sequence_length,
            contamination=float(candidate.get("contamination") or contamination),
            anomaly_class=anomaly_class,
            checkpoint_path=None,
            callback=None,
            progress_start=0,
        )
        del model
        if callback:
            callback(
                {
                    "stage": "tuning",
                    "progress": int((trial.number + 1) / trials * 20),
                    "completed_trials": trial.number + 1,
                    "total_trials": trials,
                    "message": f"Optuna trial {trial.number + 1}/{trials} complete",
                    "metrics": metrics,
                }
            )
        return metrics["f1_score"]

    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    logger.info(
        "Optuna completed %s trials for %s with F1 %.4f",
        len(study.trials),
        algorithm,
        study.best_value,
    )
    return study.best_params


def _validation_split(
    features: np.ndarray, labels: np.ndarray, random_state: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(features) < 5:
        return features, features, labels, labels
    validation_size = max(1, int(np.ceil(len(features) * 0.15)))
    if len(features) - validation_size < 2:
        return features, features, labels, labels
    classes, counts = np.unique(labels, return_counts=True)
    stratify = (
        labels
        if len(classes) > 1 and counts.min() >= 2 and validation_size >= len(classes)
        else None
    )
    return train_test_split(
        features,
        labels,
        test_size=validation_size,
        random_state=random_state,
        stratify=stratify,
    )


def _fit_torch(
    *,
    model: nn.Module,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    loss_function: str,
    device: str,
    patience: int,
    checkpoint_path: Path | None,
    callback: ProgressCallback | None,
    progress_start: int,
) -> tuple[int, list[dict[str, float]]]:
    x_tensor = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    y_dtype = torch.float32 if loss_function in {"bce_with_logits", "mse"} else torch.long
    y_tensor = torch.as_tensor(train_y, dtype=y_dtype, device=device)
    validation_tensor = torch.as_tensor(validation_x, dtype=torch.float32, device=device)
    validation_targets = torch.as_tensor(validation_y, dtype=y_dtype, device=device)
    batches = DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=min(batch_size, len(x_tensor)),
        shuffle=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        for batch_x, batch_y in batches:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = _torch_loss(output, batch_y, loss_function)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_output = model(validation_tensor)
            validation_loss = float(
                _torch_loss(validation_output, validation_targets, loss_function).item()
            )
            metrics = (
                {"loss": validation_loss}
                if loss_function == "mse"
                else _metrics(
                    validation_targets.detach().cpu().numpy(),
                    _class_predictions(validation_output, loss_function),
                    validation_loss,
                )
            )
        history.append(metrics)

        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
            if checkpoint_path:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {"state_dict": best_state, "epoch": best_epoch},
                    checkpoint_path,
                )
        else:
            epochs_without_improvement += 1

        if callback:
            callback(
                {
                    "stage": "training",
                    "progress": progress_start
                    + int((epoch + 1) / epochs * (75 if progress_start else 95)),
                    "epoch": epoch + 1,
                    "total_epochs": epochs,
                    "message": f"Epoch {epoch + 1}/{epochs}",
                    "metrics": metrics,
                }
            )
        if patience > 0 and epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")
    model.load_state_dict(best_state)
    return best_epoch, history


def _torch_loss(
    output: torch.Tensor, target: torch.Tensor, loss_function: str
) -> torch.Tensor:
    if loss_function == "mse":
        return nn.MSELoss()(output, target)
    if loss_function == "bce_with_logits":
        return nn.BCEWithLogitsLoss()(output.flatten(), target.float())
    return nn.CrossEntropyLoss()(output, target.long())


def _class_predictions(logits: torch.Tensor, loss_function: str) -> np.ndarray:
    if loss_function == "bce_with_logits":
        return (torch.sigmoid(logits).flatten() >= 0.5).long().cpu().numpy()
    return logits.argmax(dim=1).long().cpu().numpy()


def _aligned_probabilities(
    estimator: Any, features: np.ndarray, class_count: int
) -> np.ndarray:
    probabilities = np.zeros((len(features), class_count), dtype=np.float64)
    estimator_probabilities = estimator.predict_proba(features)
    probabilities[:, np.asarray(estimator.classes_, dtype=int)] = estimator_probabilities
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _windows(features: np.ndarray, sequence_length: int) -> np.ndarray:
    return np.asarray(
        [
            features[end - sequence_length + 1 : end + 1]
            for end in range(sequence_length - 1, len(features))
        ],
        dtype=np.float32,
    )


def _resolve_device(algorithm: Algorithm, requested: str) -> str:
    supports_cuda = algorithm in _TORCH_MODELS | {"xgboost"}
    if requested == "cuda" and not supports_cuda:
        raise ValueError(f"CUDA is not supported by {algorithm}; choose CPU.")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available in this environment.")
    if requested == "auto":
        return "cuda" if supports_cuda and torch.cuda.is_available() else "cpu"
    return requested


def _load_network(bundle: dict[str, Any], device: torch.device) -> nn.Module:
    algorithm = bundle["algorithm"]
    input_size = int(bundle["input_size"])
    hidden_units = int(bundle["hidden_units"])
    if algorithm == "autoencoder":
        network: nn.Module = Autoencoder(input_size, hidden_units)
    elif algorithm == "lstm":
        network = LSTMClassifier(
            input_size, int(bundle["output_size"]), hidden_units
        )
    else:
        network = MLPClassifier(input_size, int(bundle["output_size"]), hidden_units)
    state_dict = {
        key: torch.as_tensor(value) for key, value in bundle["state_dict"].items()
    }
    network.load_state_dict(state_dict)
    network.to(device)
    network.eval()
    return network


def _reconstruction_errors(model: nn.Module, features: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return (
            model(features) - features
        ).pow(2).mean(dim=1).detach().cpu().numpy()


def _save_joblib_checkpoint(path: Path | None, model: Any) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)


def _notify(
    callback: ProgressCallback | None, progress: int, stage: str, message: str
) -> None:
    if callback:
        callback(
            {
                "stage": stage,
                "progress": min(progress, 99),
                "message": message,
            }
        )
