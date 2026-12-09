from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import mlflow
from mlflow.exceptions import MlflowException

from ai_engine.advanced_training import (
    Algorithm,
    ProgressCallback,
    explain_advanced_model,
    predict_advanced_model,
    train_advanced_model,
)
from ai_engine.datasets import DatasetLoader
from ai_engine.model_store import ModelStore

logger = logging.getLogger(__name__)
_MLFLOW_EXPERIMENT_LOCK = threading.Lock()


class MLEngine:
    def __init__(self, datasets_dir: Path, models_dir: Path) -> None:
        self.dataset_loader = DatasetLoader(datasets_dir)
        self.model_store = ModelStore(models_dir)
        self.tracking_dir = models_dir.parent / "mlruns"
        self.tracking_database = models_dir.parent / "mlflow.db"
        self.optuna_storage = models_dir.parent / "optuna.db"

    def validate_dataset(
        self,
        target: str,
        records: list[dict[str, Any]] | None = None,
        dataset_path: str | None = None,
    ) -> dict[str, Any]:
        dataset = self.dataset_loader.load(target, records, dataset_path)
        return {
            "valid": True,
            "rows": len(dataset.features),
            "feature_count": len(dataset.feature_names),
            "features": dataset.feature_names,
            "classes": dataset.class_names,
        }

    def train(
        self,
        *,
        name: str,
        target: str,
        records: list[dict[str, Any]] | None = None,
        dataset_path: str | None = None,
        algorithm: Algorithm = "random_forest",
        test_size: float = 0.2,
        random_state: int = 42,
        n_estimators: int = 100,
        max_depth: int | None = None,
        epochs: int = 100,
        batch_size: int = 64,
        learning_rate: float = 0.001,
        hidden_units: int = 64,
        loss_function: Literal["cross_entropy", "bce_with_logits"] = "cross_entropy",
        device: Literal["auto", "cpu", "cuda"] = "auto",
        early_stopping_patience: int = 10,
        sequence_length: int = 8,
        contamination: float = 0.05,
        anomaly_class: str | None = None,
        tune: bool = False,
        tuning_trials: int = 10,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        dataset = self.dataset_loader.load(target, records, dataset_path)
        tracking_uri = f"sqlite:///{self.tracking_database.resolve().as_posix()}"
        mlflow.set_tracking_uri(tracking_uri)
        with _MLFLOW_EXPERIMENT_LOCK:
            experiment = mlflow.get_experiment_by_name("NeuralForge")
            if experiment is None:
                try:
                    experiment_id = mlflow.create_experiment(
                        "NeuralForge",
                        artifact_location=self.tracking_dir.resolve().as_uri(),
                    )
                except MlflowException:
                    experiment = mlflow.get_experiment_by_name("NeuralForge")
                    if experiment is None:
                        raise
                    experiment_id = experiment.experiment_id
            else:
                experiment_id = experiment.experiment_id
            mlflow.set_experiment(experiment_id=experiment_id)
        checkpoint_path = (
            self.model_store.models_dir
            / ".checkpoints"
            / f"{name}-{uuid4().hex}.ckpt"
        )
        base_parameters = {
            "algorithm": algorithm,
            "test_size": test_size,
            "random_state": random_state,
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "hidden_units": hidden_units,
            "loss_function": loss_function,
            "device": device,
            "early_stopping_patience": early_stopping_patience,
            "sequence_length": sequence_length,
            "contamination": contamination,
            "anomaly_class": anomaly_class,
            "tune": tune,
            "tuning_trials": tuning_trials,
        }
        with mlflow.start_run(run_name=name) as run:
            bundle, metrics, parameters = train_advanced_model(
                dataset=dataset,
                algorithm=algorithm,
                test_size=test_size,
                random_state=random_state,
                n_estimators=n_estimators,
                max_depth=max_depth,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                hidden_units=hidden_units,
                loss_function=loss_function,
                device=device,
                early_stopping_patience=early_stopping_patience,
                sequence_length=sequence_length,
                contamination=contamination,
                anomaly_class=anomaly_class,
                tune=tune,
                tuning_trials=tuning_trials,
                study_name=f"{name}-{run.info.run_id}",
                checkpoint_path=checkpoint_path,
                optuna_storage=self.optuna_storage,
                progress_callback=progress_callback,
            )
            complete_parameters = {**base_parameters, **parameters}
            mlflow.log_params(
                {
                    key: str(value)[:500]
                    for key, value in complete_parameters.items()
                    if value is not None and key != "checkpoint"
                }
            )
            mlflow.log_metrics(
                {
                    key: float(value)
                    for key, value in metrics.items()
                    if isinstance(value, (int, float))
                }
            )
            if checkpoint_path.is_file():
                mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")
            stored_parameters = {
                key: value
                for key, value in complete_parameters.items()
                if key != "checkpoint"
            }
            metadata = self.model_store.save(
                name,
                algorithm,
                bundle,
                metrics,
                extra_metadata={
                    "mlflow_run_id": run.info.run_id,
                    "tracking_uri": tracking_uri,
                    "training_parameters": stored_parameters,
                    "checkpoint_available": checkpoint_path.is_file(),
                },
            )
        logger.info("Training run %s persisted as %s", run.info.run_id, metadata["id"])
        return metadata

    def predict(
        self,
        name: str,
        records: list[dict[str, Any]],
        version: int | None = None,
    ) -> dict[str, Any]:
        bundle, metadata = self.model_store.load(name, version)
        predictions = predict_advanced_model(bundle, records)
        return {"model_id": metadata["id"], "predictions": predictions}

    def explain(
        self,
        name: str,
        records: list[dict[str, Any]],
        version: int | None = None,
    ) -> dict[str, Any]:
        bundle, metadata = self.model_store.load(name, version)
        explanation = explain_advanced_model(bundle, records)
        return {"model_id": metadata["id"], **explanation}

    def list_models(self) -> list[dict[str, Any]]:
        return self.model_store.list_models()

    def list_versions(self, name: str) -> list[dict[str, Any]]:
        return self.model_store.list_versions(name)

    def get_model(self, name: str, version: int | None = None) -> dict[str, Any]:
        _, metadata = self.model_store.load(name, version)
        return metadata
