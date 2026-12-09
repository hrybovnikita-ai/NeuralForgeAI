from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

logger = logging.getLogger(__name__)
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")


class ModelStore:
    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir.resolve()
        self._write_lock = threading.Lock()

    def save(
        self,
        name: str,
        algorithm: str,
        bundle: dict[str, Any],
        metrics: dict[str, float],
        extra_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._validate_name(name)
        with self._write_lock:
            model_dir = self.models_dir / name
            model_dir.mkdir(parents=True, exist_ok=True)
            versions = [
                int(path.name[1:])
                for path in model_dir.iterdir()
                if path.is_dir()
                and re.fullmatch(r"v[1-9][0-9]*", path.name)
            ]
            version = max(versions, default=0) + 1
            version_dir = model_dir / f"v{version}"
            version_dir.mkdir()
            artifact_path = version_dir / "model.joblib"
            metadata_path = version_dir / "metadata.json"
            artifact_tmp = version_dir / "model.joblib.tmp"
            metadata_tmp = version_dir / "metadata.json.tmp"

            try:
                joblib.dump(bundle, artifact_tmp)
                metadata = {
                    "id": f"{name}:v{version}",
                    "name": name,
                    "version": version,
                    "algorithm": algorithm,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "metrics": metrics,
                    "features": bundle["feature_names"],
                    "classes": bundle["class_names"],
                    "architecture": (
                        {
                            "input_units": bundle["input_size"],
                            "hidden_units": bundle["hidden_units"],
                            "output_units": bundle["output_size"],
                            "loss_function": bundle["loss_function"],
                        }
                        if algorithm == "neural_network"
                        else (
                            {
                                "input_units": bundle["input_size"],
                                "hidden_units": bundle["hidden_units"],
                                "output_units": bundle.get(
                                    "output_size", bundle["input_size"]
                                ),
                                "sequence_length": bundle.get("sequence_length"),
                            }
                            if algorithm in {"pytorch_mlp", "lstm", "autoencoder"}
                            else None
                        )
                    ),
                }
                if extra_metadata:
                    metadata.update(extra_metadata)
                metadata_tmp.write_text(
                    json.dumps(metadata, indent=2), encoding="utf-8"
                )
                artifact_tmp.replace(artifact_path)
                metadata_tmp.replace(metadata_path)
            except Exception:
                for temporary_file in (artifact_tmp, metadata_tmp):
                    temporary_file.unlink(missing_ok=True)
                if not metadata_path.exists() and not artifact_path.exists():
                    version_dir.rmdir()
                raise

        logger.info("Saved model %s version %s", name, version)
        return metadata

    def list_models(self) -> list[dict[str, Any]]:
        if not self.models_dir.exists():
            return []
        models: list[dict[str, Any]] = []
        for model_dir in sorted(self.models_dir.iterdir()):
            if not model_dir.is_dir() or not _MODEL_NAME.fullmatch(model_dir.name):
                continue
            versions = self.list_versions(model_dir.name)
            if versions:
                models.append(versions[0])
        return models

    def list_versions(self, name: str) -> list[dict[str, Any]]:
        model_dir = self._model_dir(name)
        if not model_dir.is_dir():
            return []
        versions: list[dict[str, Any]] = []
        for version_dir in model_dir.iterdir():
            if version_dir.is_dir() and re.fullmatch(r"v[1-9][0-9]*", version_dir.name):
                metadata_path = version_dir / "metadata.json"
                if metadata_path.is_file():
                    versions.append(self._read_metadata(metadata_path))
        return sorted(versions, key=lambda item: item["version"], reverse=True)

    def load(
        self, name: str, version: int | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        model_dir = self._model_dir(name)
        if version is None:
            versions = self.list_versions(name)
            if not versions:
                raise FileNotFoundError(f"Model '{name}' was not found.")
            version = versions[0]["version"]

        if version < 1:
            raise FileNotFoundError(f"Model version '{version}' was not found.")
        version_dir = model_dir / f"v{version}"
        metadata_path = version_dir / "metadata.json"
        artifact_path = version_dir / "model.joblib"
        if not metadata_path.is_file() or not artifact_path.is_file():
            raise FileNotFoundError(
                f"Model '{name}' version '{version}' was not found."
            )

        metadata = self._read_metadata(metadata_path)
        bundle = joblib.load(artifact_path)
        return bundle, metadata

    def _model_dir(self, name: str) -> Path:
        self._validate_name(name)
        return self.models_dir / name

    @staticmethod
    def _validate_name(name: str) -> None:
        if not _MODEL_NAME.fullmatch(name):
            raise ValueError(
                "Model names must be 1-48 characters using letters, numbers, "
                "underscores, or hyphens."
            )

    @staticmethod
    def _read_metadata(path: Path) -> dict[str, Any]:
        with path.open(encoding="utf-8") as metadata_file:
            return json.load(metadata_file)
