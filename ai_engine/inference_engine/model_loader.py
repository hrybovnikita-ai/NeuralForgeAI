"""Local model loader for Inference Engine v2.0."""

from __future__ import annotations

import gc
import json
import threading

from .config import (
    ENGINE_VERSION,
    MODEL_REGISTRY,
    ModelSpec,
    InferenceConfig,
)


class ModelLoader:
    def __init__(self, config: InferenceConfig | None = None):
        self.config = config or InferenceConfig()
        self._model = None
        self._model_id: str | None = None
        self._lock = threading.RLock()

    @property
    def loaded_model_id(self) -> str | None:
        return self._model_id

    def get_spec(self, model_id: str) -> ModelSpec:
        if model_id not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_id}")

        return MODEL_REGISTRY[model_id]

    def validate_model(self, model_id: str) -> dict:
        spec = self.get_spec(model_id)
        errors = []

        if spec.adapter_path is not None:
            required_files = [
                "adapter_config.json",
                "adapter_model.safetensors",
            ]

            for filename in required_files:
                path = spec.adapter_path / filename

                if not path.is_file() or path.stat().st_size == 0:
                    errors.append(f"Missing or empty file: {path}")

            config_path = spec.adapter_path / "adapter_config.json"

            if config_path.is_file():
                try:
                    metadata = json.loads(
                        config_path.read_text(encoding="utf-8")
                    )

                    if metadata.get(
                        "base_model_name_or_path"
                    ) != spec.model_id:
                        errors.append("Base model mismatch")

                except (OSError, ValueError, AttributeError):
                    errors.append("Invalid adapter configuration")

        if spec.checkpoint is not None:
            if not spec.checkpoint.is_file():
                errors.append("Checkpoint not found")

        if spec.tokenizer_path is not None:
            if not spec.tokenizer_path.is_file():
                errors.append("Tokenizer not found")

        return {
            "model_id": model_id,
            "name": spec.name,
            "model_type": spec.model_type,
            "valid": not errors,
            "experimental": spec.experimental,
            "errors": errors,
        }

    def list_models(self) -> list[dict]:
        return [
            self.validate_model(model_id)
            for model_id in MODEL_REGISTRY
        ]

    def load(self, model_id: str):
        with self._lock:
            if (
                self._model is not None
                and self._model_id == model_id
            ):
                return self._model

            validation = self.validate_model(model_id)

            if not validation["valid"]:
                raise RuntimeError(
                    "; ".join(validation["errors"])
                )

            spec = self.get_spec(model_id)
            self.unload()

            try:
                if spec.model_type == "qwen":
                    from ai_engine.qwen_lora.chat_generate import QwenChat

                    model = QwenChat(
                        model_id=spec.model_id,
                        adapter_path=spec.adapter_path,
                        device=self.config.device,
                    )

                elif spec.model_type == "neuralforge":
                    from ai_engine.llm_v3.chat_generate import (
                        NeuralForgeChatV3,
                    )

                    model = NeuralForgeChatV3(
                        checkpoint=spec.checkpoint,
                        tokenizer_path=spec.tokenizer_path,
                        device=self.config.device,
                    )

                else:
                    raise ValueError("Unsupported model type")

                self._model = model
                self._model_id = model_id

                return self._model

            except Exception:
                self.unload()
                raise

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._model_id = None

            gc.collect()

            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def status(self) -> dict:
        with self._lock:
            return {
                "status": "online",
                "version": ENGINE_VERSION,
                "device": self.config.device,
                "loaded_model": self._model_id,
                "loaded_models": int(self._model is not None),
                "available_models": self.list_models(),
            }


if __name__ == "__main__":
    loader = ModelLoader()
    print(
        json.dumps(
            loader.status(),
            indent=2,
            ensure_ascii=False,
        )
    )
