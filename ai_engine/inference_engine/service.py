from __future__ import annotations

import json
from datetime import datetime, timezone

from .config import (
    ENGINE_VERSION,
    InferenceConfig,
    GenerationConfig,
)

from .model_loader import ModelLoader
from .runtime import InferenceRuntime
from .streaming import StreamingEngine
from .kv_cache import KVCacheManager
from .gpu_manager import GPUMemoryManager
from .benchmark import InferenceBenchmark


class GuardedModelLoader(ModelLoader):
    def __init__(self, config, gpu_manager):
        super().__init__(config)
        self.gpu_manager = gpu_manager

    def load(self, model_id: str):
        with self._lock:
            self.get_spec(model_id)
            if self.config.device != "cpu":
                import torch
                cuda_available = torch.cuda.is_available()
                if (
                    self.config.device == "cuda"
                    and not cuda_available
                ):
                    raise RuntimeError("CUDA unavailable")

                if cuda_available:
                    already_loaded = (
                        self.loaded_model_id == model_id
                    )

                    if not already_loaded:
                        self.unload()

                    required = (
                        512 if already_loaded
                        else 4096
                    )

                    availability = (
                        self.gpu_manager.check_availability(
                            required_memory_mb=required
                        )
                    )

                    if not availability["allowed"]:
                        raise RuntimeError(
                            "GPU inference blocked: "
                            + "; ".join(
                                availability["reasons"]
                            )
                        )

            return super().load(model_id)


class InferenceService:
    VERSION = ENGINE_VERSION
    def __init__(
        self,
        config: InferenceConfig | None = None,
    ):

        self.config = config or InferenceConfig()
        self.gpu_manager = GPUMemoryManager()

        self.loader = GuardedModelLoader(
            self.config,
            self.gpu_manager,
        )

        self.runtime = InferenceRuntime(
            config=self.config,
            loader=self.loader,
        )

        self.streaming = StreamingEngine(
            self.runtime
        )

        self.kv_cache = KVCacheManager()

        self.benchmark = InferenceBenchmark(
            self.streaming
        )

    def health(self) -> dict:
        return {
            "status": "online",
            "version": self.VERSION,
            "service": "inference_engine",
            "mode": "local",
            "checked_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "capabilities": {
                "text_generation": True,
                "streaming": True,
                "model_switching": True,
                "gpu_monitoring": True,
                "gpu_preflight": True,
                "kv_cache_estimation": True,
                "benchmarking": True,
                "persistent_kv_cache": False,
                "automatic_training": False,
            },
        }

    def get_models(self) -> list[dict]:
        return self.loader.list_models()

    def get_gpu(self) -> dict:
        return self.gpu_manager.status()

    def get_runtime(self) -> dict:
        return self.runtime.status()

    def get_cache(
        self,
        model_id: str,
        sequence_length: int = 1024,
        batch_size: int = 1,
        bytes_per_element: int = 2,
    ) -> dict:

        return self.kv_cache.estimate_model(
            model_id=model_id,
            sequence_length=sequence_length,
            batch_size=batch_size,
            bytes_per_element=bytes_per_element,
        )

    def generate(
        self,
        prompt: str,
        model_id: str | None = None,
        generation_config: GenerationConfig | None = None,
    ) -> dict:

        result = self.runtime.generate(
            prompt=prompt,
            model_id=model_id,
            generation_config=generation_config,
        )

        return result.to_dict()

    def stream(
        self,
        prompt: str,
        model_id: str | None = None,
        generation_config: GenerationConfig | None = None,
    ):

        return self.streaming.stream_sse(
            prompt=prompt,
            model_id=model_id,
            generation_config=generation_config,
        )

    def run_benchmark(
        self,
        model_id: str,
        prompt: str = "Explain artificial intelligence briefly.",
        runs: int = 3,
        max_new_tokens: int = 64,
    ) -> dict:

        return self.benchmark.run(
            model_id=model_id,
            prompt=prompt,
            runs=runs,
            max_new_tokens=max_new_tokens,
        )

    def unload(self) -> dict:
        self.runtime.unload()

        return {
            "status": "unloaded",
            "loaded_model": None,
        }

    def summary(self) -> dict:
        return {
            "status": "online",
            "version": self.VERSION,
            "service": "inference_engine",
            "health": self.health(),
            "config": self.config.to_dict(),
            "runtime": self.get_runtime(),
            "models": self.get_models(),
            "gpu": self.get_gpu(),
            "kv_cache": {
                "status": self.kv_cache.status(),
                "estimates": self.kv_cache.compare_models(),
            },
        }


if __name__ == "__main__":
    service = InferenceService()

    print(json.dumps(
        service.summary(),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ))
