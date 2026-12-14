from __future__ import annotations
from dataclasses import dataclass, asdict
import json


@dataclass(frozen=True)
class KVCacheConfig:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    sequence_length: int = 1024
    batch_size: int = 1
    bytes_per_element: int = 2

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid {name}")


class KVCacheManager:
    VERSION = "1.0.0"
    MODEL_CONFIGS = {
        "qwen-base": {
            "num_layers": 28,
            "num_kv_heads": 2,
            "head_dim": 128,
        },
        "qwen-lora-v1": {
            "num_layers": 28,
            "num_kv_heads": 2,
            "head_dim": 128,
        },
        "qwen-lora-v2": {
            "num_layers": 28,
            "num_kv_heads": 2,
            "head_dim": 128,
        },
        "neuralforge-v3": {
            "num_layers": 12,
            "num_kv_heads": 4,
            "head_dim": 64,
        },
    }

    def estimate(self, config: KVCacheConfig) -> dict:
        total_bytes = (
            2
            * config.num_layers
            * config.num_kv_heads
            * config.head_dim
            * config.sequence_length
            * config.batch_size
            * config.bytes_per_element
        )

        return {
            "status": "online",
            "version": self.VERSION,
            "mode": "estimation",
            "config": asdict(config),
            "estimated_bytes": total_bytes,
            "estimated_memory_mb": round(
                total_bytes / 1024**2, 4
            ),
            "estimated_memory_gb": round(
                total_bytes / 1024**3, 6
            ),
        }

    def estimate_model(
        self,
        model_id: str,
        sequence_length: int = 1024,
        batch_size: int = 1,
        bytes_per_element: int = 2,
    ) -> dict:

        if model_id not in self.MODEL_CONFIGS:
            raise ValueError(f"Unknown model: {model_id}")

        config = KVCacheConfig(
            **self.MODEL_CONFIGS[model_id],
            sequence_length=sequence_length,
            batch_size=batch_size,
            bytes_per_element=bytes_per_element,
        )

        result = self.estimate(config)
        result["model_id"] = model_id
        return result

    def compare_models(
        self,
        sequence_length: int = 1024,
        bytes_per_element: int = 2,
    ) -> list[dict]:

        return [
            self.estimate_model(
                model_id,
                sequence_length=sequence_length,
                bytes_per_element=bytes_per_element,
            )
            for model_id in self.MODEL_CONFIGS
        ]

    def status(self) -> dict:
        return {
            "status": "online",
            "version": self.VERSION,
            "mode": "estimation",
            "supported_models": list(self.MODEL_CONFIGS),
            "persistent_cache": False,
            "cache_reuse": False,
            "model_weights_loaded": False,
        }


if __name__ == "__main__":
    manager = KVCacheManager()
    print(json.dumps({
        "engine": manager.status(),
        "estimates": manager.compare_models(),
    }, indent=2))
