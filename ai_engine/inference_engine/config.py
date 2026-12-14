"""Configuration for NeuralForge AI Inference Engine v2.0."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal
import math


ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

ENGINE_VERSION = "2.0.0"

DeviceType = Literal["auto", "cpu", "cuda"]
ModelType = Literal["qwen", "neuralforge"]


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    system: str = (
        "You are NeuralForge AI, "
        "a helpful multilingual AI assistant."
    )

    def __post_init__(self):
        if not 1 <= self.max_new_tokens <= 4096:
            raise ValueError("Invalid max_new_tokens")

        if not math.isfinite(self.temperature):
            raise ValueError("Temperature must be finite")

        if not 0 <= self.temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2")

        if not 0 <= self.top_k <= 200:
            raise ValueError("Invalid top_k")

        if not 0 < self.top_p <= 1:
            raise ValueError("Top-p must be between 0 and 1")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    model_type: ModelType
    model_id: str | None = None
    adapter_path: Path | None = None
    checkpoint: Path | None = None
    tokenizer_path: Path | None = None
    experimental: bool = False


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qwen-base": ModelSpec(
        id="qwen-base",
        name="Qwen 2.5 1.5B Instruct",
        model_type="qwen",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
    ),

    "qwen-lora-v1": ModelSpec(
        id="qwen-lora-v1",
        name="Qwen LoRA v1",
        model_type="qwen",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_path=MODELS_DIR / "qwen25_1_5b_lora",
    ),

    "qwen-lora-v2": ModelSpec(
        id="qwen-lora-v2",
        name="Qwen LoRA v2 — Checkpoint 1100",
        model_type="qwen",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        adapter_path=(
            MODELS_DIR
            / "qwen25_1_5b_lora_v2"
            / "checkpoint-1100"
        ),
        experimental=True,
    ),

    "neuralforge-v3": ModelSpec(
        id="neuralforge-v3",
        name="NeuralForge LLM v3",
        model_type="neuralforge",
        checkpoint=MODELS_DIR / "llm_v3" / "best.pt",
        tokenizer_path=MODELS_DIR / "llm_v3" / "tokenizer.json",
        experimental=True,
    ),
}


@dataclass(frozen=True)
class InferenceConfig:
    device: DeviceType = "auto"
    default_model: str = "qwen-base"
    max_loaded_models: int = 1
    max_prompt_chars: int = 16000

    def __post_init__(self):
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Unsupported device")

        if self.default_model not in MODEL_REGISTRY:
            raise ValueError("Unknown default model")

        if self.max_loaded_models != 1:
            raise ValueError("Only one loaded model is supported")

        if self.max_prompt_chars <= 0:
            raise ValueError("Invalid prompt limit")

    def to_dict(self) -> dict:
        return asdict(self)
