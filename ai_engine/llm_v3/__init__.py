from ai_engine.llm_v3.chat_template import ChatTemplateV3
from ai_engine.llm_v3.config import ModelConfig, TrainingConfig
from ai_engine.llm_v3.generation import generate
from ai_engine.llm_v3.model import NeuralForgeLLMV3

__all__ = [
    "ModelConfig",
    "TrainingConfig",
    "NeuralForgeLLMV3",
    "ChatTemplateV3",
    "NeuralForgeChatV3",
    "generate",
    "train",
    "save_checkpoint",
    "load_checkpoint",
    "train_sft",
]


def __getattr__(name: str):
    if name in {"train", "save_checkpoint", "load_checkpoint"}:
        from ai_engine.llm_v3 import training as _training

        return getattr(_training, name)
    if name == "train_sft":
        from ai_engine.llm_v3.sft_training import train_sft

        return train_sft
    if name == "NeuralForgeChatV3":
        from ai_engine.llm_v3.chat_generate import NeuralForgeChatV3

        return NeuralForgeChatV3
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
