"""Local Qwen2.5-1.5B-Instruct LoRA/QLoRA training and chat (free / offline-capable)."""

from ai_engine.qwen_lora.config import QwenLoraConfig

__all__ = ["QwenLoraConfig", "train_lora", "QwenChat"]


def __getattr__(name: str):
    if name == "train_lora":
        from ai_engine.qwen_lora.train import train_lora

        return train_lora
    if name == "QwenChat":
        from ai_engine.qwen_lora.chat_generate import QwenChat

        return QwenChat
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
