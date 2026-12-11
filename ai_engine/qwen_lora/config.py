from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


@dataclass
class QwenLoraConfig:
    """Defaults tuned for RTX 4060 Ti 8GB (bf16 LoRA; optional 4-bit QLoRA)."""

    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    output_dir: str = "models/qwen25_1_5b_lora"
    # Expanded cleaned corpus (train/val/test); leaves legacy seed dir alone.
    dataset_dir: str = "datasets/qwen_instruct_expanded"
    max_seq_len: int = 768
    num_train_epochs: float = 1.0
    max_steps: int = -1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 1.5e-4
    warmup_steps: int = 50
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_steps: int = 100
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    use_qlora: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def output_path(self) -> Path:
        path = Path(self.output_dir)
        return path if path.is_absolute() else ROOT / path

    @property
    def dataset_path(self) -> Path:
        path = Path(self.dataset_dir)
        return path if path.is_absolute() else ROOT / path
