from dataclasses import dataclass, asdict


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 512
    num_layers: int = 12
    num_heads: int = 8
    num_kv_heads: int = 4
    hidden_dim: int = 1536
    max_seq_len: int = 1024
    dropout: float = 0.1
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    def __post_init__(self):
        if self.d_model % self.num_heads != 0:
            raise ValueError("Invalid attention dimensions")

        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("Invalid KV heads")

        if self.head_dim % 2 != 0:
            raise ValueError("RoPE requires even head dimension")

    @property
    def head_dim(self):
        return self.d_model // self.num_heads

    def to_dict(self):
        return asdict(self)


@dataclass
class TrainingConfig:
    device: str = "cuda"
    precision: str = "bf16"

    batch_size: int = 2
    gradient_accumulation_steps: int = 16
    gradient_checkpointing: bool = True

    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0

    max_steps: int = 10000
    warmup_steps: int = 200
    eval_interval: int = 250
    save_interval: int = 500
    early_stopping_patience: int = 5

    seed: int = 42

    checkpoint_dir: str = "models/llm_v3"
    log_dir: str = "runs/llm_v3"

    def to_dict(self):
        return asdict(self)


if __name__ == "__main__":
    model = ModelConfig()
    training = TrainingConfig()

    print("NeuralForge LLM v3")
    print("Model configuration:", model.to_dict())
    print("Training configuration:", training.to_dict())
