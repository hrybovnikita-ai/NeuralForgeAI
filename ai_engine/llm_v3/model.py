from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ai_engine.llm_v3.attention import RotaryEmbedding
from ai_engine.llm_v3.config import ModelConfig
from ai_engine.llm_v3.transformer import RMSNorm, TransformerBlock


class NeuralForgeLLMV3(nn.Module):
    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config

        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.layers = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.num_layers)]
        )
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

        # Weight tying
        self.lm_head.weight = self.tok_embeddings.weight
        self.gradient_checkpointing = False

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = enabled

    def param_count(self) -> dict[str, int]:
        # nn.Module.parameters() already yields unique tensors; keep an explicit
        # unique map for clarity when reporting tied embedding / lm_head weights.
        unique = {p.data_ptr(): p.numel() for p in self.parameters()}
        unique_total = sum(unique.values())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "unique": unique_total,
            "trainable": trainable,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        batch, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}"
            )

        x = self.drop(self.tok_embeddings(input_ids))
        cos, sin = self.rope(seq_len, x.device, x.dtype)

        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(
                    layer,
                    x,
                    cos,
                    sin,
                    attention_mask,
                    use_reentrant=False,
                )
            else:
                x = layer(x, cos, sin, attention_mask)

        logits = self.lm_head(self.norm(x))
        result: dict[str, torch.Tensor] = {"logits": logits}

        if labels is not None:
            result["loss"] = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                ignore_index=-100,
            )
        return result
