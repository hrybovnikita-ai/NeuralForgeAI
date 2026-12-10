import torch
from torch import nn
from torch.nn import functional as F

from ai_engine.nlp.rope import RotaryEmbedding
from ai_engine.nlp.rmsnorm import RMSNorm
from ai_engine.nlp.swiglu import SwiGLU


class RotarySelfAttention(nn.Module):

    def __init__(
        self,
        d_model=256,
        num_heads=8,
        max_seq_len=512,
        dropout=0.1
    ):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError("Invalid attention dimensions")

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(
            d_model, d_model * 3, bias=False
        )

        self.output = nn.Linear(
            d_model, d_model, bias=False
        )

        self.rope = RotaryEmbedding(
            self.head_dim,
            max_seq_len
        )

    def forward(self, x):

        batch, seq_len, channels = x.shape

        qkv = self.qkv(x).reshape(
            batch,
            seq_len,
            3,
            self.num_heads,
            self.head_dim
        )

        q, k, v = qkv.permute(
            2, 0, 3, 1, 4
        ).unbind(0)

        q = self.rope(q)
        k = self.rope(k)

        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=(
                self.dropout if self.training else 0.0
            )
        )
        attention = attention.transpose(
            1, 2
        ).reshape(batch, seq_len, channels)

        return self.output(attention)


class TransformerBlockV2(nn.Module):

    def __init__(
        self,
        d_model=256,
        num_heads=8,
        max_seq_len=512,
        dropout=0.1
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.attention = RotarySelfAttention(
            d_model,
            num_heads,
            max_seq_len,
            dropout
        )

        self.feed_forward = SwiGLU(
            d_model=d_model,
            hidden_dim=d_model * 3,
            dropout=dropout
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(
            self.attention(self.norm1(x))
        )
        x = x + self.feed_forward(
            self.norm2(x)
        )

        return x


class NeuralForgeLLMV2(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=256,
        num_heads=8,
        num_layers=6,
        max_seq_len=512,
        dropout=0.1
    ):
        super().__init__()

        self.max_seq_len = max_seq_len
        self.embedding = nn.Embedding(
            vocab_size, d_model
        )

        self.blocks = nn.ModuleList([
            TransformerBlockV2(
                d_model,
                num_heads,
                max_seq_len,
                dropout
            )
            for _ in range(num_layers)
        ])

        self.norm = RMSNorm(d_model)

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

        # Weight tying
        self.lm_head.weight = self.embedding.weight

        self.dropout = nn.Dropout(dropout)

        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.size(1) > self.max_seq_len:
            raise ValueError("Sequence is too long")

        x = self.dropout(self.embedding(x))

        for block in self.blocks:
            x = block(x)

        return self.lm_head(self.norm(x))

    def count_parameters(self):

        return sum(
            p.numel() for p in self.parameters()
        )