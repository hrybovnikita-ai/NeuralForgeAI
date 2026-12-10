import torch
from torch import nn
from torch.nn import functional as F


class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        d_model=128,
        num_heads=4,
        dropout=0.1
    ):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads"
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(
            d_model,
            d_model * 3
        )

        self.output = nn.Linear(
            d_model,
            d_model
        )

    def forward(self, x):

        batch, seq_len, channels = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            batch,
            seq_len,
            3,
            self.num_heads,
            self.head_dim
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        attention = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=(
                self.dropout if self.training else 0.0
            ),
            is_causal=True
        )

        attention = attention.transpose(1, 2)

        attention = attention.reshape(
            batch,
            seq_len,
            channels
        )

        return self.output(attention)