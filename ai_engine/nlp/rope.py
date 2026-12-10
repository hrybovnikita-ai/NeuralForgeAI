import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim,
        max_seq_len=512,
        base=10000.0
    ):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even")
        inv_freq = 1.0 / (
            base ** (
                torch.arange(0, head_dim, 2).float()
                / head_dim
            )
        )

        positions = torch.arange(
            max_seq_len
        ).float()

        frequencies = torch.outer(
            positions, inv_freq
        )

        self.register_buffer(
            "cos_cached",
            frequencies.cos(),
            persistent=False
        )

        self.register_buffer(
            "sin_cached",
            frequencies.sin(),
            persistent=False
        )

    def forward(self, x):
        seq_len = x.size(-2)
        if seq_len > self.cos_cached.size(0):
            raise ValueError("Sequence is too long")

        cos = self.cos_cached[
            :seq_len
        ].to(x.dtype)[None, None, :, :]

        sin = self.sin_cached[
            :seq_len
        ].to(x.dtype)[None, None, :, :]

        even = x[..., 0::2]
        odd = x[..., 1::2]

        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos

        return torch.stack(
            (rotated_even, rotated_odd),
            dim=-1
        ).flatten(-2)