import torch
from torch import nn


class TokenPositionEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=128,
        max_seq_len=256,
        dropout=0.1
    ):
        super().__init__()

        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            d_model
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        batch_size, seq_len = x.shape

        if seq_len > self.max_seq_len:
            raise ValueError("Sequence is too long")

        positions = torch.arange(
            seq_len,
            device=x.device
        )

        tokens = self.token_embedding(x)

        positional = self.position_embedding(
            positions
        )

        return self.dropout(tokens + positional)