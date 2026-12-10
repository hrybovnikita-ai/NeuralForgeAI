from torch import nn

from ai_engine.nlp.attention import MultiHeadSelfAttention


class TransformerBlock(nn.Module):

    def __init__(
        self,
        d_model=128,
        num_heads=4,
        dropout=0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.attention = MultiHeadSelfAttention(
            d_model,
            num_heads,
            dropout
        )

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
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