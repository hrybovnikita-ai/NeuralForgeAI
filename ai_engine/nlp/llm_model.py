from torch import nn

from ai_engine.nlp.embeddings import TokenPositionEmbedding
from ai_engine.nlp.transformer import TransformerBlock


class NeuralForgeLLM(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=128,
        num_heads=4,
        num_layers=4,
        max_seq_len=256,
        dropout=0.1
    ):
        super().__init__()

        self.max_seq_len = max_seq_len

        self.embeddings = TokenPositionEmbedding(
            vocab_size,
            d_model,
            max_seq_len,
            dropout
        )

        self.blocks = nn.Sequential(*[
            TransformerBlock(
                d_model,
                num_heads,
                dropout
            )
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

    def forward(self, x):

        x = self.embeddings(x)
        x = self.blocks(x)
        x = self.norm(x)

        return self.lm_head(x)

    def count_parameters(self):

        return sum(
            p.numel() for p in self.parameters()
        )