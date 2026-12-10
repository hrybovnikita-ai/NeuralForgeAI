from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    def __init__(
        self,
        d_model=128,
        hidden_dim=384,
        dropout=0.1
    ):
        super().__init__()
        self.gate = nn.Linear(
            d_model, hidden_dim, bias=False
        )
        self.up = nn.Linear(
            d_model, hidden_dim, bias=False
        )
        self.down = nn.Linear(
            hidden_dim, d_model, bias=False
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = F.silu(self.gate(x))
        values = self.up(x)
        return self.dropout(
            self.down(gate * values)
        )