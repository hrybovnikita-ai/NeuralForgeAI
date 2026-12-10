import torch
from torch import nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(dim)
        )

    def forward(self, x):
        normalized = x.float()
        normalized = normalized * torch.rsqrt(
            normalized.pow(2).mean(
                dim=-1,
                keepdim=True
            ) + self.eps
        )
        return normalized.to(x.dtype) * self.weight