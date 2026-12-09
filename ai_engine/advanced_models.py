from __future__ import annotations

import torch
from torch import nn


class MLPClassifier(nn.Module):
    def __init__(self, input_size: int, output_size: int, hidden_units: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, output_size),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, output_size: int, hidden_units: int) -> None:
        super().__init__()
        self.recurrent = nn.LSTM(input_size, hidden_units, batch_first=True)
        self.output = nn.Linear(hidden_units, output_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.recurrent(inputs)
        return self.output(sequence[:, -1, :])


class Autoencoder(nn.Module):
    def __init__(self, input_size: int, hidden_units: int) -> None:
        super().__init__()
        bottleneck = max(1, hidden_units // 2)
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, bottleneck),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, input_size),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(inputs))
