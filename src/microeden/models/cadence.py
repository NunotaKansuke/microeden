"""Cadence-only shortcut diagnostic."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from ..data import IrregularBatch


@dataclass(frozen=True)
class CadenceMLPConfig:
    input_channels: int = 9
    hidden_channels: int = 64
    num_classes: int = 3
    dropout: float = 0.2


class CadenceMLPClassifier(nn.Module):
    """Predict from global features only to expose cadence/coverage shortcuts."""

    def __init__(self, config: CadenceMLPConfig | None = None) -> None:
        super().__init__()
        self.config = config or CadenceMLPConfig()
        self.network = nn.Sequential(
            nn.LayerNorm(self.config.input_channels),
            nn.Linear(self.config.input_channels, self.config.hidden_channels),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_channels, self.config.num_classes),
        )

    def forward(self, batch: IrregularBatch) -> torch.Tensor:
        if batch.global_features.shape[-1] != self.config.input_channels:
            raise ValueError(
                f"expected {self.config.input_channels} global features, "
                f"got {batch.global_features.shape[-1]}"
            )
        return self.network(batch.global_features)

