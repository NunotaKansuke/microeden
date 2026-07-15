"""Irregular-time GRU baseline operating only on observed points."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from ..data import IrregularBatch


@dataclass(frozen=True)
class GRUConfig:
    input_channels: int = 5
    hidden_channels: int = 128
    num_layers: int = 1
    dropout: float = 0.2
    num_classes: int = 3
    global_feature_channels: int = 9
    use_global_features: bool = True
    band_count: int = 0
    band_embedding_channels: int = 4


class IrregularGRUClassifier(nn.Module):
    """GRU baseline with packed sequences, so padding never reaches the GRU."""

    def __init__(self, config: GRUConfig | None = None) -> None:
        super().__init__()
        self.config = config or GRUConfig()
        self.band_embedding = (
            nn.Embedding(self.config.band_count, self.config.band_embedding_channels)
            if self.config.band_count > 0
            else None
        )
        input_channels = self.config.input_channels + (
            self.config.band_embedding_channels if self.band_embedding is not None else 0
        )
        self.gru = nn.GRU(
            input_size=input_channels,
            hidden_size=self.config.hidden_channels,
            num_layers=self.config.num_layers,
            batch_first=True,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0.0,
        )
        readout_channels = self.config.hidden_channels
        if self.config.use_global_features:
            readout_channels += self.config.global_feature_channels
        self.readout = nn.Sequential(
            nn.LayerNorm(readout_channels),
            nn.Linear(readout_channels, self.config.hidden_channels),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_channels, self.config.num_classes),
        )

    def forward(self, batch: IrregularBatch) -> torch.Tensor:
        observations = batch.observations
        if observations.shape[-1] != self.config.input_channels:
            raise ValueError(
                f"expected {self.config.input_channels} observation channels, "
                f"got {observations.shape[-1]}"
            )
        if self.band_embedding is not None:
            band_ids = batch.band_ids.clamp(0, self.config.band_count - 1)
            observations = torch.cat([observations, self.band_embedding(band_ids)], dim=-1)
        packed = pack_padded_sequence(
            observations,
            batch.lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        representation = hidden[-1]
        if self.config.use_global_features:
            if batch.global_features.shape[-1] != self.config.global_feature_channels:
                raise ValueError(
                    f"expected {self.config.global_feature_channels} global features, "
                    f"got {batch.global_features.shape[-1]}"
                )
            representation = torch.cat([representation, batch.global_features], dim=-1)
        return self.readout(representation)

