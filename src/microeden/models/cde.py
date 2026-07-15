"""Neural CDE classifier with per-object observed-interval controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..data import IrregularBatch


def _torchcde() -> Any:
    try:
        import torchcde
    except ImportError as error:  # pragma: no cover - exercised without the optional extra
        raise ImportError(
            "NeuralCDEClassifier requires the 'cde' extra: pip install -e '.[cde]'"
        ) from error
    return torchcde


@dataclass(frozen=True)
class CDEConfig:
    input_channels: int = 5
    hidden_channels: int = 128
    vector_field_hidden_channels: int = 128
    num_classes: int = 3
    global_feature_channels: int = 9
    use_global_features: bool = True
    interpolation: str = "linear"
    solver: str = "rk4"
    step_size: float = 1.0
    adjoint: bool = False
    dropout: float = 0.2
    band_count: int = 0
    band_embedding_channels: int = 4


class CDEVectorField(nn.Module):
    def __init__(self, hidden_channels: int, input_channels: int, width: int) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.input_channels = input_channels
        self.network = nn.Sequential(
            nn.Linear(hidden_channels, width),
            nn.GELU(),
            nn.Linear(width, hidden_channels * input_channels),
            nn.Tanh(),
        )

    def forward(self, time: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        del time
        return self.network(hidden).view(
            *hidden.shape[:-1], self.hidden_channels, self.input_channels
        )


def build_control_path(observations: torch.Tensor, interpolation: str):
    """Build a control whose interval contains exactly the supplied observations."""

    torchcde = _torchcde()
    if observations.ndim != 3 or observations.shape[0] != 1:
        raise ValueError("control observations must have shape [1, length, channels]")
    if observations.shape[1] < 2:
        raise ValueError("a CDE control requires at least two observations")
    if interpolation == "linear":
        coefficients = torchcde.linear_interpolation_coeffs(observations)
        return torchcde.LinearInterpolation(coefficients)
    if interpolation in {"cubic", "cubic_hermite"}:
        coefficients = torchcde.hermite_cubic_coefficients_with_backward_differences(observations)
        return torchcde.CubicSpline(coefficients)
    raise ValueError(f"unsupported interpolation: {interpolation}")


class NeuralCDEClassifier(nn.Module):
    """Encode each variable-length series only from its first to last observation."""

    def __init__(self, config: CDEConfig | None = None) -> None:
        super().__init__()
        self.config = config or CDEConfig()
        if self.config.interpolation not in {"linear", "cubic", "cubic_hermite"}:
            raise ValueError(f"unsupported interpolation: {self.config.interpolation}")
        self.band_embedding = (
            nn.Embedding(self.config.band_count, self.config.band_embedding_channels)
            if self.config.band_count > 0
            else None
        )
        control_channels = self.config.input_channels + (
            self.config.band_embedding_channels if self.band_embedding is not None else 0
        )
        self.initial = nn.Linear(control_channels, self.config.hidden_channels)
        self.vector_field = CDEVectorField(
            self.config.hidden_channels,
            control_channels,
            self.config.vector_field_hidden_channels,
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

    def _encode_one(
        self, observations: torch.Tensor, band_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        torchcde = _torchcde()
        if self.band_embedding is not None:
            if band_ids is None:
                raise ValueError("band ids are required when band embeddings are enabled")
            embedded = self.band_embedding(band_ids.clamp(0, self.config.band_count - 1))
            observations = torch.cat([observations, embedded], dim=-1)
        control = build_control_path(observations.unsqueeze(0), self.config.interpolation)
        interval = control.interval
        initial_value = control.evaluate(interval[0])
        hidden0 = self.initial(initial_value)
        hidden_path = torchcde.cdeint(
            X=control,
            func=self.vector_field,
            z0=hidden0,
            t=interval,
            method=self.config.solver,
            options={"step_size": self.config.step_size},
            adjoint=self.config.adjoint,
        )
        return hidden_path[:, -1]

    def forward(self, batch: IrregularBatch) -> torch.Tensor:
        if batch.observations.shape[-1] != self.config.input_channels:
            raise ValueError(
                f"expected {self.config.input_channels} observation channels, "
                f"got {batch.observations.shape[-1]}"
            )
        encoded = []
        for index, length_value in enumerate(batch.lengths.detach().cpu().tolist()):
            length = int(length_value)
            if length < 2:
                raise ValueError("Neural CDE requires at least two observations per object")
            sequence = batch.observations[index, :length]
            bands = batch.band_ids[index, :length] if self.band_embedding is not None else None
            encoded.append(self._encode_one(sequence, bands).squeeze(0))
        representation = torch.stack(encoded)
        if self.config.use_global_features:
            if batch.global_features.shape[-1] != self.config.global_feature_channels:
                raise ValueError(
                    f"expected {self.config.global_feature_channels} global features, "
                    f"got {batch.global_features.shape[-1]}"
                )
            representation = torch.cat([representation, batch.global_features], dim=-1)
        return self.readout(representation)

