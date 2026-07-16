"""Small robust CNN derived from the operational PRIME cutout classifier."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class CutoutCNNConfig:
    input_channels: int = 1
    base_channels: int = 32
    num_classes: int = 2
    dropout: float = 0.2


class CutoutCNNClassifier(nn.Module):
    def __init__(self, config: CutoutCNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or CutoutCNNConfig()
        width = self.config.base_channels
        self.features = nn.Sequential(
            nn.Conv2d(self.config.input_channels, width, kernel_size=3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(self.config.dropout),
            nn.Linear(width * 2, self.config.num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != self.config.input_channels:
            raise ValueError(
                f"expected [batch,{self.config.input_channels},height,width] images"
            )
        return self.classifier(self.features(images))


def convert_prime_binary_state_dict(
    state_dict: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert the operational one-logit PRIME CNN to equivalent two logits.

    The output order is ``non_garbage_image, garbage_image``. Softmax of the
    first output is exactly sigmoid of the legacy logit.
    """

    converted = {name: value.detach().clone() for name, value in state_dict.items()}
    weight_name = "classifier.2.weight"
    bias_name = "classifier.2.bias"
    if weight_name not in converted or bias_name not in converted:
        raise ValueError("checkpoint does not contain the PRIME CNN classifier")
    weight = converted[weight_name]
    bias = converted[bias_name]
    if weight.ndim != 2 or weight.shape[0] != 1 or bias.shape != (1,):
        raise ValueError("PRIME CNN checkpoint is not a one-logit binary classifier")
    converted[weight_name] = torch.cat([weight, torch.zeros_like(weight)], dim=0)
    converted[bias_name] = torch.cat([bias, torch.zeros_like(bias)], dim=0)
    return converted
