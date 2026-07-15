"""Model construction from serializable configuration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

from .cadence import CadenceMLPClassifier, CadenceMLPConfig
from .cde import CDEConfig, NeuralCDEClassifier
from .gru import GRUConfig, IrregularGRUClassifier


def create_model(model_type: str, config: Mapping[str, Any]) -> nn.Module:
    if model_type == "gru":
        return IrregularGRUClassifier(GRUConfig(**dict(config)))
    if model_type == "neural_cde":
        return NeuralCDEClassifier(CDEConfig(**dict(config)))
    if model_type == "cadence_mlp":
        return CadenceMLPClassifier(CadenceMLPConfig(**dict(config)))
    raise ValueError(f"unknown model type: {model_type}")

