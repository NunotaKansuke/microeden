"""Portable CPU, CUDA, and Apple MPS device selection."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeviceInfo:
    requested: str
    resolved: torch.device
    accelerator: bool
    pin_memory: bool
    mixed_precision: bool
    name: str


def resolve_device(requested: str | torch.device = "auto") -> DeviceInfo:
    """Resolve an explicit device or choose CUDA, MPS, then CPU."""

    requested_name = str(requested)
    if requested_name == "auto":
        if torch.cuda.is_available():
            resolved = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            resolved = torch.device("mps")
        else:
            resolved = torch.device("cpu")
    else:
        resolved = torch.device(requested_name)
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if resolved.type == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS was requested but is not available")

    if resolved.type == "cuda":
        name = torch.cuda.get_device_name(resolved)
    elif resolved.type == "mps":
        name = "Apple Metal Performance Shaders"
    else:
        name = "CPU"
    return DeviceInfo(
        requested=requested_name,
        resolved=resolved,
        accelerator=resolved.type in {"cuda", "mps"},
        pin_memory=resolved.type == "cuda",
        mixed_precision=resolved.type == "cuda",
        name=name,
    )
