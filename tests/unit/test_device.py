from __future__ import annotations

import pytest
import torch

from microeden.device import resolve_device


def test_auto_device_returns_an_available_backend():
    info = resolve_device("auto")

    assert info.resolved.type in {"cpu", "cuda", "mps"}
    assert info.pin_memory == (info.resolved.type == "cuda")
    assert info.mixed_precision == (info.resolved.type == "cuda")


def test_unavailable_explicit_cuda_fails_clearly():
    if torch.cuda.is_available():
        pytest.skip("CUDA is available on this test host")

    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")
