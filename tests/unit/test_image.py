from __future__ import annotations

import numpy as np
import pytest
import torch

from microeden.image import (
    ImageExample,
    apply_d4_symmetry,
    canonical_image,
    normalize_image,
)
from microeden.models.cnn import (
    CutoutCNNClassifier,
    CutoutCNNConfig,
    convert_prime_binary_state_dict,
)


def test_grayscale_and_channels_last_images_become_channels_first():
    assert canonical_image(np.ones((19, 19))).shape == (1, 19, 19)
    assert canonical_image(np.ones((19, 19, 3))).shape == (3, 19, 19)


def test_normalization_is_finite_robust_and_clipped():
    pixels = np.arange(25, dtype=float).reshape(5, 5)
    pixels[0, 0] = np.nan
    pixels[-1, -1] = 1e20

    normalized = normalize_image(pixels)

    assert normalized.shape == (1, 5, 5)
    assert np.isfinite(normalized).all()
    assert np.max(np.abs(normalized)) <= 12.0


def test_d4_augmentation_is_lossless_and_requires_square_images():
    image = np.arange(16).reshape(1, 4, 4)

    variants = [apply_d4_symmetry(image, index) for index in range(8)]

    assert all(np.array_equal(np.sort(item.ravel()), np.arange(16)) for item in variants)
    with pytest.raises(ValueError, match="square"):
        apply_d4_symmetry(np.ones((1, 3, 4)), 1)


def test_generic_cnn_emits_task_defined_logits():
    model = CutoutCNNClassifier(CutoutCNNConfig(input_channels=2, num_classes=4))

    logits = model(torch.randn(3, 2, 19, 19))

    assert logits.shape == (3, 4)


def test_image_example_rejects_empty_pixels():
    with pytest.raises(ValueError, match="finite"):
        ImageExample("bad", np.full((5, 5), np.nan), label=0)


def test_prime_binary_head_converts_to_equivalent_two_class_softmax():
    legacy = CutoutCNNClassifier(CutoutCNNConfig(num_classes=1)).eval()
    generic = CutoutCNNClassifier(CutoutCNNConfig(num_classes=2)).eval()
    generic.load_state_dict(convert_prime_binary_state_dict(legacy.state_dict()))
    images = torch.randn(4, 1, 19, 19)

    with torch.no_grad():
        legacy_probability = torch.sigmoid(legacy(images).squeeze(1))
        generic_probability = torch.softmax(generic(images), dim=-1)[:, 0]

    torch.testing.assert_close(generic_probability, legacy_probability)
