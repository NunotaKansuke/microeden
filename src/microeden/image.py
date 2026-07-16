"""Image contracts, robust normalization, batching, and lossless augmentation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class ImageExample:
    object_id: str
    pixels: np.ndarray
    label: int | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        canonical_image(self.pixels)
        if self.label is not None and int(self.label) < 0:
            raise ValueError("label must be non-negative")


@dataclass(frozen=True)
class ImageNormalizationConfig:
    clip_sigma: float = 12.0
    epsilon: float = 1e-6
    per_channel: bool = True


def canonical_image(pixels: np.ndarray) -> np.ndarray:
    """Return float32 channels-first pixels without resizing or interpolation."""

    values = np.asarray(pixels, dtype=np.float32)
    if values.ndim == 2:
        values = values[None, :, :]
    elif values.ndim == 3:
        if values.shape[0] in {1, 2, 3, 4}:
            pass
        elif values.shape[-1] in {1, 2, 3, 4}:
            values = np.moveaxis(values, -1, 0)
        else:
            raise ValueError("cannot infer image channel axis")
    else:
        raise ValueError("image must have shape [H,W], [C,H,W], or [H,W,C]")
    if values.shape[1] < 2 or values.shape[2] < 2:
        raise ValueError("image spatial dimensions must be at least 2x2")
    if not np.isfinite(values).any():
        raise ValueError("image has no finite pixels")
    return np.ascontiguousarray(values)


def normalize_image(
    pixels: np.ndarray, config: ImageNormalizationConfig | None = None
) -> np.ndarray:
    """PRIME-compatible median/MAD normalization with conservative clipping."""

    config = config or ImageNormalizationConfig()
    values = canonical_image(pixels).astype(np.float64, copy=False)
    output = np.empty_like(values, dtype=np.float32)
    channel_groups = range(len(values)) if config.per_channel else (slice(None),)
    for group in channel_groups:
        channel = values[group]
        finite = channel[np.isfinite(channel)]
        center = float(np.median(finite))
        mad = float(np.median(np.abs(finite - center)))
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale < config.epsilon:
            scale = float(np.std(finite))
        if not np.isfinite(scale) or scale < config.epsilon:
            scale = 1.0
        clean = np.nan_to_num(channel, nan=center, posinf=center, neginf=center)
        output[group] = np.clip(
            (clean - center) / scale, -config.clip_sigma, config.clip_sigma
        )
    return np.ascontiguousarray(output)


def apply_d4_symmetry(image: np.ndarray, symmetry: int) -> np.ndarray:
    """Apply one of the eight lossless square symmetries to [C,H,W]."""

    if symmetry not in range(8):
        raise ValueError("symmetry must be in [0, 7]")
    if image.shape[-2] != image.shape[-1]:
        raise ValueError("D4 augmentation requires square images")
    transformed = np.rot90(image, symmetry % 4, axes=(-2, -1))
    if symmetry >= 4:
        transformed = np.flip(transformed, axis=-1)
    return np.ascontiguousarray(transformed)


@dataclass
class ImageBatch:
    images: torch.Tensor
    labels: torch.Tensor
    sample_weights: torch.Tensor
    object_ids: tuple[str, ...]
    metadata: tuple[dict, ...]

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> ImageBatch:
        return ImageBatch(
            images=self.images.to(device, non_blocking=non_blocking),
            labels=self.labels.to(device, non_blocking=non_blocking),
            sample_weights=self.sample_weights.to(device, non_blocking=non_blocking),
            object_ids=self.object_ids,
            metadata=self.metadata,
        )


class LabeledImageDataset(Dataset[tuple[torch.Tensor, int, float, str, dict]]):
    def __init__(
        self,
        examples: Sequence[ImageExample],
        indices: Sequence[int],
        *,
        split: str,
        normalization: ImageNormalizationConfig | None = None,
        augment_labels: set[int] | None = None,
        base_weights: Mapping[int, float] | None = None,
    ) -> None:
        if split not in {"train", "validation", "test", "inference"}:
            raise ValueError(f"unknown split: {split}")
        self.examples = examples
        self.normalization = normalization or ImageNormalizationConfig()
        self.items: list[tuple[int, int, float]] = []
        augment_labels = augment_labels or set()
        base_weights = base_weights or {}
        for raw_index in indices:
            index = int(raw_index)
            label = examples[index].label
            repeats = 8 if split == "train" and label in augment_labels else 1
            weight = float(base_weights.get(index, 1.0)) / repeats
            self.items.extend((index, symmetry, weight) for symmetry in range(repeats))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int, float, str, dict]:
        index, symmetry, weight = self.items[item]
        example = self.examples[index]
        image = normalize_image(example.pixels, self.normalization)
        if symmetry:
            image = apply_d4_symmetry(image, symmetry)
        label = -1 if example.label is None else int(example.label)
        return torch.from_numpy(image), label, weight, example.object_id, dict(example.metadata)


def collate_image_batch(
    items: Sequence[tuple[torch.Tensor, int, float, str, dict]],
) -> ImageBatch:
    if not items:
        raise ValueError("cannot collate an empty image batch")
    shapes = {tuple(item[0].shape) for item in items}
    if len(shapes) != 1:
        raise ValueError("all images in a batch must have the same shape")
    return ImageBatch(
        images=torch.stack([item[0] for item in items]),
        labels=torch.as_tensor([item[1] for item in items], dtype=torch.long),
        sample_weights=torch.as_tensor([item[2] for item in items], dtype=torch.float32),
        object_ids=tuple(item[3] for item in items),
        metadata=tuple(item[4] for item in items),
    )
