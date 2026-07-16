"""Load portable image releases and classify in-memory images or snapshots."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .device import resolve_device
from .image import (
    ImageExample,
    ImageNormalizationConfig,
    LabeledImageDataset,
    collate_image_batch,
)
from .image_snapshot import ImageSnapshot
from .image_training import IMAGE_MODEL_RELEASE_SCHEMA
from .models.cnn import CutoutCNNClassifier, CutoutCNNConfig
from .snapshot import sha256_file


def load_image_release(
    release_dir: str | Path, device: str | torch.device = "auto"
) -> tuple[CutoutCNNClassifier, ImageNormalizationConfig, dict[str, Any], torch.device]:
    release_dir = Path(release_dir)
    device_info = resolve_device(device)
    checkpoint_path = release_dir / "model.pt"
    checksums = __import__("json").loads((release_dir / "checksums.json").read_text())
    if sha256_file(checkpoint_path) != checksums["model.pt"]:
        raise ValueError("image checkpoint checksum mismatch")
    checkpoint = torch.load(
        checkpoint_path, map_location=device_info.resolved, weights_only=False
    )
    if checkpoint.get("schema_version") != IMAGE_MODEL_RELEASE_SCHEMA:
        raise ValueError(f"unsupported image release: {checkpoint.get('schema_version')}")
    model = CutoutCNNClassifier(CutoutCNNConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device_info.resolved).eval()
    normalization = ImageNormalizationConfig(**checkpoint["normalization_config"])
    return model, normalization, checkpoint, device_info.resolved


def predict_images(
    release_dir: str | Path,
    examples: Sequence[ImageExample],
    *,
    batch_size: int = 128,
    device: str | torch.device = "auto",
) -> list[dict[str, Any]]:
    model, normalization, checkpoint, resolved = load_image_release(release_dir, device)
    dataset = LabeledImageDataset(
        examples,
        range(len(examples)),
        split="inference",
        normalization=normalization,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_image_batch,
        pin_memory=resolved.type == "cuda",
    )
    class_names = tuple(checkpoint["classes"])
    records = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(resolved, non_blocking=resolved.type == "cuda")
            probabilities = torch.softmax(model(batch.images), dim=-1).cpu().numpy()
            for index, object_id in enumerate(batch.object_ids):
                prediction = int(np.argmax(probabilities[index]))
                records.append(
                    {
                        "object_id": object_id,
                        "predicted_class": class_names[prediction],
                        **{
                            f"probability_{name}": float(probabilities[index, class_index])
                            for class_index, name in enumerate(class_names)
                        },
                    }
                )
    return records


def predict_image_snapshot(
    release_dir: str | Path,
    snapshot_path: str | Path,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    return predict_images(release_dir, list(ImageSnapshot(snapshot_path)), **kwargs)
