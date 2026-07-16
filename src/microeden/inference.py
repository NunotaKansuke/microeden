"""Load a microeden release and predict immutable light-curve snapshots."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .contracts import LightCurveExample, PreprocessingConfig
from .data import IrregularLightCurveDataset, collate_irregular_batch
from .device import resolve_device
from .evaluation import batch_prediction_records
from .models import create_model
from .preprocessing import IrregularSequencePreprocessor
from .snapshot import DatasetSnapshot, sha256_file
from .training import MODEL_RELEASE_SCHEMA


def load_release(release_dir: str | Path, device: str | torch.device = "auto"):
    release_dir = Path(release_dir)
    device_info = resolve_device(device)
    checkpoint_path = release_dir / "model.pt"
    checkpoint = torch.load(
        checkpoint_path, map_location=device_info.resolved, weights_only=False
    )
    if checkpoint.get("schema_version") != MODEL_RELEASE_SCHEMA:
        raise ValueError(f"unsupported model release: {checkpoint.get('schema_version')}")
    checksums = __import__("json").loads((release_dir / "checksums.json").read_text())
    if sha256_file(checkpoint_path) != checksums["model.pt"]:
        raise ValueError("model checkpoint checksum mismatch")
    model = create_model(checkpoint["model_type"], checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device_info.resolved).eval()
    preprocessor = IrregularSequencePreprocessor(
        PreprocessingConfig(**checkpoint["preprocessing_config"])
    )
    return model, preprocessor, checkpoint


def predict_snapshot(
    release_dir: str | Path,
    snapshot_path: str | Path,
    *,
    batch_size: int = 64,
    device: str | torch.device = "auto",
) -> list[dict[str, Any]]:
    examples = list(DatasetSnapshot(snapshot_path))
    return predict_light_curves(
        release_dir,
        examples,
        batch_size=batch_size,
        device=device,
    )


def predict_light_curves(
    release_dir: str | Path,
    examples: Sequence[LightCurveExample],
    *,
    batch_size: int = 64,
    device: str | torch.device = "auto",
) -> list[dict[str, Any]]:
    model, preprocessor, checkpoint = load_release(release_dir, device)
    resolved_device = next(model.parameters()).device
    pin_memory = resolved_device.type == "cuda"
    class_names = tuple(checkpoint["classes"])
    dataset = IrregularLightCurveDataset(examples, preprocessor, split="inference")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_irregular_batch,
        pin_memory=pin_memory,
    )
    records = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(resolved_device, non_blocking=pin_memory)
            records.extend(batch_prediction_records(batch, model(batch), class_names))
    return records
