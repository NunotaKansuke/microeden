"""Generic group-safe CNN training and portable image model releases."""

from __future__ import annotations

import copy
import csv
import json
import platform
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .device import resolve_device
from .evaluation import classification_metrics
from .image import (
    ImageExample,
    ImageNormalizationConfig,
    LabeledImageDataset,
    collate_image_batch,
)
from .image_snapshot import ImageSnapshot
from .models.cnn import CutoutCNNClassifier, CutoutCNNConfig
from .snapshot import sha256_file
from .splitting import stratified_group_split_indices
from .training import set_reproducible_seed

IMAGE_MODEL_RELEASE_SCHEMA = "microeden.image-model-release.v1"


def _cuda_grad_scaler(*, enabled: bool):
    """Build a scaler across the supported PyTorch 2.2+ AMP APIs."""
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # PyTorch 2.2 compatibility
        return torch.cuda.amp.GradScaler(enabled=enabled)


@dataclass(frozen=True)
class ImageTrainingConfig:
    model: Mapping[str, Any] = field(default_factory=dict)
    normalization: Mapping[str, Any] = field(default_factory=dict)
    augment_classes: tuple[str, ...] | None = None
    seed: int = 20260715
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6
    train_fraction: float = 0.7
    validation_fraction: float = 0.15
    num_workers: int = 0
    device: str = "auto"
    mixed_precision: bool = True


def load_image_training_config(path: str | Path) -> ImageTrainingConfig:
    return ImageTrainingConfig(**json.loads(Path(path).read_text()))


def _group_ids(examples: Sequence[ImageExample]) -> list[str]:
    return [str(example.metadata.get("group_id", example.object_id)) for example in examples]


def _base_training_weights(
    examples: Sequence[ImageExample], indices: Sequence[int]
) -> dict[int, float]:
    group_counts = Counter(_group_ids(examples)[index] for index in indices)
    return {
        int(index): 1.0 / group_counts[_group_ids(examples)[index]] for index in indices
    }


def _class_weights(
    examples: Sequence[ImageExample], indices: Sequence[int], num_classes: int
) -> torch.Tensor:
    group_label: dict[str, int] = {}
    groups = _group_ids(examples)
    for index in indices:
        label = int(examples[index].label)
        previous = group_label.setdefault(groups[index], label)
        if previous != label:
            raise ValueError(f"group has conflicting image labels: {groups[index]}")
    counts = Counter(group_label.values())
    total = sum(counts.values())
    return torch.as_tensor(
        [total / (num_classes * counts[index]) for index in range(num_classes)],
        dtype=torch.float32,
    )


def _loader(
    examples: Sequence[ImageExample],
    indices: Sequence[int],
    *,
    split: str,
    normalization: ImageNormalizationConfig,
    augment_labels: set[int],
    config: ImageTrainingConfig,
    pin_memory: bool,
) -> tuple[LabeledImageDataset, DataLoader]:
    dataset = LabeledImageDataset(
        examples,
        indices,
        split=split,
        normalization=normalization,
        augment_labels=augment_labels,
        base_weights=_base_training_weights(examples, indices),
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=split == "train",
        num_workers=config.num_workers,
        collate_fn=collate_image_batch,
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(config.seed),
        persistent_workers=config.num_workers > 0,
    )
    return dataset, loader


def evaluate_image_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: Sequence[str],
    *,
    non_blocking: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    labels: list[int] = []
    probabilities: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=non_blocking)
            batch_probabilities = torch.softmax(model(batch.images), dim=-1).cpu().numpy()
            labels.extend(batch.labels.cpu().tolist())
            probabilities.extend(batch_probabilities)
            for index, object_id in enumerate(batch.object_ids):
                prediction = int(np.argmax(batch_probabilities[index]))
                records.append(
                    {
                        "object_id": object_id,
                        "true_class": class_names[int(batch.labels[index])],
                        "predicted_class": class_names[prediction],
                        **{
                            f"probability_{name}": float(batch_probabilities[index, class_index])
                            for class_index, name in enumerate(class_names)
                        },
                    }
                )
    return classification_metrics(labels, np.asarray(probabilities), class_names), records


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def train_image_release(
    snapshot_path: str | Path,
    output_dir: str | Path,
    config: ImageTrainingConfig | None = None,
) -> Path:
    config = config or ImageTrainingConfig()
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"image release directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    set_reproducible_seed(config.seed)
    snapshot = ImageSnapshot(snapshot_path, verify_checksums=True)
    examples = list(snapshot)
    class_names = tuple(snapshot.descriptor["classes"])
    labels = [int(example.label) for example in examples]
    groups = _group_ids(examples)
    splits = stratified_group_split_indices(
        labels,
        groups,
        class_names=class_names,
        train_fraction=config.train_fraction,
        validation_fraction=config.validation_fraction,
        seed=config.seed,
    )
    split_path = output_dir / "split_manifest.jsonl"
    with split_path.open("w", encoding="utf-8") as handle:
        for split, indices in splits.items():
            for index in indices:
                handle.write(
                    json.dumps(
                        {
                            "split": split,
                            "object_id": examples[index].object_id,
                            "class_name": class_names[labels[index]],
                            "group_id": groups[index],
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )

    device_info = resolve_device(config.device)
    device = device_info.resolved
    normalization = ImageNormalizationConfig(**dict(config.normalization))
    if config.augment_classes is None:
        augment_labels = set(range(len(class_names)))
    else:
        unknown = set(config.augment_classes) - set(class_names)
        if unknown:
            raise ValueError(f"unknown augmentation classes: {sorted(unknown)}")
        augment_labels = {class_names.index(name) for name in config.augment_classes}
    train_dataset, train_loader = _loader(
        examples,
        splits["train"],
        split="train",
        normalization=normalization,
        augment_labels=augment_labels,
        config=config,
        pin_memory=device_info.pin_memory,
    )
    _, validation_loader = _loader(
        examples,
        splits["validation"],
        split="validation",
        normalization=normalization,
        augment_labels=set(),
        config=config,
        pin_memory=device_info.pin_memory,
    )
    _, test_loader = _loader(
        examples,
        splits["test"],
        split="test",
        normalization=normalization,
        augment_labels=set(),
        config=config,
        pin_memory=device_info.pin_memory,
    )

    model_config = dict(config.model)
    model_config.setdefault("input_channels", int(snapshot.descriptor["image_shape"][0]))
    configured_classes = int(model_config.setdefault("num_classes", len(class_names)))
    if configured_classes != len(class_names):
        raise ValueError("CNN output count does not match image task classes")
    model = CutoutCNNClassifier(CutoutCNNConfig(**model_config)).to(device)
    class_weights = _class_weights(examples, splits["train"], len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    amp_enabled = bool(config.mixed_precision and device_info.mixed_precision)
    scaler = _cuda_grad_scaler(enabled=amp_enabled)

    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum = 0.0
        count = 0
        for batch in train_loader:
            batch = batch.to(device, non_blocking=device_info.pin_memory)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(batch.images)
                per_item_loss = criterion(logits, batch.labels)
                loss = torch.sum(per_item_loss * batch.sample_weights) / torch.sum(
                    batch.sample_weights
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * len(batch.labels)
            count += len(batch.labels)
        validation, _ = evaluate_image_model(
            model,
            validation_loader,
            device,
            class_names,
            non_blocking=device_info.pin_memory,
        )
        result = {
            "epoch": epoch,
            "train_loss": loss_sum / max(count, 1),
            "validation": validation,
        }
        history.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
        score = validation["balanced_accuracy"]
        if score is not None and score > best_score:
            best_score = float(score)
            best_epoch = epoch
            best_state = copy.deepcopy(
                {name: value.detach().cpu() for name, value in model.state_dict().items()}
            )
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("image training produced no validation score")
    model.load_state_dict(best_state)
    model.to(device)
    validation, validation_records = evaluate_image_model(
        model, validation_loader, device, class_names, non_blocking=device_info.pin_memory
    )
    test, test_records = evaluate_image_model(
        model, test_loader, device, class_names, non_blocking=device_info.pin_memory
    )
    _write_csv(output_dir / "validation_predictions.csv", validation_records)
    _write_csv(output_dir / "test_predictions.csv", test_records)

    checkpoint_path = output_dir / "model.pt"
    torch.save(
        {
            "schema_version": IMAGE_MODEL_RELEASE_SCHEMA,
            "model_type": "cutout_cnn",
            "model_config": model_config,
            "normalization_config": asdict(normalization),
            "classes": class_names,
            "state_dict": best_state,
            "created_at_unix": time.time(),
        },
        checkpoint_path,
    )
    metrics = {
        "best_epoch": best_epoch,
        "best_validation_balanced_accuracy": best_score,
        "class_weights": {
            name: float(class_weights[index].cpu()) for index, name in enumerate(class_names)
        },
        "train_examples_after_augmentation": len(train_dataset),
        "split_counts": {name: len(indices) for name, indices in splits.items()},
        "validation": validation,
        "test": test,
        "history": history,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    )
    (output_dir / "training_config.json").write_text(
        json.dumps(asdict(config), indent=2, sort_keys=True) + "\n"
    )
    (output_dir / "environment.json").write_text(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch.__version__,
                "device": str(device),
                "device_name": device_info.name,
                "mixed_precision": amp_enabled,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    release_files = (
        checkpoint_path,
        output_dir / "metrics.json",
        output_dir / "training_config.json",
        output_dir / "environment.json",
        split_path,
        output_dir / "validation_predictions.csv",
        output_dir / "test_predictions.csv",
    )
    (output_dir / "checksums.json").write_text(
        json.dumps(
            {path.name: sha256_file(path) for path in release_files},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    release_path = output_dir / "release.json"
    release_path.write_text(
        json.dumps(
            {
                "schema_version": IMAGE_MODEL_RELEASE_SCHEMA,
                "model_type": "cutout_cnn",
                "snapshot": str(Path(snapshot_path).resolve()),
                "snapshot_manifest_sha256": snapshot.descriptor["manifest_sha256"],
                "classes": list(class_names),
                "checksums": "checksums.json",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return release_path
