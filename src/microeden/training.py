"""Reproducible training and model-release creation."""

from __future__ import annotations

import copy
import json
import platform
import random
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

from .augmentation import AugmentationConfig
from .contracts import CLASS_NAMES, LightCurveExample, PreprocessingConfig
from .data import IrregularLightCurveDataset, collate_irregular_batch
from .evaluation import (
    batch_prediction_records,
    classification_metrics,
    prediction_slice_metrics,
    write_prediction_csv,
)
from .models import create_model
from .preprocessing import IrregularSequencePreprocessor
from .snapshot import DatasetSnapshot, sha256_file

MODEL_RELEASE_SCHEMA = "microeden.model-release.v1"


@dataclass(frozen=True)
class TrainingConfig:
    model_type: str = "gru"
    model: Mapping[str, Any] = field(default_factory=dict)
    preprocessing: Mapping[str, Any] = field(default_factory=dict)
    augmentation: Mapping[str, Any] = field(default_factory=dict)
    seed: int = 20260715
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    train_fraction: float = 0.7
    validation_fraction: float = 0.15
    num_workers: int = 0
    device: str = "auto"


def load_training_config(path: str | Path) -> TrainingConfig:
    return TrainingConfig(**json.loads(Path(path).read_text()))


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def stratified_split_indices(
    examples: Sequence[LightCurveExample],
    *,
    train_fraction: float,
    validation_fraction: float,
    seed: int,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, list[int]]:
    class_names = tuple(class_names)
    if train_fraction <= 0 or validation_fraction <= 0:
        raise ValueError("train and validation fractions must be positive")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train + validation fractions must be below one")
    grouped: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        if example.label is None:
            raise ValueError(f"unlabelled training example: {example.object_id}")
        group_id = str(example.metadata.get("group_id", example.object_id))
        grouped.setdefault(group_id, []).append(index)
    by_label: dict[int, list[tuple[str, list[int]]]] = {
        index: [] for index in range(len(class_names))
    }
    for group_id, indices in grouped.items():
        labels = {int(examples[index].label) for index in indices}
        if len(labels) != 1:
            raise ValueError(f"group has conflicting class labels: {group_id}")
        by_label[labels.pop()].append((group_id, indices))
    rng = np.random.default_rng(seed)
    result = {"train": [], "validation": [], "test": []}
    for label, groups in by_label.items():
        if len(groups) < 3:
            raise ValueError(f"class {class_names[label]} requires at least 3 groups")
        shuffled = [groups[index] for index in rng.permutation(len(groups))]
        validation_count = max(1, int(round(len(groups) * validation_fraction)))
        test_fraction = 1.0 - train_fraction - validation_fraction
        test_count = max(1, int(round(len(groups) * test_fraction)))
        if validation_count + test_count >= len(groups):
            validation_count = test_count = 1
        train_count = len(groups) - validation_count - test_count
        group_splits = {
            "train": shuffled[:train_count],
            "validation": shuffled[train_count : train_count + validation_count],
            "test": shuffled[train_count + validation_count :],
        }
        for split, selected_groups in group_splits.items():
            for _, indices in selected_groups:
                result[split].extend(indices)
    for values in result.values():
        values.sort(key=lambda index: examples[index].object_id)
    return result


def _loader(
    examples: Sequence[LightCurveExample],
    indices: Sequence[int],
    preprocessor: IrregularSequencePreprocessor,
    split: str,
    config: TrainingConfig,
) -> tuple[IrregularLightCurveDataset, DataLoader]:
    selected = [examples[index] for index in indices]
    augmentation = AugmentationConfig(**dict(config.augmentation))
    dataset = IrregularLightCurveDataset(
        selected,
        preprocessor,
        split=split,
        augmentation=augmentation,
        seed=config.seed,
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=split == "train",
        num_workers=config.num_workers,
        collate_fn=collate_irregular_batch,
        generator=generator,
    )
    return dataset, loader


def _class_weights(
    examples: Sequence[LightCurveExample], indices: Sequence[int], num_classes: int
) -> torch.Tensor:
    group_labels: dict[str, int] = {}
    for index in indices:
        example = examples[index]
        group_id = str(example.metadata.get("group_id", example.object_id))
        label = int(example.label)
        previous = group_labels.setdefault(group_id, label)
        if previous != label:
            raise ValueError(f"group has conflicting class labels: {group_id}")
    counts = Counter(group_labels.values())
    total = sum(counts.values())
    return torch.as_tensor(
        [total / (num_classes * counts[index]) for index in range(num_classes)],
        dtype=torch.float32,
    )


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: Sequence[str] = CLASS_NAMES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    labels: list[int] = []
    probabilities: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch)
            probabilities.extend(torch.softmax(logits, dim=-1).cpu().numpy())
            labels.extend(batch.labels.cpu().tolist())
            records.extend(batch_prediction_records(batch, logits, class_names))
    return classification_metrics(labels, np.asarray(probabilities), class_names), records


def _write_split_manifest(
    path: Path,
    examples: Sequence[LightCurveExample],
    splits: Mapping[str, Sequence[int]],
    class_names: Sequence[str] = CLASS_NAMES,
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for split, indices in splits.items():
            for index in indices:
                example = examples[index]
                record = {
                    "split": split,
                    "object_id": example.object_id,
                    "label": int(example.label),
                    "class_name": class_names[int(example.label)],
                    "group_id": str(example.metadata.get("group_id", example.object_id)),
                }
                handle.write(json.dumps(record, sort_keys=True) + "\n")


def train_release(
    snapshot_path: str | Path,
    output_dir: str | Path,
    config: TrainingConfig,
) -> Path:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"model release directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    set_reproducible_seed(config.seed)
    snapshot = DatasetSnapshot(snapshot_path, verify_checksums=True)
    class_names = tuple(snapshot.descriptor["classes"])
    examples = list(snapshot)
    splits = stratified_split_indices(
        examples,
        train_fraction=config.train_fraction,
        validation_fraction=config.validation_fraction,
        seed=config.seed,
        class_names=class_names,
    )
    split_path = output_dir / "split_manifest.jsonl"
    _write_split_manifest(split_path, examples, splits, class_names)

    preprocessing_config = PreprocessingConfig(**dict(config.preprocessing))
    preprocessor = IrregularSequencePreprocessor(preprocessing_config)
    train_dataset, train_loader = _loader(
        examples, splits["train"], preprocessor, "train", config
    )
    _, validation_loader = _loader(
        examples, splits["validation"], preprocessor, "validation", config
    )
    _, test_loader = _loader(examples, splits["test"], preprocessor, "test", config)

    device = torch.device(
        "cuda" if config.device == "auto" and torch.cuda.is_available() else
        "cpu" if config.device == "auto" else config.device
    )
    model_config = dict(config.model)
    configured_classes = int(model_config.setdefault("num_classes", len(class_names)))
    if configured_classes != len(class_names):
        raise ValueError(
            f"model has {configured_classes} outputs but dataset has {len(class_names)} classes"
        )
    model = create_model(config.model_type, model_config).to(device)
    class_weights = _class_weights(examples, splits["train"], len(class_names))
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), reduction="none")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    history = []
    best_score = -float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    for epoch in range(1, config.epochs + 1):
        train_dataset.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        count = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            per_view_loss = criterion(logits, batch.labels)
            training_weights = torch.as_tensor(
                [float(item.get("parent_training_weight", 1.0)) for item in batch.metadata],
                dtype=per_view_loss.dtype,
                device=device,
            )
            loss = torch.sum(per_view_loss * training_weights) / torch.sum(training_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch.labels)
            count += len(batch.labels)
        validation_metrics, _ = evaluate_model(
            model, validation_loader, device, class_names
        )
        result = {
            "epoch": epoch,
            "train_loss": loss_sum / max(count, 1),
            "validation": validation_metrics,
        }
        history.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
        score = validation_metrics["balanced_accuracy"]
        if score is not None and score > best_score:
            best_score = float(score)
            best_epoch = epoch
            best_state = copy.deepcopy(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("training did not produce a valid validation score")
    model.load_state_dict(best_state)
    model.to(device)
    validation_metrics, validation_records = evaluate_model(
        model, validation_loader, device, class_names
    )
    test_metrics, test_records = evaluate_model(model, test_loader, device, class_names)
    write_prediction_csv(validation_records, output_dir / "validation_predictions.csv")
    write_prediction_csv(test_records, output_dir / "test_predictions.csv")

    checkpoint_path = output_dir / "model.pt"
    torch.save(
        {
            "schema_version": MODEL_RELEASE_SCHEMA,
            "model_type": config.model_type,
            "model_config": model_config,
            "preprocessing_config": asdict(preprocessing_config),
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
            class_names[index]: float(value) for index, value in enumerate(class_weights)
        },
        "split_class_counts": {
            split: dict(
                Counter(class_names[int(examples[index].label)] for index in indices)
            )
            for split, indices in splits.items()
        },
        "split_parent_counts": {
            split: len(
                {
                    str(examples[index].metadata.get("group_id", examples[index].object_id))
                    for index in indices
                }
            )
            for split, indices in splits.items()
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "test_slices": prediction_slice_metrics(test_records, class_names=class_names),
        "history": history,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "training_config.json").write_text(
        json.dumps(asdict(config), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    environment = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": str(device),
    }
    (output_dir / "environment.json").write_text(
        json.dumps(environment, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    release_files = [
        checkpoint_path,
        output_dir / "metrics.json",
        output_dir / "training_config.json",
        output_dir / "environment.json",
        split_path,
        output_dir / "validation_predictions.csv",
        output_dir / "test_predictions.csv",
    ]
    checksums = {path.name: sha256_file(path) for path in release_files}
    (output_dir / "checksums.json").write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    release = {
        "schema_version": MODEL_RELEASE_SCHEMA,
        "model_type": config.model_type,
        "snapshot": str(Path(snapshot_path).resolve()),
        "snapshot_manifest_sha256": snapshot.descriptor["manifest_sha256"],
        "classes": list(class_names),
        "checksums": "checksums.json",
    }
    release_path = output_dir / "release.json"
    release_path.write_text(json.dumps(release, indent=2, sort_keys=True) + "\n")
    return release_path
