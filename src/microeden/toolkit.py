"""High-level APIs that turn labelled observations into portable classifiers."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .contracts import LightCurveExample
from .device import resolve_device
from .image import ImageExample, canonical_image
from .image_inference import predict_images
from .image_snapshot import ImageSnapshotWriter
from .image_training import ImageTrainingConfig, train_image_release
from .inference import predict_light_curves
from .snapshot import DatasetSnapshotWriter
from .tasks import TaskSpec
from .training import TrainingConfig, train_release

LightCurveModel = Literal["gru", "neural_cde"]


@dataclass(frozen=True)
class LabeledLightCurve:
    object_id: str
    times: np.ndarray
    values: np.ndarray
    source_label: str
    errors: np.ndarray | None = None
    band_ids: np.ndarray | None = None
    window_end: float | None = None
    group_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LabeledImage:
    object_id: str
    pixels: np.ndarray
    source_label: str
    group_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ClassifierArtifact:
    modality: Literal["light_curve", "image"]
    model_type: str
    root: Path
    snapshot: Path
    release: Path
    task_name: str

    def load(self) -> TrainedClassifier:
        """Load the trained classifier represented by this artifact."""

        return load_classifier(self.root)


@dataclass(frozen=True)
class TrainedClassifier:
    root: Path
    modality: Literal["light_curve", "image"]
    model_type: str
    task: TaskSpec
    release_dir: Path

    @property
    def class_names(self) -> tuple[str, ...]:
        """Ordered class names corresponding to prediction probabilities."""

        return self.task.class_names

    def predict(
        self,
        examples: Sequence[LightCurveExample] | Sequence[ImageExample],
        *,
        batch_size: int = 128,
        device: str = "auto",
    ) -> list[dict[str, Any]]:
        if self.modality == "image":
            records = predict_images(
                self.release_dir,
                examples,  # type: ignore[arg-type]
                batch_size=batch_size,
                device=device,
            )
        else:
            records = predict_light_curves(
                self.release_dir,
                list(examples),
                batch_size=batch_size,
                device=device,
            )
        return self.task.add_probability_aggregates(records)


def load_classifier(root: str | Path) -> TrainedClassifier:
    root = Path(root)
    descriptor = json.loads((root / "classifier.json").read_text())
    if descriptor.get("schema_version") != "microeden.classifier.v1":
        raise ValueError(f"unsupported classifier: {descriptor.get('schema_version')}")
    release_path = root / descriptor["release"]
    return TrainedClassifier(
        root=root,
        modality=descriptor["modality"],
        model_type=descriptor["model_type"],
        task=TaskSpec.from_dict(descriptor["task"]),
        release_dir=release_path.parent,
    )


def _new_run_root(output_dir: str | Path) -> Path:
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"classifier output directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _encoded_label(task: TaskSpec, source_label: str, object_id: str) -> int:
    label = task.encode(source_label)
    if label is None:
        raise ValueError(
            f"{object_id}: source label {source_label!r} is not defined by task {task.name}"
        )
    return label


def default_light_curve_training_config(
    model_type: LightCurveModel,
    *,
    num_classes: int,
    device: str = "auto",
    seed: int = 20260715,
) -> TrainingConfig:
    device_info = resolve_device(device)
    if model_type == "gru":
        hidden = 128 if device_info.accelerator else 64
        batch_size = 256 if device_info.resolved.type == "cuda" else 64
        model = {
            "input_channels": 5,
            "hidden_channels": hidden,
            "num_layers": 1,
            "dropout": 0.2,
            "num_classes": num_classes,
            "global_feature_channels": 9,
            "use_global_features": True,
        }
    elif model_type == "neural_cde":
        hidden = 64 if device_info.accelerator else 32
        batch_size = 32 if device_info.resolved.type == "cuda" else 8
        model = {
            "input_channels": 5,
            "hidden_channels": hidden,
            "vector_field_hidden_channels": hidden,
            "num_classes": num_classes,
            "global_feature_channels": 9,
            "use_global_features": True,
            "interpolation": "linear",
            "solver": "rk4",
            "step_size": 1.0,
            "adjoint": False,
            "dropout": 0.2,
        }
    else:
        raise ValueError(f"unsupported light-curve model: {model_type}")
    return TrainingConfig(
        model_type=model_type,
        model=model,
        preprocessing={
            "window_days": 700.0,
            "minimum_observations": 8,
            "normalization": "median_mad",
            "large_gap_days": 100.0,
            "include_cadence_features": True,
            "include_area_features": False,
            "include_periodicity_features": False,
        },
        augmentation={"enabled": True, "minimum_observations": 8},
        seed=seed,
        epochs=50,
        batch_size=batch_size,
        patience=8,
        device=device,
    )


def default_image_training_config(
    *,
    num_classes: int,
    input_channels: int,
    device: str = "auto",
    seed: int = 20260715,
    augment_classes: tuple[str, ...] | None = None,
) -> ImageTrainingConfig:
    device_info = resolve_device(device)
    return ImageTrainingConfig(
        model={
            "input_channels": input_channels,
            "base_channels": 32,
            "num_classes": num_classes,
            "dropout": 0.2,
        },
        normalization={"clip_sigma": 12.0, "epsilon": 1e-6, "per_channel": True},
        augment_classes=augment_classes,
        seed=seed,
        batch_size=256 if device_info.resolved.type == "cuda" else 128,
        device=device,
        mixed_precision=True,
    )


def fit_light_curve_classifier(
    curves: Sequence[LabeledLightCurve],
    task: TaskSpec,
    output_dir: str | Path,
    *,
    model: LightCurveModel = "gru",
    config: TrainingConfig | None = None,
) -> ClassifierArtifact:
    if not curves:
        raise ValueError("at least one labelled light curve is required")
    root = _new_run_root(output_dir)
    snapshot_root = root / "dataset"
    writer = DatasetSnapshotWriter(
        snapshot_root,
        class_names=task.class_names,
        source={"kind": "in_memory_labelled_light_curves", "task": task.as_dict()},
    )
    for curve in curves:
        label = _encoded_label(task, curve.source_label, curve.object_id)
        metadata = dict(curve.metadata)
        metadata["group_id"] = curve.group_id or metadata.get("group_id", curve.object_id)
        writer.add(
            LightCurveExample(
                object_id=curve.object_id,
                times=np.asarray(curve.times),
                values=np.asarray(curve.values),
                errors=None if curve.errors is None else np.asarray(curve.errors),
                band_ids=None if curve.band_ids is None else np.asarray(curve.band_ids),
                label=label,
                window_end=curve.window_end,
                metadata=metadata,
            ),
            source_label=curve.source_label,
        )
    dataset_path = writer.finalize()
    training_config = config or default_light_curve_training_config(
        model, num_classes=len(task.groups)
    )
    if training_config.model_type != model:
        raise ValueError("training config model_type does not match requested model")
    release_path = train_release(snapshot_root, root / "model", training_config)
    artifact = ClassifierArtifact(
        modality="light_curve",
        model_type=model,
        root=root,
        snapshot=dataset_path,
        release=release_path,
        task_name=task.name,
    )
    _write_run_descriptor(artifact, task, training_config)
    return artifact


def fit_image_classifier(
    images: Sequence[LabeledImage],
    task: TaskSpec,
    output_dir: str | Path,
    *,
    config: ImageTrainingConfig | None = None,
) -> ClassifierArtifact:
    if not images:
        raise ValueError("at least one labelled image is required")
    root = _new_run_root(output_dir)
    input_channels = int(canonical_image(images[0].pixels).shape[0])
    snapshot_root = root / "dataset"
    writer = ImageSnapshotWriter(
        snapshot_root,
        class_names=task.class_names,
        source={"kind": "in_memory_labelled_images", "task": task.as_dict()},
    )
    for image in images:
        label = _encoded_label(task, image.source_label, image.object_id)
        metadata = dict(image.metadata)
        metadata["group_id"] = image.group_id or metadata.get("group_id", image.object_id)
        writer.add(
            ImageExample(
                object_id=image.object_id,
                pixels=np.asarray(image.pixels),
                label=label,
                metadata=metadata,
            ),
            source_label=image.source_label,
        )
    dataset_path = writer.finalize()
    training_config = config or default_image_training_config(
        num_classes=len(task.groups), input_channels=input_channels
    )
    release_path = train_image_release(snapshot_root, root / "model", training_config)
    artifact = ClassifierArtifact(
        modality="image",
        model_type="cutout_cnn",
        root=root,
        snapshot=dataset_path,
        release=release_path,
        task_name=task.name,
    )
    _write_run_descriptor(artifact, task, training_config)
    return artifact


def _write_run_descriptor(
    artifact: ClassifierArtifact,
    task: TaskSpec,
    config: TrainingConfig | ImageTrainingConfig,
) -> None:
    (artifact.root / "classifier.json").write_text(
        json.dumps(
            {
                "schema_version": "microeden.classifier.v1",
                "modality": artifact.modality,
                "model_type": artifact.model_type,
                "task": task.as_dict(),
                "dataset": str(artifact.snapshot.relative_to(artifact.root)),
                "release": str(artifact.release.relative_to(artifact.root)),
                "training_config": asdict(config),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


@dataclass(frozen=True)
class MicroEdenToolkit:
    device: str = "auto"
    seed: int = 20260715

    def fit_light_curves(
        self,
        curves: Sequence[LabeledLightCurve],
        task: TaskSpec,
        output_dir: str | Path,
        *,
        model: LightCurveModel = "gru",
        config: TrainingConfig | None = None,
    ) -> ClassifierArtifact:
        chosen = config or default_light_curve_training_config(
            model,
            num_classes=len(task.groups),
            device=self.device,
            seed=self.seed,
        )
        return fit_light_curve_classifier(
            curves, task, output_dir, model=model, config=chosen
        )

    def fit_images(
        self,
        images: Sequence[LabeledImage],
        task: TaskSpec,
        output_dir: str | Path,
        *,
        config: ImageTrainingConfig | None = None,
        augment_classes: tuple[str, ...] | None = None,
    ) -> ClassifierArtifact:
        if not images:
            raise ValueError("at least one labelled image is required")
        channels = int(canonical_image(images[0].pixels).shape[0])
        chosen = config or default_image_training_config(
            num_classes=len(task.groups),
            input_channels=channels,
            device=self.device,
            seed=self.seed,
            augment_classes=augment_classes,
        )
        return fit_image_classifier(images, task, output_dir, config=chosen)
