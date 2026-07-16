"""Configurable mappings between source labels and classification groups."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ClassificationGroup:
    name: str
    source_labels: tuple[str, ...]


@dataclass(frozen=True)
class TaskSpec:
    """A serializable output taxonomy independent of any telescope adapter."""

    name: str
    groups: tuple[ClassificationGroup, ...]
    probability_aggregates: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = self.class_names
        if len(set(names)) != len(names):
            raise ValueError("classification group names must be unique")
        labels = [label for group in self.groups for label in group.source_labels]
        if len(set(labels)) != len(labels):
            raise ValueError("a source label may belong to only one group")
        for aggregate, members in self.probability_aggregates.items():
            if aggregate in names:
                raise ValueError(f"aggregate {aggregate} conflicts with a task class")
            unknown = set(members) - set(names)
            if unknown:
                raise ValueError(f"aggregate {aggregate} has unknown classes: {sorted(unknown)}")

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(group.name for group in self.groups)

    def encode(self, source_label: str) -> int | None:
        for index, group in enumerate(self.groups):
            if source_label in group.source_labels:
                return index
        return None

    def aggregate_probabilities(
        self, probabilities: np.ndarray
    ) -> dict[str, np.ndarray]:
        values = np.asarray(probabilities)
        if values.shape[-1] != len(self.groups):
            raise ValueError(
                f"probabilities must end with {len(self.groups)} task classes"
            )
        class_indices = {name: index for index, name in enumerate(self.class_names)}
        return {
            aggregate: np.sum(
                values[..., [class_indices[name] for name in members]], axis=-1
            )
            for aggregate, members in self.probability_aggregates.items()
        }

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def add_probability_aggregates(
        self, records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        for record in records:
            probabilities = np.asarray(
                [float(record[f"probability_{name}"]) for name in self.class_names]
            )
            for name, value in self.aggregate_probabilities(probabilities).items():
                record[f"probability_{name}"] = float(value)
        return records

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> TaskSpec:
        return cls(
            name=str(value["name"]),
            groups=tuple(
                ClassificationGroup(
                    name=str(group["name"]),
                    source_labels=tuple(str(label) for label in group["source_labels"]),
                )
                for group in value["groups"]
            ),
            probability_aggregates={
                str(name): tuple(str(member) for member in members)
                for name, members in value.get("probability_aggregates", {}).items()
            },
        )


def load_task_spec(path: str | Path) -> TaskSpec:
    return TaskSpec.from_dict(json.loads(Path(path).read_text()))


PRIME_OBJECT_TASK = TaskSpec(
    name="prime_pre_2026_07_object_v1",
    groups=(
        ClassificationGroup("microlensing", ("m", "mm")),
        ClassificationGroup("variable_star", ("v",)),
        ClassificationGroup("garbage_other", ("g",)),
    ),
)

PRIME_JOINT_PHASE_TASK = TaskSpec(
    name="prime_pre_2026_07_joint_phase_v1",
    groups=(
        ClassificationGroup("microlensing_rising", ("microlensing_rising",)),
        ClassificationGroup("microlensing_post_peak", ("microlensing_post_peak",)),
        ClassificationGroup("variable_star", ("variable_star",)),
        ClassificationGroup("garbage_other", ("garbage_other",)),
    ),
    probability_aggregates={
        "microlensing": ("microlensing_rising", "microlensing_post_peak")
    },
)

PRIME_CUTOUT_QUALITY_TASK = TaskSpec(
    name="prime_cutout_quality_v1",
    groups=(
        ClassificationGroup("non_garbage_image", ("m", "mm", "v", "o")),
        ClassificationGroup("garbage_image", ("g",)),
    ),
)
