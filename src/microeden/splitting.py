"""Deterministic stratified splitting that never separates a parent group."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def stratified_group_split_indices(
    labels: Sequence[int],
    group_ids: Sequence[str],
    *,
    class_names: Sequence[str],
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> dict[str, list[int]]:
    if len(labels) != len(group_ids):
        raise ValueError("labels and group_ids must have equal length")
    if train_fraction <= 0 or validation_fraction <= 0:
        raise ValueError("train and validation fractions must be positive")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train + validation fractions must be below one")
    class_names = tuple(class_names)
    grouped: dict[str, list[int]] = {}
    for index, group_id in enumerate(group_ids):
        grouped.setdefault(str(group_id), []).append(index)
    by_label: dict[int, list[tuple[str, list[int]]]] = {
        index: [] for index in range(len(class_names))
    }
    for group_id, indices in grouped.items():
        group_labels = {int(labels[index]) for index in indices}
        if len(group_labels) != 1:
            raise ValueError(f"group has conflicting class labels: {group_id}")
        label = group_labels.pop()
        if label not in by_label:
            raise ValueError(f"label {label} is outside configured classes")
        by_label[label].append((group_id, indices))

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
        selected = {
            "train": shuffled[:train_count],
            "validation": shuffled[train_count : train_count + validation_count],
            "test": shuffled[train_count + validation_count :],
        }
        for split, split_groups in selected.items():
            for _, indices in split_groups:
                result[split].extend(indices)
    for indices in result.values():
        indices.sort()
    return result
