"""Exact and conservative near-duplicate detection for raw light curves."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np

from .contracts import LightCurveExample


@dataclass(frozen=True)
class DuplicateConfig:
    spatial_radius_pixels: float = 5.0
    minimum_overlap_points: int = 8
    minimum_overlap_fraction: float = 0.8
    correlation_threshold: float = 0.995
    normalized_rmse_threshold: float = 0.15
    comparison_points: int = 256
    keep_one_per_group: bool = True


@dataclass(frozen=True)
class SimilarityResult:
    correlation: float
    normalized_rmse: float
    overlap_fraction: float
    comparison_points: int


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _normalized_curve(example: LightCurveExample) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(example.times, dtype=np.float64)
    values = np.asarray(example.values, dtype=np.float64)
    valid = np.isfinite(times) & np.isfinite(values)
    times, values = times[valid], values[valid]
    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order]
    unique_times, unique_indices = np.unique(times, return_index=True)
    values = values[unique_indices]
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.std(values))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return unique_times, (values - center) / scale


def exact_observation_fingerprint(example: LightCurveExample) -> str:
    """Hash canonical raw observations independent of object ID and label."""

    times = np.asarray(example.times, dtype=np.float64)
    values = np.asarray(example.values, dtype=np.float64)
    errors = (
        np.full(len(times), np.nan, dtype=np.float64)
        if example.errors is None
        else np.asarray(example.errors, dtype=np.float64)
    )
    valid = np.isfinite(times) & np.isfinite(values)
    array = np.column_stack([times[valid], values[valid], errors[valid]])
    array = array[np.argsort(array[:, 0], kind="stable")]
    array = np.nan_to_num(array, nan=np.inf, posinf=np.inf, neginf=-np.inf)
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def aligned_light_curve_similarity(
    left: LightCurveExample,
    right: LightCurveExample,
    *,
    maximum_points: int = 256,
) -> SimilarityResult | None:
    left_time, left_value = _normalized_curve(left)
    right_time, right_value = _normalized_curve(right)
    if len(left_time) < 2 or len(right_time) < 2:
        return None
    start = max(float(left_time[0]), float(right_time[0]))
    end = min(float(left_time[-1]), float(right_time[-1]))
    if end <= start:
        return None
    left_span = float(left_time[-1] - left_time[0])
    right_span = float(right_time[-1] - right_time[0])
    overlap_fraction = (end - start) / max(min(left_span, right_span), 1e-12)
    left_overlap = left_time[(left_time >= start) & (left_time <= end)]
    right_overlap = right_time[(right_time >= start) & (right_time <= end)]
    grid = np.unique(np.concatenate([left_overlap, right_overlap]))
    if len(grid) > maximum_points:
        grid = np.linspace(start, end, maximum_points)
    if len(grid) < 2:
        return None
    left_grid = np.interp(grid, left_time, left_value)
    right_grid = np.interp(grid, right_time, right_value)
    if np.std(left_grid) < 1e-8 or np.std(right_grid) < 1e-8:
        correlation = 1.0 if np.allclose(left_grid, right_grid, atol=1e-6) else 0.0
    else:
        correlation = float(np.corrcoef(left_grid, right_grid)[0, 1])
    rmse = float(np.sqrt(np.mean(np.square(left_grid - right_grid))))
    return SimilarityResult(correlation, rmse, overlap_fraction, int(len(grid)))


def _spatial_candidates(
    examples: Sequence[LightCurveExample], radius: float
) -> set[tuple[int, int]]:
    buckets: dict[tuple[Any, ...], list[int]] = {}
    for index, example in enumerate(examples):
        metadata = example.metadata
        required = ("field", "chip", "x", "y")
        if not all(name in metadata for name in required):
            continue
        cell_x = int(np.floor(float(metadata["x"]) / radius))
        cell_y = int(np.floor(float(metadata["y"]) / radius))
        key = (int(metadata["field"]), int(metadata["chip"]), cell_x, cell_y)
        buckets.setdefault(key, []).append(index)

    candidates: set[tuple[int, int]] = set()
    for key, indices in buckets.items():
        field, chip, cell_x, cell_y = key
        neighbors = []
        for dx, dy in product((-1, 0, 1), repeat=2):
            neighbors.extend(buckets.get((field, chip, cell_x + dx, cell_y + dy), []))
        for left in indices:
            left_meta = examples[left].metadata
            for right in neighbors:
                if right <= left:
                    continue
                right_meta = examples[right].metadata
                distance = np.hypot(
                    float(left_meta["x"]) - float(right_meta["x"]),
                    float(left_meta["y"]) - float(right_meta["y"]),
                )
                if distance <= radius:
                    candidates.add((left, right))
    return candidates


def _representative_key(example: LightCurveExample) -> tuple[int, float, str]:
    finite_count = int(np.sum(np.isfinite(example.times) & np.isfinite(example.values)))
    signal = example.metadata.get("sn")
    signal = float(signal) if signal is not None and np.isfinite(float(signal)) else 0.0
    return finite_count, signal, example.object_id


def deduplicate_examples(
    examples: Sequence[LightCurveExample],
    config: DuplicateConfig | None = None,
) -> tuple[list[LightCurveExample], dict[str, Any]]:
    config = config or DuplicateConfig()
    examples = list(examples)
    union = _UnionFind(len(examples))
    fingerprints: dict[str, int] = {}
    exact_pairs = []
    for index, example in enumerate(examples):
        fingerprint = exact_observation_fingerprint(example)
        if fingerprint in fingerprints:
            other = fingerprints[fingerprint]
            union.union(other, index)
            exact_pairs.append((other, index))
        else:
            fingerprints[fingerprint] = index

    near_pairs = []
    for left, right in sorted(_spatial_candidates(examples, config.spatial_radius_pixels)):
        if union.find(left) == union.find(right):
            continue
        similarity = aligned_light_curve_similarity(
            examples[left], examples[right], maximum_points=config.comparison_points
        )
        if similarity is None:
            continue
        if (
            similarity.comparison_points >= config.minimum_overlap_points
            and similarity.overlap_fraction >= config.minimum_overlap_fraction
            and similarity.correlation >= config.correlation_threshold
            and similarity.normalized_rmse <= config.normalized_rmse_threshold
        ):
            union.union(left, right)
            near_pairs.append(
                {
                    "left": examples[left].object_id,
                    "right": examples[right].object_id,
                    **similarity.__dict__,
                }
            )

    groups: dict[int, list[int]] = {}
    for index in range(len(examples)):
        groups.setdefault(union.find(index), []).append(index)
    kept = []
    removed = []
    conflicts = []
    group_summaries = []
    for indices in groups.values():
        labels = {examples[index].label for index in indices}
        object_ids = sorted(examples[index].object_id for index in indices)
        group_id = "duplicate:" + hashlib.sha256("\n".join(object_ids).encode()).hexdigest()[:20]
        if len(labels) != 1:
            conflicts.append(
                {"group_id": group_id, "object_ids": object_ids, "labels": sorted(labels)}
            )
            removed.extend(object_ids)
            continue
        representative = max(indices, key=lambda index: _representative_key(examples[index]))
        selected = indices if not config.keep_one_per_group else [representative]
        for index in selected:
            metadata = dict(examples[index].metadata)
            metadata.update(
                {
                    "group_id": group_id,
                    "duplicate_group_size": len(indices),
                    "duplicate_representative": examples[representative].object_id,
                }
            )
            kept.append(replace(examples[index], metadata=metadata))
        removed.extend(
            examples[index].object_id for index in indices if index not in selected
        )
        if len(indices) > 1:
            group_summaries.append(
                {
                    "group_id": group_id,
                    "size": len(indices),
                    "representative": examples[representative].object_id,
                    "object_ids": object_ids,
                }
            )
    kept.sort(key=lambda example: example.object_id)
    report = {
        "input_count": len(examples),
        "output_count": len(kept),
        "removed_count": len(removed),
        "conflicting_group_count": len(conflicts),
        "duplicate_group_count": len(group_summaries),
        "exact_pair_count": len(exact_pairs),
        "near_pair_count": len(near_pairs),
        "config": config.__dict__,
        "groups": group_summaries,
        "conflicts": conflicts,
        "near_pairs": near_pairs,
        "removed_object_ids": sorted(removed),
    }
    return kept, report


def duplicate_report_json(report: dict[str, Any]) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"
