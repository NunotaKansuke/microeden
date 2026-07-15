"""Observed-point-only training augmentation for irregular light curves."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .contracts import LightCurveExample


@dataclass(frozen=True)
class AugmentationConfig:
    enabled: bool = False
    minimum_observations: int = 8
    truncation_probability: float = 0.5
    truncation_days: tuple[float, ...] = (50.0, 100.0, 200.0, 400.0, 700.0)
    observation_dropout_probability: float = 0.3
    observation_keep_range: tuple[float, float] = (0.75, 0.95)
    cadence_thinning_probability: float = 0.3
    cadence_keep_range: tuple[float, float] = (0.4, 0.9)
    contiguous_gap_probability: float = 0.3
    contiguous_gap_days: tuple[float, float] = (10.0, 120.0)


def _apply_if_enough(mask: np.ndarray, current: np.ndarray, minimum: int) -> np.ndarray:
    proposed = current & mask
    return proposed if int(proposed.sum()) >= minimum else current


def augment_light_curve(
    example: LightCurveExample,
    config: AugmentationConfig,
    rng: np.random.Generator,
) -> LightCurveExample:
    if not config.enabled:
        return example
    times = np.asarray(example.times, dtype=np.float64)
    if len(times) < config.minimum_observations:
        return example
    finite_times = times[np.isfinite(times)]
    if len(finite_times) == 0:
        return example
    window_end = (
        float(example.window_end)
        if example.window_end is not None
        else float(finite_times.max())
    )
    keep = np.ones(len(times), dtype=bool)

    if config.truncation_days and rng.random() < config.truncation_probability:
        duration = float(rng.choice(config.truncation_days))
        keep = _apply_if_enough(times >= window_end - duration, keep, config.minimum_observations)
    if rng.random() < config.observation_dropout_probability:
        keep_probability = float(rng.uniform(*config.observation_keep_range))
        keep = _apply_if_enough(
            rng.random(len(times)) < keep_probability, keep, config.minimum_observations
        )
    if rng.random() < config.cadence_thinning_probability:
        keep_probability = float(rng.uniform(*config.cadence_keep_range))
        candidates = np.flatnonzero(keep)
        thin_mask = np.ones(len(times), dtype=bool)
        thin_mask[candidates] = rng.random(len(candidates)) < keep_probability
        if len(candidates):
            thin_mask[candidates[[0, -1]]] = True
        keep = _apply_if_enough(thin_mask, keep, config.minimum_observations)
    if rng.random() < config.contiguous_gap_probability:
        width = float(rng.uniform(*config.contiguous_gap_days))
        available = times[keep]
        if len(available):
            center = float(rng.uniform(available.min(), available.max()))
            gap_mask = (times < center - width / 2.0) | (times > center + width / 2.0)
            keep = _apply_if_enough(gap_mask, keep, config.minimum_observations)

    def subset(values: np.ndarray | None) -> np.ndarray | None:
        return None if values is None else np.asarray(values)[keep]

    metadata = dict(example.metadata)
    metadata["augmentation_applied"] = True
    metadata["original_observation_count"] = int(len(times))
    return replace(
        example,
        times=times[keep],
        values=np.asarray(example.values)[keep],
        errors=subset(example.errors),
        band_ids=subset(example.band_ids),
        metadata=metadata,
    )
