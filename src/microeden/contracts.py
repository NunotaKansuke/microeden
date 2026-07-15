"""Versioned data contracts shared by training and inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np


class MicrolensingClass(IntEnum):
    """Stable class order used by every MicroEden classifier."""

    MICROLENSING = 0
    VARIABLE_STAR = 1
    GARBAGE_OTHER = 2


CLASS_NAMES = ("microlensing", "variable_star", "garbage_other")
SEQUENCE_FEATURE_NAMES = (
    "normalized_flux",
    "normalized_photometric_error",
    "relative_time",
    "normalized_log_delta_time",
    "error_missing",
)
CADENCE_FEATURE_NAMES = (
    "log_observation_count",
    "observed_span_fraction",
    "log_median_cadence",
    "log_mean_cadence",
    "log_maximum_gap",
    "coverage_fraction",
    "window_end_gap_fraction",
    "log_median_photometric_error",
    "log_large_gap_count",
)
AREA_FEATURE_NAMES = (
    "positive_area",
    "negative_area",
    "absolute_area",
    "pre_peak_positive_area",
    "post_peak_positive_area",
    "positive_to_absolute_ratio",
    "positive_area_half_time",
    "peak_area_concentration",
    "peak_area_symmetry",
)


@dataclass(frozen=True)
class LightCurveExample:
    """One raw, irregularly sampled light curve with no imputed rows."""

    object_id: str
    times: np.ndarray
    values: np.ndarray
    errors: np.ndarray | None = None
    label: int | None = None
    band_ids: np.ndarray | None = None
    window_end: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        times = np.asarray(self.times)
        values = np.asarray(self.values)
        if times.ndim != 1 or values.ndim != 1:
            raise ValueError("times and values must be one-dimensional")
        if len(times) != len(values):
            raise ValueError("times and values must have equal length")
        if self.errors is not None and len(np.asarray(self.errors)) != len(times):
            raise ValueError("errors must have the same length as times")
        if self.band_ids is not None and len(np.asarray(self.band_ids)) != len(times):
            raise ValueError("band_ids must have the same length as times")
        if self.label is not None and int(self.label) not in range(len(CLASS_NAMES)):
            raise ValueError(f"label must be in [0, {len(CLASS_NAMES) - 1}]")


@dataclass(frozen=True)
class PreprocessingConfig:
    window_days: float = 700.0
    minimum_observations: int = 3
    normalization: str = "median_mad"
    epsilon: float = 1e-6
    error_floor: float = 1e-4
    error_clip: float = 20.0
    missing_error_value: float = 2.0
    large_gap_days: float = 100.0
    include_cadence_features: bool = True
    include_area_features: bool = False
    area_max_gap_days: float = 100.0
    peak_area_window_days: float = 30.0


@dataclass(frozen=True)
class PreparedSequence:
    """A finite, strictly ordered model input with no extrapolated rows."""

    object_id: str
    observations: np.ndarray
    observation_times: np.ndarray
    band_ids: np.ndarray
    label: int | None
    global_features: np.ndarray
    feature_names: tuple[str, ...]
    global_feature_names: tuple[str, ...]
    window_end: float
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.observations.shape[0])

