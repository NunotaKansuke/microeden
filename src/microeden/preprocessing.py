"""Preprocessing for observed-only irregular light curves."""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

import numpy as np

from .contracts import (
    AREA_FEATURE_NAMES,
    CADENCE_FEATURE_NAMES,
    SEQUENCE_FEATURE_NAMES,
    LightCurveExample,
    PreparedSequence,
    PreprocessingConfig,
)
from .periodicity import PERIODICITY_FEATURE_NAMES, PeriodicityConfig, analyze_periodicity


class FluxNormalizer(Protocol):
    """Replaceable per-object baseline/scale strategy."""

    def center_and_scale(self, values: np.ndarray, epsilon: float) -> tuple[float, float]: ...


class MedianMADNormalizer:
    def center_and_scale(self, values: np.ndarray, epsilon: float) -> tuple[float, float]:
        center = float(np.median(values))
        mad = float(np.median(np.abs(values - center)))
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale < epsilon:
            q25, q75 = np.percentile(values, [25.0, 75.0])
            scale = float((q75 - q25) / 1.349)
        if not np.isfinite(scale) or scale < epsilon:
            scale = float(np.std(values))
        if not np.isfinite(scale) or scale < epsilon:
            scale = 1.0
        return center, scale


def _coalesce_duplicate_times(
    times: np.ndarray,
    values: np.ndarray,
    errors: np.ndarray,
    bands: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine simultaneous observations without inventing a timestamp."""

    unique_times, starts, counts = np.unique(times, return_index=True, return_counts=True)
    if np.all(counts == 1):
        return times, values, errors, bands

    merged_values: list[float] = []
    merged_errors: list[float] = []
    merged_bands: list[int] = []
    for start, count in zip(starts, counts, strict=True):
        sl = slice(int(start), int(start + count))
        group_values = values[sl]
        group_errors = errors[sl]
        valid_error = np.isfinite(group_errors) & (group_errors > 0)
        if valid_error.any():
            weights = 1.0 / np.square(group_errors[valid_error])
            merged_values.append(float(np.average(group_values[valid_error], weights=weights)))
            merged_errors.append(float(np.sqrt(1.0 / weights.sum())))
        else:
            merged_values.append(float(np.median(group_values)))
            merged_errors.append(float("nan"))
        band_values, band_counts = np.unique(bands[sl], return_counts=True)
        merged_bands.append(int(band_values[np.argmax(band_counts)]))
    return (
        unique_times,
        np.asarray(merged_values),
        np.asarray(merged_errors),
        np.asarray(merged_bands, dtype=np.int64),
    )


def sanitize_photometric_error(
    errors: np.ndarray,
    flux_scale: float,
    config: PreprocessingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize errors while ensuring missing errors never imply high precision."""

    errors = np.asarray(errors, dtype=np.float64)
    valid = np.isfinite(errors) & (errors > 0)
    missing = ~valid
    normalized = np.empty_like(errors)
    normalized[valid] = errors[valid] / max(flux_scale, config.epsilon)
    normalized[valid] = np.clip(normalized[valid], config.error_floor, config.error_clip)
    if valid.any():
        conservative = max(
            float(np.median(normalized[valid])) * config.missing_error_value,
            config.missing_error_value,
        )
    else:
        conservative = config.missing_error_value
    normalized[missing] = min(conservative, config.error_clip)
    return normalized.astype(np.float32), missing.astype(np.float32)


def compute_cadence_features(
    times: np.ndarray,
    normalized_errors: np.ndarray,
    window_end: float,
    config: PreprocessingConfig,
) -> np.ndarray:
    gaps = np.diff(times)
    span = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    median_gap = float(np.median(gaps)) if len(gaps) else 0.0
    mean_gap = float(np.mean(gaps)) if len(gaps) else 0.0
    max_gap = float(np.max(gaps)) if len(gaps) else 0.0
    end_gap = max(0.0, float(window_end - times[-1]))
    large_gap_count = int(np.sum(gaps >= config.large_gap_days))
    median_error = float(np.median(normalized_errors))
    window = config.window_days
    return np.asarray(
        [
            np.log1p(len(times)) / np.log1p(1000.0),
            np.clip(span / window, 0.0, 1.0),
            np.log1p(median_gap) / np.log1p(window),
            np.log1p(mean_gap) / np.log1p(window),
            np.log1p(max_gap) / np.log1p(window),
            np.clip(span / window, 0.0, 1.0),
            np.clip(end_gap / window, 0.0, 1.0),
            np.log1p(median_error) / np.log1p(config.error_clip),
            np.log1p(large_gap_count) / np.log1p(max(len(times), 2)),
        ],
        dtype=np.float32,
    )


def compute_area_features(
    times: np.ndarray,
    residuals: np.ndarray,
    config: PreprocessingConfig,
) -> np.ndarray:
    """Observed-point trapezoids, excluding intervals across configured large gaps."""

    if len(times) < 2:
        return np.zeros(len(AREA_FEATURE_NAMES), dtype=np.float32)
    dt = np.diff(times)
    valid = (dt > 0) & (dt <= config.area_max_gap_days)
    mid_t = (times[:-1] + times[1:]) / 2.0
    positive = (np.maximum(residuals[:-1], 0) + np.maximum(residuals[1:], 0)) * dt / 2.0
    negative = (np.maximum(-residuals[:-1], 0) + np.maximum(-residuals[1:], 0)) * dt / 2.0
    positive = np.where(valid, positive, 0.0)
    negative = np.where(valid, negative, 0.0)
    positive_total = float(positive.sum())
    negative_total = float(negative.sum())
    absolute_total = positive_total + negative_total

    peak_time = float(times[int(np.argmax(residuals))])
    pre = float(positive[mid_t <= peak_time].sum())
    post = float(positive[mid_t > peak_time].sum())
    ratio = positive_total / absolute_total if absolute_total > 0 else 0.0
    if positive_total > 0:
        cumulative = np.cumsum(positive)
        half_index = min(
            int(np.searchsorted(cumulative, positive_total / 2.0, side="left")), len(mid_t) - 1
        )
        half_time = float((mid_t[half_index] - times[0]) / config.window_days)
        near_peak = np.abs(mid_t - peak_time) <= config.peak_area_window_days
        concentration = float(positive[near_peak].sum() / positive_total)
        symmetry = 1.0 - abs(pre - post) / max(pre + post, config.epsilon)
    else:
        half_time = concentration = symmetry = 0.0

    area_scale = config.window_days
    return np.asarray(
        [
            positive_total / area_scale,
            negative_total / area_scale,
            absolute_total / area_scale,
            pre / area_scale,
            post / area_scale,
            ratio,
            np.clip(half_time, 0.0, 1.0),
            concentration,
            symmetry,
        ],
        dtype=np.float32,
    )


class IrregularSequencePreprocessor:
    """Convert raw observations to a finite variable-length model sequence."""

    def __init__(
        self,
        config: PreprocessingConfig | None = None,
        *,
        normalizer: FluxNormalizer | None = None,
    ):
        self.config = config or PreprocessingConfig()
        if normalizer is None and self.config.normalization != "median_mad":
            raise ValueError("only median_mad normalization is implemented")
        self.normalizer = normalizer or MedianMADNormalizer()
        if self.config.window_days <= 0:
            raise ValueError("window_days must be positive")

    def __call__(self, example: LightCurveExample) -> PreparedSequence:
        config = self.config
        times = np.asarray(example.times, dtype=np.float64)
        values = np.asarray(example.values, dtype=np.float64)
        errors = (
            np.full(len(times), np.nan, dtype=np.float64)
            if example.errors is None
            else np.asarray(example.errors, dtype=np.float64)
        )
        bands = (
            np.zeros(len(times), dtype=np.int64)
            if example.band_ids is None
            else np.asarray(example.band_ids, dtype=np.int64)
        )

        finite_observation = np.isfinite(times) & np.isfinite(values)
        times, values, errors, bands = (
            array[finite_observation] for array in (times, values, errors, bands)
        )
        if len(times) == 0:
            raise ValueError(f"{example.object_id}: no finite observations")
        window_end = (
            float(example.window_end)
            if example.window_end is not None
            else float(times.max())
        )
        in_window = (times >= window_end - config.window_days) & (times <= window_end)
        times, values, errors, bands = (
            array[in_window] for array in (times, values, errors, bands)
        )
        if len(times) < config.minimum_observations:
            raise ValueError(
                f"{example.object_id}: {len(times)} observations, "
                f"need {config.minimum_observations}"
            )

        order = np.argsort(times, kind="stable")
        times, values, errors, bands = (array[order] for array in (times, values, errors, bands))
        times, values, errors, bands = _coalesce_duplicate_times(times, values, errors, bands)
        if len(times) < config.minimum_observations:
            raise ValueError(f"{example.object_id}: too few unique observation times")
        if not np.all(np.diff(times) > 0):
            raise ValueError(f"{example.object_id}: times must be strictly increasing")

        center, scale = self.normalizer.center_and_scale(values, config.epsilon)
        normalized_flux = ((values - center) / scale).astype(np.float32)
        normalized_error, missing_error = sanitize_photometric_error(errors, scale, config)
        relative_time = ((times - window_end) / config.window_days).astype(np.float32)
        delta_days = np.concatenate(([0.0], np.diff(times)))
        log_delta = (np.log1p(delta_days) / np.log1p(config.window_days)).astype(np.float32)
        observations = np.column_stack(
            [normalized_flux, normalized_error, relative_time, log_delta, missing_error]
        ).astype(np.float32)
        if not np.isfinite(observations).all():
            raise RuntimeError(f"{example.object_id}: preprocessing produced non-finite values")

        metadata = dict(example.metadata)
        globals_: list[np.ndarray] = []
        global_names: list[str] = []
        if config.include_cadence_features:
            globals_.append(compute_cadence_features(times, normalized_error, window_end, config))
            global_names.extend(CADENCE_FEATURE_NAMES)
        if config.include_area_features:
            globals_.append(compute_area_features(times, normalized_flux, config))
            global_names.extend(AREA_FEATURE_NAMES)
        if config.include_periodicity_features:
            stored_periodicity = metadata.get("periodicity")
            if stored_periodicity is None:
                stored_periodicity = analyze_periodicity(
                    times, values, errors, PeriodicityConfig()
                ).as_metadata()
            periodicity_features = np.asarray(
                stored_periodicity["features"], dtype=np.float32
            )
            if len(periodicity_features) != len(PERIODICITY_FEATURE_NAMES):
                raise ValueError(f"{example.object_id}: invalid periodicity feature count")
            globals_.append(periodicity_features)
            global_names.extend(PERIODICITY_FEATURE_NAMES)
        global_features = (
            np.concatenate(globals_).astype(np.float32)
            if globals_
            else np.empty(0, dtype=np.float32)
        )
        metadata.update(
            {
                "flux_center": center,
                "flux_scale": scale,
                "observed_span_days": float(times[-1] - times[0]),
                "observation_count": int(len(times)),
                "maximum_gap_days": float(np.diff(times).max()),
                "coverage_fraction": float((times[-1] - times[0]) / config.window_days),
            }
        )
        return PreparedSequence(
            object_id=example.object_id,
            observations=observations,
            observation_times=times.copy(),
            band_ids=bands.astype(np.int64),
            label=example.label,
            global_features=global_features,
            feature_names=SEQUENCE_FEATURE_NAMES,
            global_feature_names=tuple(global_names),
            window_end=window_end,
            metadata=metadata,
        )


def with_window_end(example: LightCurveExample, window_end: float) -> LightCurveExample:
    """Return an example aligned to an explicit survey/window end."""

    return replace(example, window_end=float(window_end))
