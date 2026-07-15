"""Optional irregular-time periodicity analysis for classifiers and prefilters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

PERIODICITY_FEATURE_NAMES = (
    "normalized_log_period",
    "periodogram_power",
    "normalized_neg_log10_fap",
    "phase_coverage",
    "normalized_log_cycles",
    "folded_variance_reduction",
    "one_day_alias_score",
)


@dataclass(frozen=True)
class PeriodicityConfig:
    minimum_observations: int = 20
    minimum_span_days: float = 10.0
    minimum_period_days: float = 0.2
    maximum_period_days: float = 200.0
    maximum_period_fraction: float = 0.5
    frequency_count: int = 512
    phase_bins: int = 20
    prefilter_max_fap: float = 1e-6
    prefilter_min_power: float = 0.3
    prefilter_min_cycles: float = 3.0
    prefilter_min_phase_coverage: float = 0.5
    prefilter_min_variance_reduction: float = 0.3
    reject_one_day_alias_score: float = 0.9


@dataclass(frozen=True)
class PeriodicPrefilterConfig:
    enabled: bool = False
    target_group: str = "variable_star"


@dataclass(frozen=True)
class PeriodicityResult:
    valid: bool
    reason: str
    best_period_days: float | None
    power: float
    false_alarm_probability: float
    phase_coverage: float
    observed_cycles: float
    folded_variance_reduction: float
    one_day_alias_score: float
    high_confidence_periodic: bool
    features: tuple[float, ...]

    def as_metadata(self) -> dict[str, Any]:
        return {**asdict(self), "feature_names": PERIODICITY_FEATURE_NAMES}


def _invalid(reason: str) -> PeriodicityResult:
    return PeriodicityResult(
        valid=False,
        reason=reason,
        best_period_days=None,
        power=0.0,
        false_alarm_probability=1.0,
        phase_coverage=0.0,
        observed_cycles=0.0,
        folded_variance_reduction=0.0,
        one_day_alias_score=0.0,
        high_confidence_periodic=False,
        features=(0.0,) * len(PERIODICITY_FEATURE_NAMES),
    )


def _one_day_alias_score(period: float) -> float:
    aliases = np.asarray((0.5, 1.0, 2.0), dtype=np.float64)
    log_distance = float(np.min(np.abs(np.log(period / aliases))))
    return float(np.exp(-0.5 * (log_distance / 0.03) ** 2))


def analyze_periodicity(
    times: np.ndarray,
    values: np.ndarray,
    errors: np.ndarray | None = None,
    config: PeriodicityConfig | None = None,
) -> PeriodicityResult:
    """Run Lomb-Scargle on observed points only; no regular grid is created."""

    config = config or PeriodicityConfig()
    times = np.asarray(times, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(times) & np.isfinite(values)
    if errors is not None:
        error_values = np.asarray(errors, dtype=np.float64)
        valid_errors = np.isfinite(error_values) & (error_values > 0)
        finite &= valid_errors
    else:
        error_values = None
    times, values = times[finite], values[finite]
    if error_values is not None:
        error_values = error_values[finite]
    if len(times) < config.minimum_observations:
        return _invalid("too_few_observations")
    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order]
    if error_values is not None:
        error_values = error_values[order]
    unique = np.concatenate(([True], np.diff(times) > 0))
    times, values = times[unique], values[unique]
    if error_values is not None:
        error_values = error_values[unique]
    span = float(times[-1] - times[0])
    if span < config.minimum_span_days:
        return _invalid("observed_span_too_short")
    maximum_period = min(config.maximum_period_days, span * config.maximum_period_fraction)
    if maximum_period <= config.minimum_period_days:
        return _invalid("empty_period_range")

    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.std(values)) or 1.0
    normalized = np.clip((values - center) / scale, -20.0, 20.0)
    try:
        from astropy.timeseries import LombScargle
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("periodicity analysis requires the 'periodic' extra") from exc

    frequencies = np.geomspace(
        1.0 / maximum_period,
        1.0 / config.minimum_period_days,
        config.frequency_count,
    )
    dy = None if error_values is None else np.clip(error_values / scale, 1e-4, 20.0)
    periodogram = LombScargle(times - times[0], normalized, dy=dy)
    powers = np.asarray(periodogram.power(frequencies), dtype=np.float64)
    best_index = int(np.nanargmax(powers))
    power = float(np.clip(powers[best_index], 0.0, 1.0))
    period = float(1.0 / frequencies[best_index])
    try:
        false_alarm_probability = float(
            np.clip(periodogram.false_alarm_probability(power), 0.0, 1.0)
        )
    except (ValueError, FloatingPointError):
        false_alarm_probability = 1.0
    phases = np.mod(times - times[0], period) / period
    phase_indices = np.minimum((phases * config.phase_bins).astype(int), config.phase_bins - 1)
    occupied = np.unique(phase_indices)
    phase_coverage = float(len(occupied) / config.phase_bins)
    reconstructed = np.empty_like(normalized)
    for index in occupied:
        mask = phase_indices == index
        reconstructed[mask] = np.median(normalized[mask])
    total_variance = float(np.var(normalized))
    residual_variance = float(np.var(normalized - reconstructed))
    variance_reduction = (
        float(np.clip(1.0 - residual_variance / total_variance, 0.0, 1.0))
        if total_variance > 0
        else 0.0
    )
    cycles = span / period
    alias_score = _one_day_alias_score(period)
    high_confidence = (
        false_alarm_probability <= config.prefilter_max_fap
        and power >= config.prefilter_min_power
        and cycles >= config.prefilter_min_cycles
        and phase_coverage >= config.prefilter_min_phase_coverage
        and variance_reduction >= config.prefilter_min_variance_reduction
        and alias_score < config.reject_one_day_alias_score
    )
    features = (
        float(np.log1p(period) / np.log1p(config.maximum_period_days)),
        power,
        float(np.clip(-np.log10(max(false_alarm_probability, 1e-20)) / 20.0, 0.0, 1.0)),
        phase_coverage,
        float(np.log1p(cycles) / np.log1p(1000.0)),
        variance_reduction,
        alias_score,
    )
    return PeriodicityResult(
        valid=True,
        reason="accepted",
        best_period_days=period,
        power=power,
        false_alarm_probability=false_alarm_probability,
        phase_coverage=phase_coverage,
        observed_cycles=cycles,
        folded_variance_reduction=variance_reduction,
        one_day_alias_score=alias_score,
        high_confidence_periodic=high_confidence,
        features=features,
    )


def periodic_prefilter_group(
    result: PeriodicityResult,
    config: PeriodicPrefilterConfig | None = None,
) -> str | None:
    """Return a routed group only when an explicitly enabled strict gate passes."""

    config = config or PeriodicPrefilterConfig()
    if config.enabled and result.high_confidence_periodic:
        return config.target_group
    return None
