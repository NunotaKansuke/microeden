"""Leakage-safe causal training views and microlensing phase targets."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import CLASS_NAMES, LightCurveExample, MicrolensingClass
from .periodicity import PeriodicityConfig, analyze_periodicity
from .snapshot import DatasetSnapshot, sha256_file, write_snapshot
from .tasks import PRIME_JOINT_PHASE_TASK, PRIME_OBJECT_TASK

JOINT_CLASS_NAMES = (
    "microlensing_rising",
    "microlensing_post_peak",
    "variable_star",
    "garbage_other",
)
MICROLENSING_PHASES = ("rising", "post_peak")


@dataclass(frozen=True)
class CausalViewConfig:
    window_days: float = 700.0
    minimum_observations: int = 8
    daily_bin_days: float = 1.0
    smoothing_half_width_days: tuple[float, ...] = (2.0, 4.0, 7.0, 14.0, 30.0)
    minimum_peak_score: float = 8.0
    minimum_strong_nights: int = 3
    strong_night_sigma: float = 3.0
    rising_fractions: tuple[float, ...] = (0.0, 0.33, 0.67, 1.0)
    post_peak_delays_days: tuple[float, ...] = (7.0, 30.0, 90.0)
    non_mic_cutoff_fractions: tuple[float, ...] = (0.4, 0.6, 0.8, 1.0)
    include_periodicity: bool = True
    periodogram_frequency_count: int = 256


@dataclass(frozen=True)
class PeakEstimate:
    quality: bool
    reason: str
    peak_time: float | None
    onset_time: float | None
    peak_score: float
    peak_signal_sigma: float
    smoothing_half_width_days: float | None
    strong_nights: int
    peak_to_observation_end_days: float | None


def aggregate_joint_microlensing_probability(probabilities: np.ndarray) -> np.ndarray:
    """Return P(microlensing) from a four-class joint phase classifier."""

    values = np.asarray(probabilities)
    if values.shape[-1] != len(JOINT_CLASS_NAMES):
        raise ValueError("joint probabilities must end with four classes")
    return values[..., 0] + values[..., 1]


def _robust_center_scale(values: np.ndarray) -> tuple[float, float]:
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.std(values))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return center, scale


def _daily_medians(
    times: np.ndarray, values: np.ndarray, bin_days: float
) -> tuple[np.ndarray, np.ndarray]:
    bin_ids = np.floor(times / bin_days).astype(np.int64)
    unique_bins = np.unique(bin_ids)
    binned_times = np.asarray(
        [np.median(times[bin_ids == bin_id]) for bin_id in unique_bins], dtype=np.float64
    )
    binned_values = np.asarray(
        [np.median(values[bin_ids == bin_id]) for bin_id in unique_bins], dtype=np.float64
    )
    return binned_times, binned_values


def estimate_microlensing_peak(
    example: LightCurveExample, config: CausalViewConfig | None = None
) -> PeakEstimate:
    """Estimate a positive coherent bump without interpolating unobserved dates."""

    config = config or CausalViewConfig()
    times = np.asarray(example.times, dtype=np.float64)
    values = np.asarray(example.values, dtype=np.float64)
    finite = np.isfinite(times) & np.isfinite(values)
    times, values = times[finite], values[finite]
    if len(times) < config.minimum_observations:
        return PeakEstimate(False, "too_few_observations", None, None, 0.0, 0.0, None, 0, None)
    order = np.argsort(times, kind="stable")
    times, values = times[order], values[order]
    observation_end = float(times[-1])
    in_window = times >= observation_end - config.window_days
    times, values = times[in_window], values[in_window]
    binned_times, binned_values = _daily_medians(times, values, config.daily_bin_days)
    if len(binned_times) < config.minimum_strong_nights:
        return PeakEstimate(False, "too_few_observed_nights", None, None, 0.0, 0.0, None, 0, None)

    center, scale = _robust_center_scale(binned_values)
    normalized = (binned_values - center) / scale
    best_score = -float("inf")
    best_signal = 0.0
    best_index = 0
    best_width: float | None = None
    best_smoothed: np.ndarray | None = None
    for half_width in config.smoothing_half_width_days:
        smoothed = np.full(len(binned_times), np.nan, dtype=np.float64)
        counts = np.zeros(len(binned_times), dtype=np.int64)
        for index, time in enumerate(binned_times):
            local = np.abs(binned_times - time) <= half_width
            counts[index] = int(local.sum())
            if counts[index] >= config.minimum_strong_nights:
                smoothed[index] = float(np.median(normalized[local]))
        scores = np.maximum(smoothed, 0.0) * np.sqrt(counts)
        if np.isfinite(scores).any():
            index = int(np.nanargmax(scores))
            if float(scores[index]) > best_score:
                best_score = float(scores[index])
                best_signal = float(smoothed[index])
                best_index = index
                best_width = float(half_width)
                best_smoothed = smoothed

    if best_width is None or best_smoothed is None:
        return PeakEstimate(False, "no_coherent_positive_bump", None, None, 0.0, 0.0, None, 0, None)
    peak_time = float(binned_times[best_index])
    strong_window = np.abs(binned_times - peak_time) <= max(7.0, best_width)
    strong_nights = int(
        np.sum(strong_window & (normalized >= config.strong_night_sigma))
    )
    quality = (
        best_score >= config.minimum_peak_score
        and strong_nights >= config.minimum_strong_nights
    )
    if best_score < config.minimum_peak_score:
        reason = "peak_score_below_threshold"
    elif strong_nights < config.minimum_strong_nights:
        reason = "too_few_strong_nights"
    else:
        reason = "accepted"

    onset_threshold = max(2.5, min(5.0, 0.1 * best_signal))
    lookback = max(30.0, 3.0 * best_width)
    onset_candidates = (
        (binned_times <= peak_time)
        & (binned_times >= peak_time - lookback)
        & np.isfinite(best_smoothed)
        & (best_smoothed >= onset_threshold)
    )
    onset_time = (
        float(binned_times[np.flatnonzero(onset_candidates)[0]])
        if onset_candidates.any()
        else peak_time
    )
    return PeakEstimate(
        quality=quality,
        reason=reason,
        peak_time=peak_time,
        onset_time=onset_time,
        peak_score=best_score,
        peak_signal_sigma=best_signal,
        smoothing_half_width_days=best_width,
        strong_nights=strong_nights,
        peak_to_observation_end_days=float(observation_end - peak_time),
    )


def _finite_sorted(example: LightCurveExample) -> LightCurveExample:
    times = np.asarray(example.times, dtype=np.float64)
    values = np.asarray(example.values, dtype=np.float64)
    finite = np.isfinite(times) & np.isfinite(values)
    order = np.argsort(times[finite], kind="stable")
    indices = np.flatnonzero(finite)[order]

    def select(array: np.ndarray | None) -> np.ndarray | None:
        return None if array is None else np.asarray(array)[indices]

    return replace(
        example,
        times=times[indices],
        values=values[indices],
        errors=select(example.errors),
        band_ids=select(example.band_ids),
    )


def _cutoff_index(times: np.ndarray, target: float, minimum: int) -> int | None:
    stop = int(np.searchsorted(times, target, side="right"))
    return stop if stop >= minimum else None


def _view_at(
    example: LightCurveExample,
    stop: int,
    *,
    phase: str,
    peak: PeakEstimate | None,
    config: CausalViewConfig,
) -> LightCurveExample:
    times = np.asarray(example.times)[:stop]
    cutoff = float(times[-1])

    def select(array: np.ndarray | None) -> np.ndarray | None:
        return None if array is None else np.asarray(array)[:stop]

    parent_metadata = dict(example.metadata)
    parent_id = example.object_id
    group_id = str(parent_metadata.get("group_id", parent_id))
    phase_known = phase in MICROLENSING_PHASES
    if int(example.label) == int(MicrolensingClass.MICROLENSING):
        joint_class = f"microlensing_{phase}" if phase_known else "unknown_microlensing_phase"
        alert_target = 1
    else:
        joint_class = CLASS_NAMES[int(example.label)]
        alert_target = 0
    metadata: dict[str, Any] = {
        **parent_metadata,
        "parent_object_id": parent_id,
        "group_id": group_id,
        "causal_cutoff": cutoff,
        "future_observations_removed": int(len(example.times) - stop),
        "microlensing_phase": phase,
        "phase_target": MICROLENSING_PHASES.index(phase) if phase_known else -1,
        "phase_loss_mask": phase_known,
        "joint_class": joint_class,
        "joint_class_names": JOINT_CLASS_NAMES,
        "joint_loss_mask": phase_known or int(example.label) != int(
            MicrolensingClass.MICROLENSING
        ),
        "alert_target": alert_target,
        "alert_loss_mask": True,
        "target_contract": "microeden.causal-multitask.v1",
    }
    if config.include_periodicity:
        in_window = times >= cutoff - config.window_days
        periodicity = analyze_periodicity(
            times[in_window],
            np.asarray(example.values)[:stop][in_window],
            None if example.errors is None else np.asarray(example.errors)[:stop][in_window],
            PeriodicityConfig(frequency_count=config.periodogram_frequency_count),
        )
        metadata["periodicity"] = periodicity.as_metadata()
    if peak is not None:
        metadata["peak_estimate"] = asdict(peak)
    return LightCurveExample(
        object_id=f"{parent_id}::causal:{stop}",
        times=times.copy(),
        values=np.asarray(example.values)[:stop].copy(),
        errors=None if example.errors is None else select(example.errors).copy(),
        band_ids=None if example.band_ids is None else select(example.band_ids).copy(),
        label=example.label,
        window_end=cutoff,
        metadata=metadata,
    )


def build_causal_views(
    example: LightCurveExample, config: CausalViewConfig | None = None
) -> list[LightCurveExample]:
    """Create deterministic observed-prefix views for one parent object."""

    config = config or CausalViewConfig()
    example = _finite_sorted(example)
    times = np.asarray(example.times, dtype=np.float64)
    if len(times) < config.minimum_observations:
        return []
    stops: dict[int, str] = {}
    peak: PeakEstimate | None = None
    if int(example.label) == int(MicrolensingClass.MICROLENSING):
        peak = estimate_microlensing_peak(example, config)
        if peak.quality and peak.peak_time is not None and peak.onset_time is not None:
            for fraction in config.rising_fractions:
                target = peak.onset_time + fraction * (peak.peak_time - peak.onset_time)
                stop = _cutoff_index(times, target, config.minimum_observations)
                if stop is not None:
                    stops[stop] = "rising"
            for delay in config.post_peak_delays_days:
                stop = _cutoff_index(times, peak.peak_time + delay, config.minimum_observations)
                if stop is not None and float(times[stop - 1]) > peak.peak_time:
                    stops[stop] = "post_peak"
            full_phase = "post_peak" if float(times[-1]) > peak.peak_time else "rising"
            stops[len(times)] = full_phase
        else:
            stops[len(times)] = "unknown"
    else:
        effective_start = max(float(times[0]), float(times[-1] - config.window_days))
        for fraction in config.non_mic_cutoff_fractions:
            target = effective_start + fraction * (float(times[-1]) - effective_start)
            stop = _cutoff_index(times, target, config.minimum_observations)
            if stop is not None:
                stops[stop] = "not_applicable"
        stops[len(times)] = "not_applicable"

    views = [
        _view_at(example, stop, phase=phase, peak=peak, config=config)
        for stop, phase in sorted(stops.items())
    ]
    weight = 1.0 / len(views)
    return [
        replace(view, metadata={**dict(view.metadata), "parent_training_weight": weight})
        for view in views
    ]


def finalize_causal_snapshot(
    parent_root: str | Path,
    output_root: str | Path,
    config: CausalViewConfig | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Materialize an immutable causal-prefix snapshot and its QA report."""

    config = config or CausalViewConfig()
    parent = DatasetSnapshot(parent_root, verify_checksums=True)
    examples: list[tuple[LightCurveExample, str]] = []
    for record in parent.records:
        source = parent.load(record)
        views = build_causal_views(source, config)
        examples.extend((view, str(record["source_label"])) for view in views)
    source_metadata = {
        "kind": "causal_prefix_views",
        "parent_snapshot": str(Path(parent_root).resolve()),
        "parent_manifest_sha256": parent.descriptor["manifest_sha256"],
        "target_contract": "microeden.causal-multitask.v1",
        "object_task": PRIME_OBJECT_TASK.as_dict(),
        "joint_phase_task": PRIME_JOINT_PHASE_TASK.as_dict(),
        "config": asdict(config),
    }
    descriptor = write_snapshot(examples, output_root, source=source_metadata)
    report = audit_causal_snapshot(output_root)
    return descriptor, report


def audit_causal_snapshot(root: str | Path) -> dict[str, Any]:
    """Validate a causal snapshot and write reproducible QA/review artifacts."""

    root = Path(root)
    snapshot = DatasetSnapshot(root, verify_checksums=False)
    phase_counts: Counter[str] = Counter()
    joint_counts: Counter[str] = Counter()
    view_periodic: Counter[str] = Counter()
    view_totals: Counter[str] = Counter()
    parents: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cutoff_violations = 0
    for record in snapshot.records:
        metadata = record["metadata"]
        phase_counts[str(metadata["microlensing_phase"])] += 1
        joint_counts[str(metadata["joint_class"])] += 1
        class_name = str(record["class_name"])
        periodicity = metadata.get("periodicity", {})
        view_totals[class_name] += 1
        view_periodic[class_name] += bool(periodicity.get("high_confidence_periodic"))
        parents[str(metadata["parent_object_id"])].append(record)
        if not (
            np.isclose(float(record["time_end"]), float(record["window_end"]))
            and np.isclose(float(record["time_end"]), float(metadata["causal_cutoff"]))
        ):
            cutoff_violations += 1

    parent_totals: Counter[str] = Counter()
    parent_periodic: Counter[str] = Counter()
    peak_quality: Counter[str] = Counter()
    parent_weight_violations = 0
    group_labels: dict[str, set[int]] = defaultdict(set)
    review_rows: list[dict[str, Any]] = []
    for parent_id, records in parents.items():
        class_name = str(records[0]["class_name"])
        parent_totals[class_name] += 1
        flagged = any(
            bool(record["metadata"].get("periodicity", {}).get("high_confidence_periodic"))
            for record in records
        )
        parent_periodic[class_name] += flagged
        weight_sum = sum(
            float(record["metadata"]["parent_training_weight"]) for record in records
        )
        if not np.isclose(weight_sum, 1.0):
            parent_weight_violations += 1
        for record in records:
            group_labels[str(record["metadata"]["group_id"])].add(int(record["label"]))
        if class_name == "microlensing":
            estimate = records[0]["metadata"].get("peak_estimate", {})
            peak_quality[str(estimate.get("reason", "missing"))] += 1
            if flagged:
                for record in records:
                    metadata = record["metadata"]
                    periodicity = metadata.get("periodicity", {})
                    if periodicity.get("high_confidence_periodic"):
                        review_rows.append(
                            {
                                "parent_object_id": parent_id,
                                "view_object_id": record["object_id"],
                                "phase": metadata["microlensing_phase"],
                                "cutoff": metadata["causal_cutoff"],
                                "best_period_days": periodicity["best_period_days"],
                                "power": periodicity["power"],
                                "false_alarm_probability": periodicity[
                                    "false_alarm_probability"
                                ],
                            }
                        )

    report = {
        "schema_version": "microeden.causal-view-report.v1",
        "parent_record_count": len(parents),
        "view_record_count": len(snapshot),
        "parent_manifest_sha256": snapshot.descriptor["source"][
            "parent_manifest_sha256"
        ],
        "phase_counts": dict(sorted(phase_counts.items())),
        "joint_class_counts": dict(sorted(joint_counts.items())),
        "microlensing_peak_quality": dict(sorted(peak_quality.items())),
        "views_per_parent": {
            "minimum": min(len(records) for records in parents.values()),
            "maximum": max(len(records) for records in parents.values()),
            "mean": float(np.mean([len(records) for records in parents.values()])),
        },
        "periodicity": {
            "high_confidence_view_counts": dict(sorted(view_periodic.items())),
            "high_confidence_view_fractions": {
                name: view_periodic[name] / count for name, count in sorted(view_totals.items())
            },
            "high_confidence_parent_counts": dict(sorted(parent_periodic.items())),
            "high_confidence_parent_fractions": {
                name: parent_periodic[name] / count
                for name, count in sorted(parent_totals.items())
            },
            "microlensing_review_view_count": len(review_rows),
        },
        "integrity": {
            "cutoff_contract_violations": cutoff_violations,
            "parent_training_weight_violations": parent_weight_violations,
            "group_label_conflicts": sum(len(labels) > 1 for labels in group_labels.values()),
        },
        "config": snapshot.descriptor["source"]["config"],
    }
    report_path = root / "causal_view_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    review_path = root / "periodic_microlensing_review.csv"
    fields = (
        "parent_object_id",
        "view_object_id",
        "phase",
        "cutoff",
        "best_period_days",
        "power",
        "false_alarm_probability",
    )
    with review_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(review_rows, key=lambda row: str(row["view_object_id"])))
    finalization_files = (
        root / "dataset.json",
        root / "manifest.jsonl",
        report_path,
        review_path,
    )
    finalization = {
        "schema_version": "microeden.dataset-finalization.v1",
        "files": {path.name: sha256_file(path) for path in finalization_files},
    }
    (root / "finalization.json").write_text(
        json.dumps(finalization, indent=2, sort_keys=True) + "\n"
    )
    return report
