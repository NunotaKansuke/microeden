from __future__ import annotations

import numpy as np

from microeden.contracts import LightCurveExample, PreprocessingConfig
from microeden.periodicity import PERIODICITY_FEATURE_NAMES
from microeden.preprocessing import IrregularSequencePreprocessor, compute_area_features


def test_200_day_series_is_not_extrapolated_to_700_days(make_example):
    raw = make_example(count=17, span=200.0)
    prepared = IrregularSequencePreprocessor()(raw)

    assert prepared.length == 17
    assert np.array_equal(prepared.observation_times, raw.times)
    relative_time = prepared.observations[:, 2]
    assert relative_time.min() >= -200.0 / 700.0 - 1e-6
    assert relative_time.max() == 0.0


def test_times_are_sorted_strictly_and_duplicates_are_observed_only():
    example = LightCurveExample(
        object_id="duplicates",
        times=np.array([10.0, 8.0, 8.0, 9.0]),
        values=np.array([2.0, 1.0, 1.2, 1.5]),
        errors=np.array([0.2, 0.1, 0.2, 0.1]),
        window_end=10.0,
    )
    prepared = IrregularSequencePreprocessor()(example)

    assert np.array_equal(prepared.observation_times, [8.0, 9.0, 10.0])
    assert np.all(np.diff(prepared.observation_times) > 0)


def test_gap_is_present_in_sequence_input():
    example = LightCurveExample(
        object_id="gap",
        times=np.array([0.0, 1.0, 101.0, 102.0]),
        values=np.array([0.0, 1.0, 2.0, 1.0]),
        errors=np.ones(4),
        window_end=102.0,
    )
    prepared = IrregularSequencePreprocessor()(example)

    log_delta = prepared.observations[:, 3]
    assert log_delta[2] > log_delta[1]
    assert prepared.metadata["maximum_gap_days"] == 100.0


def test_invalid_errors_are_finite_and_marked_missing(make_example):
    errors = np.array([np.nan, np.inf, 0.0, -1.0, 1e100, 2.0])
    raw = make_example(count=len(errors), errors=errors)
    prepared = IrregularSequencePreprocessor()(raw)

    assert np.isfinite(prepared.observations).all()
    assert np.array_equal(prepared.observations[:4, 4], np.ones(4))
    assert np.all(prepared.observations[:4, 1] >= 2.0)
    assert prepared.observations[4, 1] == 20.0


def test_missing_error_column_is_not_treated_as_high_precision(make_example):
    raw = make_example(count=8)
    raw = LightCurveExample(
        object_id=raw.object_id,
        times=raw.times,
        values=raw.values,
        errors=None,
        label=raw.label,
        window_end=raw.window_end,
    )
    prepared = IrregularSequencePreprocessor()(raw)

    assert np.all(prepared.observations[:, 4] == 1.0)
    assert np.all(prepared.observations[:, 1] == 2.0)


def test_area_excludes_large_gap():
    config = PreprocessingConfig(area_max_gap_days=10.0)
    times = np.array([0.0, 1.0, 101.0, 102.0])
    residuals = np.ones(4)
    features = compute_area_features(times, residuals, config)

    assert np.isclose(features[0], 2.0 / 700.0)


def test_stored_periodicity_features_can_be_added_to_global_features(make_example):
    raw = make_example(count=20)
    features = tuple(np.linspace(0.1, 0.7, len(PERIODICITY_FEATURE_NAMES)))
    raw = LightCurveExample(
        object_id=raw.object_id,
        times=raw.times,
        values=raw.values,
        errors=raw.errors,
        label=raw.label,
        window_end=raw.window_end,
        metadata={"periodicity": {"features": features}},
    )

    prepared = IrregularSequencePreprocessor(
        PreprocessingConfig(include_periodicity_features=True)
    )(raw)

    assert prepared.global_feature_names[-7:] == PERIODICITY_FEATURE_NAMES
    np.testing.assert_allclose(prepared.global_features[-7:], features)
