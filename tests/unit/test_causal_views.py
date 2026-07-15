from __future__ import annotations

import numpy as np

from microeden.causal_views import (
    CausalViewConfig,
    aggregate_joint_microlensing_probability,
    build_causal_views,
    estimate_microlensing_peak,
)
from microeden.contracts import LightCurveExample, MicrolensingClass


def _microlensing_example() -> LightCurveExample:
    times = np.arange(0.0, 121.0)
    values = 20.0 * np.exp(-0.5 * ((times - 80.0) / 10.0) ** 2)
    return LightCurveExample(
        object_id="mic",
        times=times,
        values=values,
        errors=np.full(len(times), 0.2),
        label=MicrolensingClass.MICROLENSING,
        metadata={"group_id": "parent-group"},
    )


def test_peak_estimate_and_views_cover_rising_and_post_peak_without_future_points():
    example = _microlensing_example()
    config = CausalViewConfig(include_periodicity=False)

    peak = estimate_microlensing_peak(example, config)
    views = build_causal_views(example, config)

    assert peak.quality
    assert abs(peak.peak_time - 80.0) < 8.0
    assert {view.metadata["microlensing_phase"] for view in views} == {
        "rising",
        "post_peak",
    }
    assert all(np.max(view.times) == view.window_end for view in views)
    assert all(np.all(view.times <= view.metadata["causal_cutoff"]) for view in views)
    assert all(view.metadata["group_id"] == "parent-group" for view in views)
    assert np.isclose(sum(view.metadata["parent_training_weight"] for view in views), 1.0)


def test_low_quality_microlensing_keeps_object_label_but_masks_phase():
    example = LightCurveExample(
        object_id="flat",
        times=np.arange(30.0),
        values=np.zeros(30),
        label=MicrolensingClass.MICROLENSING,
    )

    views = build_causal_views(example, CausalViewConfig(include_periodicity=False))

    assert len(views) == 1
    assert views[0].label == MicrolensingClass.MICROLENSING
    assert views[0].metadata["microlensing_phase"] == "unknown"
    assert not views[0].metadata["phase_loss_mask"]
    assert not views[0].metadata["joint_loss_mask"]


def test_non_mic_views_use_causal_prefixes_and_not_applicable_phase():
    example = LightCurveExample(
        object_id="variable",
        times=np.arange(100.0),
        values=np.sin(np.arange(100.0)),
        label=MicrolensingClass.VARIABLE_STAR,
    )

    views = build_causal_views(example, CausalViewConfig(include_periodicity=False))

    assert len(views) == 4
    assert len({len(view.times) for view in views}) == 4
    assert all(view.metadata["microlensing_phase"] == "not_applicable" for view in views)
    assert all(view.metadata["joint_loss_mask"] for view in views)


def test_joint_phase_probabilities_sum_to_microlensing_probability():
    probabilities = np.asarray([[0.2, 0.3, 0.1, 0.4]])
    result = aggregate_joint_microlensing_probability(probabilities)
    np.testing.assert_allclose(result, [0.5])
