from __future__ import annotations

import numpy as np

from microeden.periodicity import (
    PeriodicityConfig,
    PeriodicPrefilterConfig,
    analyze_periodicity,
    periodic_prefilter_group,
)


def test_lomb_scargle_recovers_irregular_periodic_signal():
    rng = np.random.default_rng(12)
    times = np.sort(rng.uniform(0.0, 100.0, 300))
    values = 3.0 * np.sin(2.0 * np.pi * times / 5.0) + rng.normal(0.0, 0.1, len(times))
    result = analyze_periodicity(
        times,
        values,
        np.full(len(times), 0.1),
        PeriodicityConfig(frequency_count=1024),
    )

    assert result.valid
    assert abs(result.best_period_days - 5.0) < 0.15
    assert result.high_confidence_periodic
    assert len(result.features) == 7
    assert periodic_prefilter_group(result) is None
    assert (
        periodic_prefilter_group(result, PeriodicPrefilterConfig(enabled=True))
        == "variable_star"
    )


def test_periodicity_rejects_too_short_input_safely():
    result = analyze_periodicity(np.arange(5.0), np.ones(5))

    assert not result.valid
    assert not result.high_confidence_periodic
