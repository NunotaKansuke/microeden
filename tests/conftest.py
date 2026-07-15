from __future__ import annotations

import numpy as np
import pytest

from microeden.contracts import LightCurveExample


@pytest.fixture
def make_example():
    def factory(
        object_id: str = "object-1",
        count: int = 20,
        span: float = 200.0,
        label: int = 0,
        errors: np.ndarray | None = None,
    ) -> LightCurveExample:
        times = 60_000.0 + np.linspace(0.0, span, count) ** 1.01
        times = 60_000.0 + (times - 60_000.0) * span / (times[-1] - times[0])
        values = 1000.0 + 20.0 * np.sin(np.linspace(0.0, 3.0, count))
        if errors is None:
            errors = np.full(count, 5.0)
        return LightCurveExample(
            object_id=object_id,
            times=times,
            values=values,
            errors=errors,
            label=label,
            window_end=float(times[-1]),
        )

    return factory

