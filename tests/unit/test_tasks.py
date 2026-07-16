from __future__ import annotations

import numpy as np
import pytest

from microeden.tasks import (
    PRIME_JOINT_PHASE_TASK,
    ClassificationGroup,
    TaskSpec,
    load_task_spec,
)


def test_task_spec_maps_arbitrary_source_labels_and_aggregates_probabilities():
    task = TaskSpec(
        name="custom",
        groups=(
            ClassificationGroup("signal", ("a", "b")),
            ClassificationGroup("noise", ("x",)),
        ),
        probability_aggregates={"interesting": ("signal",)},
    )

    assert task.encode("b") == 0
    assert task.encode("unknown") is None
    np.testing.assert_allclose(
        task.aggregate_probabilities(np.asarray([[0.7, 0.3]]))["interesting"], [0.7]
    )
    np.testing.assert_allclose(
        PRIME_JOINT_PHASE_TASK.aggregate_probabilities(
            np.asarray([[0.2, 0.3, 0.1, 0.4]])
        )["microlensing"],
        [0.5],
    )


def test_task_spec_rejects_overlapping_source_labels():
    with pytest.raises(ValueError, match="only one group"):
        TaskSpec(
            name="bad",
            groups=(
                ClassificationGroup("one", ("same",)),
                ClassificationGroup("two", ("same",)),
            ),
        )


def test_task_spec_rejects_aggregate_name_that_overwrites_a_class():
    with pytest.raises(ValueError, match="conflicts"):
        TaskSpec(
            name="bad-aggregate",
            groups=(ClassificationGroup("signal", ("s",)),),
            probability_aggregates={"signal": ("signal",)},
        )


def test_task_spec_round_trips_through_json(tmp_path):
    path = tmp_path / "task.json"
    path.write_text(__import__("json").dumps(PRIME_JOINT_PHASE_TASK.as_dict()))

    loaded = load_task_spec(path)

    assert loaded == PRIME_JOINT_PHASE_TASK
