from __future__ import annotations

import pytest
import torch

from microeden.data import collate_irregular_batch
from microeden.models import CDEConfig, NeuralCDEClassifier
from microeden.models.cde import build_control_path
from microeden.preprocessing import IrregularSequencePreprocessor

torchcde = pytest.importorskip("torchcde")


@pytest.mark.parametrize("interpolation", ["linear", "cubic_hermite"])
def test_cde_output_shape_for_variable_lengths(make_example, interpolation):
    preprocessor = IrregularSequencePreprocessor()
    batch = collate_irregular_batch(
        [preprocessor(make_example(count=5)), preprocessor(make_example(count=9))]
    )
    model = NeuralCDEClassifier(
        CDEConfig(
            hidden_channels=12,
            vector_field_hidden_channels=12,
            interpolation=interpolation,
            dropout=0.0,
        )
    )

    assert model(batch).shape == (2, 3)


def test_control_contains_only_supplied_observations(make_example):
    prepared = IrregularSequencePreprocessor()(make_example(count=7, span=200.0))
    observations = torch.as_tensor(prepared.observations).unsqueeze(0)
    control = build_control_path(observations, "linear")

    assert len(control.grid_points) == prepared.length
    assert control.interval.tolist() == [0.0, float(prepared.length - 1)]
    recovered = control.evaluate(control.grid_points)
    torch.testing.assert_close(recovered, observations)
