from __future__ import annotations

from dataclasses import replace

import torch

from microeden.data import collate_irregular_batch
from microeden.models import GRUConfig, IrregularGRUClassifier
from microeden.preprocessing import IrregularSequencePreprocessor


def test_gru_output_shape_for_variable_lengths(make_example):
    preprocessor = IrregularSequencePreprocessor()
    batch = collate_irregular_batch(
        [preprocessor(make_example(count=6)), preprocessor(make_example(count=13))]
    )
    model = IrregularGRUClassifier(GRUConfig(hidden_channels=16, dropout=0.0))

    assert model(batch).shape == (2, 3)


def test_gru_does_not_process_padding(make_example):
    preprocessor = IrregularSequencePreprocessor()
    batch = collate_irregular_batch(
        [preprocessor(make_example(count=5)), preprocessor(make_example(count=11))]
    )
    model = IrregularGRUClassifier(GRUConfig(hidden_channels=16, dropout=0.0)).eval()
    with torch.no_grad():
        original = model(batch)
        changed_observations = batch.observations.clone()
        changed_observations[0, 5:] = 1e6
        changed = model(replace(batch, observations=changed_observations))

    torch.testing.assert_close(original[0], changed[0])

