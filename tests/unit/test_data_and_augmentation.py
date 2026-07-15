from __future__ import annotations

import numpy as np

from microeden.augmentation import AugmentationConfig, augment_light_curve
from microeden.data import IrregularLightCurveDataset, collate_irregular_batch
from microeden.preprocessing import IrregularSequencePreprocessor


def test_variable_lengths_share_a_batch(make_example):
    preprocessor = IrregularSequencePreprocessor()
    sequences = [
        preprocessor(make_example(object_id="short", count=7)),
        preprocessor(make_example(object_id="long", count=19)),
    ]
    batch = collate_irregular_batch(sequences)

    assert batch.observations.shape == (2, 19, 5)
    assert batch.lengths.tolist() == [7, 19]
    assert batch.padding_mask[0, 7:].all()
    assert not batch.padding_mask[1].any()
    assert len(batch.observation_times[0]) == 7


def test_augmentation_preserves_minimum_observations(make_example):
    raw = make_example(count=30, span=700.0)
    config = AugmentationConfig(
        enabled=True,
        minimum_observations=10,
        truncation_probability=1.0,
        truncation_days=(50.0,),
        observation_dropout_probability=1.0,
        observation_keep_range=(0.01, 0.01),
        cadence_thinning_probability=1.0,
        cadence_keep_range=(0.01, 0.01),
        contiguous_gap_probability=1.0,
        contiguous_gap_days=(690.0, 690.0),
    )
    augmented = augment_light_curve(raw, config, np.random.default_rng(4))

    assert len(augmented.times) >= 10


def test_validation_and_test_never_augment(make_example):
    raw = make_example(count=30, span=700.0)
    config = AugmentationConfig(
        enabled=True,
        truncation_probability=1.0,
        truncation_days=(50.0,),
        observation_dropout_probability=0.0,
        cadence_thinning_probability=0.0,
        contiguous_gap_probability=0.0,
    )
    preprocessor = IrregularSequencePreprocessor()
    validation = IrregularLightCurveDataset(
        [raw], preprocessor, split="validation", augmentation=config
    )
    test = IrregularLightCurveDataset([raw], preprocessor, split="test", augmentation=config)

    assert validation[0].length == len(raw.times)
    assert test[0].length == len(raw.times)

