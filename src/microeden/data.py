"""Datasets and variable-length batching."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .augmentation import AugmentationConfig, augment_light_curve
from .contracts import LightCurveExample, PreparedSequence
from .preprocessing import IrregularSequencePreprocessor


@dataclass
class IrregularBatch:
    observations: torch.Tensor
    lengths: torch.Tensor
    padding_mask: torch.Tensor
    labels: torch.Tensor
    global_features: torch.Tensor
    object_ids: tuple[str, ...]
    observation_times: tuple[torch.Tensor, ...]
    band_ids: torch.Tensor
    metadata: tuple[dict, ...]

    def to(
        self, device: torch.device | str, *, non_blocking: bool = False
    ) -> IrregularBatch:
        return IrregularBatch(
            observations=self.observations.to(device, non_blocking=non_blocking),
            lengths=self.lengths.to(device, non_blocking=non_blocking),
            padding_mask=self.padding_mask.to(device, non_blocking=non_blocking),
            labels=self.labels.to(device, non_blocking=non_blocking),
            global_features=self.global_features.to(device, non_blocking=non_blocking),
            object_ids=self.object_ids,
            observation_times=tuple(
                value.to(device, non_blocking=non_blocking)
                for value in self.observation_times
            ),
            band_ids=self.band_ids.to(device, non_blocking=non_blocking),
            metadata=self.metadata,
        )


class IrregularLightCurveDataset(Dataset[PreparedSequence]):
    def __init__(
        self,
        examples: Sequence[LightCurveExample],
        preprocessor: IrregularSequencePreprocessor,
        *,
        split: str,
        augmentation: AugmentationConfig | None = None,
        seed: int = 0,
    ) -> None:
        if split not in {"train", "validation", "test", "inference"}:
            raise ValueError(f"unknown split: {split}")
        self.examples = list(examples)
        self.preprocessor = preprocessor
        self.split = split
        self.augmentation = augmentation or AugmentationConfig(enabled=False)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.examples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> PreparedSequence:
        example = self.examples[index]
        if self.split == "train" and self.augmentation.enabled:
            seed = np.random.SeedSequence([self.seed, self.epoch, int(index)])
            example = augment_light_curve(example, self.augmentation, np.random.default_rng(seed))
        return self.preprocessor(example)


def collate_irregular_batch(sequences: Sequence[PreparedSequence]) -> IrregularBatch:
    if not sequences:
        raise ValueError("cannot collate an empty batch")
    feature_count = sequences[0].observations.shape[1]
    global_count = sequences[0].global_features.shape[0]
    if any(sequence.observations.shape[1] != feature_count for sequence in sequences):
        raise ValueError("all sequences must have the same observation features")
    if any(sequence.global_features.shape[0] != global_count for sequence in sequences):
        raise ValueError("all sequences must have the same global features")

    observations_list = [
        torch.as_tensor(item.observations, dtype=torch.float32) for item in sequences
    ]
    band_list = [torch.as_tensor(item.band_ids, dtype=torch.long) for item in sequences]
    lengths = torch.as_tensor([len(item.observations) for item in sequences], dtype=torch.long)
    observations = pad_sequence(observations_list, batch_first=True, padding_value=0.0)
    band_ids = pad_sequence(band_list, batch_first=True, padding_value=0)
    steps = torch.arange(observations.shape[1]).unsqueeze(0)
    padding_mask = steps >= lengths.unsqueeze(1)
    labels = torch.as_tensor(
        [-1 if item.label is None else int(item.label) for item in sequences], dtype=torch.long
    )
    global_features = torch.as_tensor(
        np.stack([item.global_features for item in sequences]), dtype=torch.float32
    )
    return IrregularBatch(
        observations=observations,
        lengths=lengths,
        padding_mask=padding_mask,
        labels=labels,
        global_features=global_features,
        object_ids=tuple(item.object_id for item in sequences),
        observation_times=tuple(
            torch.as_tensor(item.observation_times, dtype=torch.float64) for item in sequences
        ),
        band_ids=band_ids,
        metadata=tuple(dict(item.metadata) for item in sequences),
    )
