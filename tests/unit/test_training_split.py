from __future__ import annotations

from dataclasses import replace

from microeden.training import stratified_split_indices


def test_split_keeps_groups_together(make_example):
    examples = []
    for label in range(3):
        for group in range(4):
            for member in range(2):
                example = make_example(
                    object_id=f"label-{label}-group-{group}-member-{member}", label=label
                )
                examples.append(replace(example, metadata={"group_id": f"{label}-{group}"}))

    splits = stratified_split_indices(
        examples, train_fraction=0.5, validation_fraction=0.25, seed=8
    )
    group_to_split = {}
    for split, indices in splits.items():
        for index in indices:
            group_id = examples[index].metadata["group_id"]
            assert group_id not in group_to_split or group_to_split[group_id] == split
            group_to_split[group_id] = split

