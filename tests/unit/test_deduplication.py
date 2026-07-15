from __future__ import annotations

from dataclasses import replace

import numpy as np

from microeden.deduplication import DuplicateConfig, deduplicate_examples


def _with_position(example, *, x, y):
    return replace(
        example,
        metadata={"field": 1, "chip": 2, "x": x, "y": y, "sn": 100.0},
    )


def test_exact_duplicate_is_removed(make_example):
    first = _with_position(make_example(object_id="a", count=12), x=10, y=10)
    second = replace(first, object_id="b")

    kept, report = deduplicate_examples([first, second])

    assert len(kept) == 1
    assert report["exact_pair_count"] == 1
    assert report["removed_count"] == 1


def test_different_length_near_duplicate_is_removed(make_example):
    first = _with_position(make_example(object_id="a", count=30), x=10, y=10)
    selection = np.arange(0, 30, 2)
    second = replace(
        first,
        object_id="b",
        times=first.times[selection],
        values=first.values[selection] * 2.0 + 50.0,
        errors=first.errors[selection],
        metadata={"field": 1, "chip": 2, "x": 11, "y": 11, "sn": 90.0},
    )
    config = DuplicateConfig(correlation_threshold=0.99, normalized_rmse_threshold=0.25)

    kept, report = deduplicate_examples([first, second], config)

    assert len(kept) == 1
    assert report["near_pair_count"] == 1


def test_similar_curves_with_conflicting_labels_are_excluded(make_example):
    first = _with_position(make_example(object_id="a", count=20, label=0), x=10, y=10)
    second = replace(first, object_id="b", label=1)

    kept, report = deduplicate_examples([first, second])

    assert not kept
    assert report["conflicting_group_count"] == 1

