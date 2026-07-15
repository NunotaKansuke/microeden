from __future__ import annotations

import json

import numpy as np

from microeden.snapshot import DatasetSnapshot, DatasetSnapshotWriter


def test_snapshot_round_trip_and_checksums(tmp_path, make_example):
    root = tmp_path / "snapshot"
    writer = DatasetSnapshotWriter(root, source={"kind": "test"})
    raw = make_example(object_id="run/field/chip/id", count=11)
    writer.add(raw, source_label="m")
    writer.finalize()

    snapshot = DatasetSnapshot(root, verify_checksums=True)
    loaded = snapshot.load(0)
    assert len(snapshot) == 1
    assert loaded.object_id == raw.object_id
    assert np.array_equal(loaded.times, raw.times)
    assert np.array_equal(loaded.values, raw.values)
    descriptor = json.loads((root / "dataset.json").read_text())
    assert descriptor["class_counts"] == {"microlensing": 1}


def test_snapshot_rejects_duplicate_object_ids(tmp_path, make_example):
    writer = DatasetSnapshotWriter(tmp_path / "snapshot")
    example = make_example(object_id="same")
    writer.add(example, source_label="m")

    try:
        writer.add(example, source_label="m")
    except ValueError as error:
        assert "duplicate object_id" in str(error)
    else:
        raise AssertionError("duplicate object ID was accepted")


def test_snapshot_supports_task_defined_class_names(tmp_path, make_example):
    root = tmp_path / "snapshot"
    writer = DatasetSnapshotWriter(
        root, class_names=("rising", "post_peak", "variable", "garbage")
    )
    writer.add(make_example(object_id="phase", label=3), source_label="g")
    writer.finalize()

    snapshot = DatasetSnapshot(root)

    assert snapshot.descriptor["classes"] == [
        "rising",
        "post_peak",
        "variable",
        "garbage",
    ]
    assert snapshot.records[0]["class_name"] == "garbage"
