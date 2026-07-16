from __future__ import annotations

import numpy as np

from microeden.image import ImageExample
from microeden.image_snapshot import ImageSnapshot, ImageSnapshotWriter


def test_image_snapshot_round_trip_and_checksum(tmp_path):
    root = tmp_path / "images"
    writer = ImageSnapshotWriter(root, class_names=("signal", "noise"))
    writer.add(
        ImageExample(
            "event-1",
            np.arange(25, dtype=np.float32).reshape(5, 5),
            label=0,
            metadata={"group_id": "event"},
        ),
        source_label="m",
    )
    writer.finalize()

    snapshot = ImageSnapshot(root, verify_checksums=True)
    loaded = snapshot.load(0)

    assert snapshot.descriptor["image_shape"] == [1, 5, 5]
    assert loaded.object_id == "event-1"
    assert loaded.pixels.shape == (1, 5, 5)
    assert loaded.metadata["group_id"] == "event"
