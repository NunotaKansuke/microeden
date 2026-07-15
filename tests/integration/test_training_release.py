from __future__ import annotations

from dataclasses import replace

from microeden.inference import predict_snapshot
from microeden.snapshot import DatasetSnapshotWriter
from microeden.training import TrainingConfig, train_release


def test_gru_training_writes_loadable_release(tmp_path, make_example):
    snapshot_root = tmp_path / "snapshot"
    writer = DatasetSnapshotWriter(snapshot_root, source={"kind": "integration_test"})
    for label, source_label in enumerate(("m", "v", "g")):
        for index in range(6):
            example = make_example(
                object_id=f"class-{label}-{index}",
                count=8 + index,
                span=80.0 + index * 10,
                label=label,
            )
            writer.add(
                replace(example, values=example.values + label * 20),
                source_label=source_label,
            )
    writer.finalize()
    config = TrainingConfig(
        model_type="gru",
        model={
            "input_channels": 5,
            "hidden_channels": 8,
            "num_layers": 1,
            "dropout": 0.0,
            "num_classes": 3,
            "global_feature_channels": 9,
            "use_global_features": True,
        },
        preprocessing={"minimum_observations": 3},
        augmentation={"enabled": False},
        epochs=1,
        batch_size=4,
        patience=1,
        device="cpu",
    )
    release_dir = tmp_path / "release"

    release_path = train_release(snapshot_root, release_dir, config)
    predictions = predict_snapshot(release_dir, snapshot_root, batch_size=5)

    assert release_path.exists()
    assert (release_dir / "model.pt").exists()
    assert (release_dir / "split_manifest.jsonl").exists()
    assert (release_dir / "metrics.json").exists()
    assert len(predictions) == 18
    assert set(predictions[0]) >= {
        "object_id",
        "predicted_class",
        "observed_span_days",
        "maximum_gap_days",
        "coverage_fraction",
    }


def test_training_and_inference_support_task_defined_four_classes(tmp_path, make_example):
    snapshot_root = tmp_path / "snapshot"
    classes = ("rising", "post_peak", "variable", "garbage")
    writer = DatasetSnapshotWriter(snapshot_root, class_names=classes)
    for label in range(4):
        for index in range(4):
            writer.add(
                make_example(
                    object_id=f"class-{label}-{index}",
                    count=8,
                    label=label,
                ),
                source_label=str(label),
            )
    writer.finalize()
    config = TrainingConfig(
        model_type="cadence_mlp",
        model={
            "input_channels": 9,
            "hidden_channels": 8,
            "num_classes": 4,
            "dropout": 0.0,
        },
        preprocessing={"minimum_observations": 3},
        augmentation={"enabled": False},
        epochs=1,
        batch_size=4,
        patience=1,
        train_fraction=0.5,
        validation_fraction=0.25,
        device="cpu",
    )
    release_dir = tmp_path / "release"

    train_release(snapshot_root, release_dir, config)
    predictions = predict_snapshot(release_dir, snapshot_root, batch_size=4)

    assert len(predictions) == 16
    assert {f"probability_{name}" for name in classes} <= set(predictions[0])
