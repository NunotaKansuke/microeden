from __future__ import annotations

import numpy as np

from microeden.image import ImageExample
from microeden.image_inference import predict_image_snapshot
from microeden.image_training import ImageTrainingConfig
from microeden.tasks import ClassificationGroup, TaskSpec
from microeden.toolkit import (
    LabeledImage,
    LabeledLightCurve,
    MicroEdenToolkit,
    default_light_curve_training_config,
    load_classifier,
)
from microeden.training import TrainingConfig


def _binary_task() -> TaskSpec:
    return TaskSpec(
        name="binary",
        groups=(
            ClassificationGroup("signal", ("s",)),
            ClassificationGroup("noise", ("n",)),
        ),
        probability_aggregates={"interesting": ("signal",)},
    )


def test_toolkit_trains_and_reloads_generic_image_classifier(tmp_path):
    rng = np.random.default_rng(9)
    examples = []
    for label, source in enumerate(("s", "n")):
        for index in range(5):
            pixels = rng.normal(0, 0.1, (9, 9))
            pixels[4, 4 if label == 0 else 1] += 5
            examples.append(
                LabeledImage(
                    object_id=f"{source}-{index}",
                    pixels=pixels,
                    source_label=source,
                )
            )
    config = ImageTrainingConfig(
        model={"input_channels": 1, "base_channels": 4, "num_classes": 2, "dropout": 0.0},
        augment_classes=(),
        epochs=1,
        batch_size=4,
        patience=1,
        train_fraction=0.6,
        validation_fraction=0.2,
        device="cpu",
        mixed_precision=False,
    )

    artifact = MicroEdenToolkit(device="cpu").fit_images(
        examples, _binary_task(), tmp_path / "image-run", config=config
    )
    predictions = predict_image_snapshot(
        artifact.release.parent, artifact.snapshot.parent, device="cpu"
    )
    loaded = load_classifier(artifact.root)
    aggregate_predictions = loaded.predict(
        [ImageExample("new", examples[0].pixels)], device="cpu"
    )

    assert artifact.release.exists()
    assert (artifact.root / "classifier.json").exists()
    assert len(predictions) == len(examples)
    assert {"probability_signal", "probability_noise"} <= set(predictions[0])
    assert "probability_interesting" in aggregate_predictions[0]


def test_toolkit_trains_light_curve_gru_from_source_labels(tmp_path):
    curves = []
    for label, source in enumerate(("m", "v", "g")):
        for index in range(4):
            times = np.linspace(0, 30, 10 + index)
            curves.append(
                LabeledLightCurve(
                    object_id=f"{source}-{index}",
                    times=times,
                    values=np.sin(times / 5) + label,
                    errors=np.full(len(times), 0.1),
                    source_label=source,
                )
            )
    task = TaskSpec(
        name="three",
        groups=(
            ClassificationGroup("mic", ("m",)),
            ClassificationGroup("var", ("v",)),
            ClassificationGroup("garbage", ("g",)),
        ),
    )
    config = TrainingConfig(
        model_type="gru",
        model={
            "input_channels": 5,
            "hidden_channels": 4,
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
        train_fraction=0.5,
        validation_fraction=0.25,
        device="cpu",
    )

    artifact = MicroEdenToolkit(device="cpu").fit_light_curves(
        curves, task, tmp_path / "curve-run", model="gru", config=config
    )

    assert artifact.release.exists()
    assert (artifact.root / "dataset" / "dataset.json").exists()


def test_auto_config_supports_gru_and_neural_cde_on_cpu():
    gru = default_light_curve_training_config("gru", num_classes=5, device="cpu")
    cde = default_light_curve_training_config(
        "neural_cde", num_classes=5, device="cpu"
    )

    assert gru.model["num_classes"] == 5
    assert gru.model["hidden_channels"] == 64
    assert cde.model["num_classes"] == 5
    assert cde.model["hidden_channels"] == 32
    assert cde.model["interpolation"] == "linear"
