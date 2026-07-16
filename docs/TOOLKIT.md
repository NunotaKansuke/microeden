# Classifier toolkit

MicroEden exposes the same build lifecycle for irregular light curves and
images:

```text
labelled examples + TaskSpec
  -> validated immutable snapshot
  -> parent-group train/validation/test split
  -> modality-specific preprocessing and augmentation
  -> weighted training with early stopping
  -> portable model release, predictions, metrics, environment, checksums
```

## Define a task

Source labels are survey/application concerns. A task maps them to model output
groups:

```python
from microeden.tasks import ClassificationGroup, TaskSpec

task = TaskSpec(
    name="my_microlensing_task",
    groups=(
        ClassificationGroup("microlensing", ("m", "mm")),
        ClassificationGroup("variable", ("v",)),
        ClassificationGroup("other", ("g", "o")),
    ),
)
```

The number and names of groups are carried by the dataset, model, checkpoint,
prediction records, and metrics. They are not fixed by the GRU, CDE, or CNN.

An optional aggregate can combine model outputs. For a joint phase task:

```python
probability_aggregates={
    "microlensing": ("microlensing_rising", "microlensing_post_peak")
}
```

Loaded toolkit classifiers add `probability_microlensing` automatically.

## Train from labelled light curves

```python
import numpy as np
from microeden import LabeledLightCurve, MicroEdenToolkit

curves = [
    LabeledLightCurve(
        object_id="survey/object-1",
        times=np.asarray([...]),
        values=np.asarray([...]),
        errors=np.asarray([...]),
        source_label="m",
        group_id="physical-object-1",
    ),
    # At least three independent groups per output class are required.
]

toolkit = MicroEdenToolkit(device="auto", seed=20260715)
gru = toolkit.fit_light_curves(curves, task, "artifacts/my-gru", model="gru")
cde = toolkit.fit_light_curves(curves, task, "artifacts/my-cde", model="neural_cde")
```

Both models receive only observed points. They use the same input validation,
group split, class weighting, release format, and inference records. Neural CDE
requires the `cde` optional dependency.

## Train from labelled images

```python
from microeden import LabeledImage

images = [
    LabeledImage(
        object_id="survey/cutout-1",
        pixels=cutout,
        source_label="g",
        group_id="physical-object-1",
    ),
]

cnn = toolkit.fit_images(images, image_task, "artifacts/my-cnn")
```

Images may be `[H,W]`, `[C,H,W]`, or `[H,W,C]`, but every example in a
snapshot must have the same canonical shape. MicroEden never silently resizes
an image. The default normalization is per-channel median/MAD with clipping at
12 robust standard deviations. D4 rotations/reflections are training-only and
require square images.

The CNN retains the operational PRIME architecture (32/64 convolutional
channels, batch normalization, adaptive pooling). It generalizes the old
one-logit garbage rejection head to any number of task classes. The helper
`convert_prime_binary_state_dict` converts the old binary head to two logits
with exactly equivalent probabilities.

For the existing PRIME image policy use:

- task: `configs/tasks/prime_cutout_quality.json`
- training config: `configs/prime_cutout_cnn.json`

Only `non_garbage_image` receives eight-way augmentation in this compatibility
preset, matching the current operational trainer.

## Load and predict

```python
from microeden import load_classifier
from microeden.image import ImageExample

classifier = load_classifier("artifacts/my-cnn")
records = classifier.predict([ImageExample("new-object", pixels)], device="auto")
```

The classifier root, rather than a bare weights file, is the portable artifact.
It contains the task taxonomy and points to the checksummed modality release.

## CPU and accelerator behavior

`device="auto"` chooses CUDA, then Apple MPS, then CPU. Explicit `cpu`, `cuda`,
and `mps` requests fail clearly if unavailable rather than silently changing
device.

- CPU remains a fully supported reference path and is used by CI.
- CUDA uses pinned input memory. Image CNN training also uses automatic mixed
  precision.
- GRU benefits substantially from CUDA for large datasets.
- Neural CDE can use CUDA, but its current per-object integration loop limits
  accelerator utilization. Mixed precision is intentionally disabled for CDE
  to protect ODE solver stability.
- Checkpoints store CPU tensors for portability and can be loaded on a different
  backend from the one used for training.

Device choice changes performance, not the dataset or label contract. Separate
CPU/GPU runs can still differ numerically, so release metadata records the
resolved backend and device name.
