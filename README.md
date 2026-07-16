# MicroEden

MicroEden is a machine-learning toolkit for discovering and classifying
microlensing events.

The project is intentionally separate from the operational MicroFind pipeline.
MicroEden will own reusable ML contracts, preprocessing, models, evaluation,
and inference APIs. Telescope-specific ingestion, live databases, review UIs,
and service management remain outside this repository.

## Status

MicroEden is in alpha development. It implements a task-defined classifier
builder for observed-only light curves and image cutouts, an irregular-time
GRU, a Neural CDE, a compact CNN, a cadence-only diagnostic, immutable training
snapshots, portable model releases, and legacy-comparison reports. No new
light-curve model has yet passed scientific acceptance gates or replaced the
current MicroFind model.

## Intended scope

```text
observations or extracted features
  -> validated model input
  -> versioned preprocessing
  -> microlensing model(s)
  -> calibrated predictions
  -> evaluation and provenance metadata
```

MicroEden is intended to provide:

- stable Python APIs for training and inference;
- explicit input, output, label, and checkpoint contracts;
- reproducible dataset manifests and experiment configurations;
- leakage-aware evaluation for astronomical time series and images;
- model-release metadata suitable for offline and live deployment;
- telescope-specific adapters without coupling the core package to one
  operational filesystem or database.

It will not own:

- watching PRIME production directories;
- operational SQLite state and CSV publication;
- systemd services;
- the human-review web application;
- raw or redistribution-restricted survey data.

## Repository layout

```text
src/microeden/       installable Python package
tests/               automated tests
docs/                architecture and decisions
```

The current implementation never creates a 700-day regular grid. Every model
receives only real observation rows within the configured window.

## High-level Python API

```python
from microeden import LabeledImage, LabeledLightCurve, MicroEdenToolkit
from microeden.tasks import ClassificationGroup, TaskSpec

task = TaskSpec(
    name="three_class",
    groups=(
        ClassificationGroup("microlensing", ("m", "mm")),
        ClassificationGroup("variable", ("v",)),
        ClassificationGroup("other", ("g",)),
    ),
)

toolkit = MicroEdenToolkit(device="auto")
gru = toolkit.fit_light_curves(curves, task, "artifacts/gru", model="gru")
cde = toolkit.fit_light_curves(curves, task, "artifacts/cde", model="neural_cde")
cnn = toolkit.fit_images(images, image_task, "artifacts/cnn")
```

The builder validates labels and shapes, creates a checksummed dataset, keeps
parent groups on one side of the split, balances class loss, trains with early
stopping, and writes a reloadable classifier artifact. See the
[classifier toolkit guide](docs/TOOLKIT.md).

## Development

Create a virtual environment, then install the package in editable mode with
development tools:

```bash
python -m pip install -e '.[dev,train,cde]'
pytest
```

Export the labels and raw light curves currently available to MicroFind:

```bash
microeden-export-microfind artifacts/datasets/live-YYYYMMDD
```

Train the observed-only GRU baseline:

```bash
microeden-train \
  artifacts/datasets/live-YYYYMMDD \
  artifacts/models/gru-YYYYMMDD \
  --config configs/irregular_gru.json
```

Train the Neural CDE by replacing the config with `configs/neural_cde.json`.
The linear control path is the default. See [dataset storage](docs/DATASETS.md)
and [model behavior](docs/MODELS.md) before using real data.

Train a prebuilt image snapshot with:

```bash
microeden-train-image \
  artifacts/datasets/images-v1 \
  artifacts/models/cnn-v1 \
  --config configs/prime_cutout_cnn.json
```

## Model and data artifacts

Raw data, checkpoints, and experiment outputs are excluded from ordinary Git.
A model release must eventually pair immutable weights with committed config,
dataset/split manifests, metrics, environment information, and checksums. The
artifact backend (Git LFS, DVC/object storage, or a model registry) remains an
explicit pre-migration decision.

## License and release status

No license has been selected. Until one is added, the project is not ready for
public distribution or external reuse.
