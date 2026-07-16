# microeden

[![CI](https://github.com/NunotaKansuke/microeden/actions/workflows/ci.yml/badge.svg)](https://github.com/NunotaKansuke/microeden/actions/workflows/ci.yml)

`microeden` is an alpha-stage Python toolkit for building reproducible
microlensing classifiers from irregular light curves and image cutouts.

It keeps real observation times intact: the light-curve models never create a
regular grid, never extrapolate into unobserved dates, and never use a Gaussian
process as model input.

## What it provides

- immutable, checksummed light-curve and image snapshots;
- parent-group train/validation/test splits that prevent related objects from
  crossing evaluation boundaries;
- an observed-only GRU and Neural CDE for irregular time series;
- a compact task-defined CNN for image cutouts;
- cadence and Lomb--Scargle periodicity features computed only from observed
  samples;
- weighted training, early stopping, prediction tables, metrics, and portable
  release bundles;
- telescope adapters kept outside the reusable core API.

`microeden` owns ML contracts, preprocessing, models, evaluation, and
inference. Operational directory watching, live databases, review interfaces,
and service management belong to applications such as MicroFind.

## Project status

The package version is `0.1.0a0`. APIs explicitly exported from
`microeden.__all__` are the supported alpha API; other modules remain
provisional until the first stable release.

The observed-only GRU has completed a fixed historical evaluation. Neural CDE
evaluation is in progress. Results describe the documented dataset and do not
by themselves establish performance for another survey or live class
prevalence. See [the experiment record](docs/experiments/pre-2026-07-v1.md).

## Installation

Create a virtual environment and install the core package:

```bash
python -m pip install -e .
```

Install the extras needed for development and all current model families:

```bash
python -m pip install -e '.[dev,train,cde,periodic]'
```

Python 3.10 or newer and PyTorch 2.2 or newer are required. Neural CDE support
uses the optional `torchcde` dependency; periodicity features use `astropy`.

## Python API

Define an application label taxonomy and train from raw observed light curves:

```python
import numpy as np

from microeden import (
    ClassificationGroup,
    LabeledLightCurve,
    MicroEdenToolkit,
    TaskSpec,
)

task = TaskSpec(
    name="three_class",
    groups=(
        ClassificationGroup("microlensing", ("m", "mm")),
        ClassificationGroup("variable_star", ("v",)),
        ClassificationGroup("garbage_other", ("g",)),
    ),
)

curves = [
    LabeledLightCurve(
        object_id="survey/object-1",
        times=np.asarray([1.0, 2.5, 8.0, 10.0, 14.0, 21.0, 34.0, 55.0]),
        values=np.asarray([100.0, 104.0, 101.0, 106.0, 112.0, 108.0, 103.0, 101.0]),
        errors=np.asarray([2.0, 2.1, 2.0, 2.2, 2.4, 2.3, 2.1, 2.0]),
        source_label="m",
        group_id="physical-object-1",
    ),
    # Real training requires enough independent parent groups in every class.
]

toolkit = MicroEdenToolkit(device="auto", seed=20260715)
artifact = toolkit.fit_light_curves(
    curves,
    task,
    "artifacts/my-gru",
    model="gru",
)
classifier = artifact.load()
```

Load a completed artifact and predict raw, irregular observations:

```python
from microeden import LightCurveExample, load_classifier

classifier = load_classifier("artifacts/my-gru")
records = classifier.predict(
    [
        LightCurveExample(
            object_id="survey/new-object",
            times=times,
            values=values,
            errors=errors,
        )
    ]
)
print(classifier.class_names)
print(records[0]["probability_microlensing"])
```

The full supported surface and compatibility policy are documented in
[Public API](docs/API.md). The end-to-end builder is described in
[Classifier toolkit](docs/TOOLKIT.md).

## Command-line workflows

Train a model from an immutable snapshot:

```bash
microeden-train \
  artifacts/datasets/example-v1 \
  artifacts/models/gru-v1 \
  --config configs/irregular_gru.json
```

Run a release on another checksummed snapshot:

```bash
microeden-predict \
  artifacts/models/gru-v1 \
  artifacts/datasets/example-v1 \
  predictions.csv
```

Available commands also export MicroFind data, build leakage-safe causal
views, train image models, and compare releases with legacy predictions.

## Documentation

- [Public API and compatibility](docs/API.md)
- [Classifier toolkit](docs/TOOLKIT.md)
- [Dataset and leakage contracts](docs/DATASETS.md)
- [Model behavior](docs/MODELS.md)
- [Architecture boundary](docs/ARCHITECTURE.md)
- [Release and artifact policy](docs/RELEASES.md)
- [Historical experiment record](docs/experiments/pre-2026-07-v1.md)
- [Citation metadata](CITATION.cff)

## Development

```bash
ruff check .
pytest
python -m build
```

See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Do not
commit survey data, model weights, credentials, local databases, or generated
experiment directories.

## Data and model artifacts

Raw observations, snapshots, checkpoints, and run outputs are intentionally
excluded from Git. A portable release contains checksummed model weights,
configuration, split provenance, predictions, metrics, and environment
metadata. Git tracks code, schemas, configs, and scientific records—not
redistribution-restricted survey data.

## License

`microeden` is distributed under the
[BSD 3-Clause License](LICENSE).
