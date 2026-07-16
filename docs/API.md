# Public API

## Stability boundary

The supported alpha API is the set of names exported by `microeden.__all__`.
Import these names from `microeden`, not from their implementation modules:

```python
from microeden import LightCurveExample, TaskSpec, load_classifier
```

Modules below `microeden.models`, snapshot writers, training internals, and
survey adapters are public source but provisional API. They may change between
alpha releases when a documented contract or scientific correctness requires
it.

The project follows semantic versioning:

- patch releases fix behavior without intentionally changing supported inputs;
- minor releases may add supported names and artifact readers;
- major releases may remove or change supported API;
- before `1.0`, an incompatible alpha change is permitted but must be recorded
  in `CHANGELOG.md` and accompanied by a migration note.

Serialized dataset and model schemas have their own explicit version strings.
Package version and artifact schema version are related but not interchangeable.

## Supported names

### Input and task contracts

- `LightCurveExample`: one raw irregular light curve for inference.
- `ImageExample`: one image cutout for inference.
- `LabeledLightCurve`, `LabeledImage`: labelled builder inputs.
- `ClassificationGroup`, `TaskSpec`, `load_task_spec`: application label and
  output taxonomy.
- `PreprocessingConfig`: deterministic observed-only preprocessing settings.

Arrays are NumPy-compatible. Light-curve `times`, `values`, and optional
`errors` are one-dimensional and equal in length. Time units must be internally
consistent with configuration values such as `window_days`; current presets
assume days. Values may be fluxes or magnitudes only if training and inference
use the same convention.

### Training

- `MicroEdenToolkit`: high-level builder with a device and seed policy.
- `fit_light_curve_classifier`, `fit_image_classifier`: functional builder API.
- `TrainingConfig`, `ImageTrainingConfig`: serializable training settings.
- `default_light_curve_training_config`, `default_image_training_config`:
  hardware-aware defaults.
- `LightCurveModel`: supported light-curve model selector.

Builder calls write a new directory and reject a non-empty destination. They
return `ClassifierArtifact`; `artifact.load()` opens the completed classifier.

### Loading and prediction

- `load_classifier`: load a task-defined classifier artifact.
- `TrainedClassifier`: classifier metadata plus `predict()`.
- `ClassifierArtifact`: paths and task metadata produced by a builder.

`TrainedClassifier.predict()` returns one dictionary per input, in input order.
Every record contains:

```text
object_id
predicted_class
probability_<class-name>  # one for every ordered class
```

Light-curve records additionally report observation count, observed span,
maximum gap, and coverage. Task probability aggregates are added as additional
`probability_<aggregate-name>` keys. `classifier.class_names` is the canonical
probability order.

## Error behavior

Contract violations raise `ValueError` with object context where possible.
Missing files raise `FileNotFoundError`. Optional model families raise an
actionable `ImportError` when their extra is not installed. Explicitly
requesting an unavailable device raises instead of silently changing hardware.

Loading verifies the model checkpoint checksum and rejects unsupported release
schemas. Artifact directories should still be treated as trusted local inputs;
PyTorch checkpoint loading is not a sandbox for untrusted files.

## Artifact compatibility

The portable unit is the classifier root containing `classifier.json`, its
dataset descriptor, and its model release—not a bare `.pt` file. Readers reject
unknown major schema identifiers. New readers should remain able to load prior
schemas until a removal is announced in the changelog.

See [Release and artifact policy](RELEASES.md) for the required files and
promotion checks.

## Telescope adapters

`microeden.adapters` is intentionally outside the stable core surface. An
adapter may know a survey schema or operational label policy, but it must emit
core contracts and must not make the core package depend on a live filesystem,
database, or service manager.
