# Release and artifact policy

## Two kinds of release

`microeden` distinguishes:

1. a **package release**, which versions Python code and public API; and
2. a **classifier release**, which binds a model to preprocessing, classes,
   dataset provenance, predictions, metrics, and checksums.

A package tag does not imply that every classifier trained by that package is
scientifically accepted. A classifier result does not change the package API.

## Package versions

Versions follow semantic versioning. Alpha versions may change provisional
modules, but changes to the supported top-level API must be documented in
`CHANGELOG.md`.

Before creating a package tag:

1. update the package version and changelog;
2. run `ruff check .` and the full test suite;
3. build both sdist and wheel with `python -m build`;
4. install the wheel into a clean environment and import `microeden`;
5. verify that no data, credentials, model weights, or local paths entered the
   distribution;
6. create a signed or annotated Git tag.

## Classifier release contents

A model release directory contains at least:

```text
model.pt
training_config.json
metrics.json
environment.json
split_manifest.jsonl
validation_predictions.csv
test_predictions.csv
checksums.json
release.json
```

The surrounding classifier root also contains `classifier.json` and the
task-defined snapshot. Consumers load the classifier root when available.

`release.json` identifies the schema, model family, class order, source
snapshot, and snapshot manifest checksum. `checksums.json` protects the files
that determine inference and evaluation. Existing release directories are
immutable; retraining writes a new ID.

## Scientific promotion gates

A classifier may be technically valid without being suitable for a survey.
Promotion requires a documented decision covering:

- leakage-safe parent grouping and immutable split identity;
- class counts and label policy;
- per-class precision and recall, balanced accuracy, and ranking metrics;
- early/short-span performance;
- comparison with the current baseline on exactly the same holdout;
- cadence-only and other shortcut diagnostics;
- threshold choice under realistic live prevalence;
- domain-shift and calibration limitations;
- rollback model and release checksum.

Thresholds and survey routing policies are deployment configuration. They are
not silently embedded in the reusable classifier.

## Artifact storage

Raw survey data, generated snapshots, prediction tables, and model weights are
ignored by Git. Git tracks source, schemas, small configs, decisions, and
scientific summaries. Before sharing a classifier, use an artifact store that
can preserve immutable bytes and checksums without granting unintended access
to restricted survey data.

## Public repository checklist

- [x] BSD-3-Clause license selected and `LICENSE` added;
- [x] README and API docs match the release candidate code;
- [ ] CI passes on all supported Python versions after the first push;
- [x] sdist and wheel build successfully locally;
- [x] tracked-file secret and large-binary audit passes;
- [ ] data rights reviewed for every example and experiment summary;
- [x] release notes identify known scientific limitations.
