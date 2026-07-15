# Architecture direction

MicroEden is a reusable ML library. MicroFind is its first compatibility target,
not its internal architecture.

## Boundary

```text
MicroFind or another survey system
        |
        | telescope-specific adapter
        v
  MicroEden contracts
        |
        +-- preprocessing
        +-- models
        +-- evaluation
        +-- inference
        +-- release metadata
```

The core package must not assume paths such as `/prime02_1` or `/xion1`, access
live SQLite state, publish operational CSV files, or control services. Those are
adapter or application responsibilities.

## Package areas

- `contracts.py`: versioned inputs, predictions, label taxonomies, and checkpoint
  metadata.
- `preprocessing.py`: deterministic transformations shared by training and
  inference.
- `models/`: irregular GRU, Neural CDE, and cadence-only classifiers.
- `data.py`: variable-length datasets, masks, and collation.
- `snapshot.py`: immutable raw-observation datasets and checksums.
- `training.py`: split manifests, optimization, evaluation, and model releases.
- `evaluation.py`: metrics and scientific disagreement
  slices.
- `inference.py`: checkpoint loading and batch prediction without operational side
  effects.
- `adapters/`: integrations such as the read-only MicroFind exporter.

## Compatibility-first extraction

For each component migrated from MicroFind:

1. Record representative sanitized inputs and legacy outputs.
2. Define the contract, including shapes, units, missing-value behavior, class
   order, preprocessing version, and score direction.
3. Implement the component in MicroEden with unit tests.
4. Compare MicroEden and legacy output on frozen fixtures.
5. Integrate through a thin MicroFind adapter only after parity is demonstrated.

No operational file should be moved merely to make this package appear
complete.

## Implemented first vertical slice

The first new vertical slice targets light-curve classification rather than the
already useful cutout CNN. It contains a packed irregular-time GRU baseline and
a Neural CDE. This separates the benefit of removing GP extrapolation from the
benefit of continuous-time encoding.

The Neural CDE follows the observed-path encoding idea described in
[CausticFlow](https://arxiv.org/abs/2607.04955), but does not include its
normalizing flow, physical parameter inference, Neural RDE, or log-signature
compression. Control construction follows the
[torchcde interface](https://github.com/patrick-kidger/torchcde).
