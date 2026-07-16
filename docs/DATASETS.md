# Dataset snapshots

## Why raw observations are preserved

The historical MicroFind `train/*/data.npz` files contain 200-point interpolated
arrays. They remain useful for reproducing the legacy GP-plus-RNN model, but
they cannot train the observed-only models because the original cadence and
unobserved intervals are no longer distinguishable.

microeden snapshots therefore preserve one compressed file per object with:

- original observation times;
- measured flux or magnitude;
- photometric error, including explicit missing values;
- optional band IDs;
- stable three-class label and original source label;
- window end and provenance metadata.

`manifest.jsonl` identifies every object and includes a SHA-256 checksum.
`dataset.json` checksums the manifest and records label counts and source
provenance. A finalized snapshot is immutable.

## Versioned MicroFind label policy

Label semantics changed when image-quality review was introduced in July 2026.
Training exports must therefore declare a cutoff and a label policy; labels from
opposite sides of that boundary must not be pooled.

The first observed-only experiment uses the latest **manual** label event for
each object strictly before `2026-07-01 00:00 Africa/Johannesburg`:

| MicroFind label | microeden class |
| --- | --- |
| `m`, `mm` | `microlensing` |
| `v` | `variable_star` |
| `g` | `garbage_other` |
| `o`, `u`, every other label | excluded |

The original label is retained. In particular, `mm` can later be excluded or
treated as weak supervision without reconstructing the export.

After the cutoff, `g` means that the image itself is bad and the former broad
`gomi` meaning moved to `other`. That newer taxonomy requires a separate
dataset contract and is not silently remapped by this experiment.

## Live capture

The MicroFind integration creates a durable capture job in the same database
transaction as every human label. A dedicated worker writes the raw light
curve and records its checksum, observation count, label event, classifier
release, probabilities, and statistics. Captures are written beneath:

```text
/prime02_1/AlertData/live/labeled_lightcurves/<source-label>/
```

Cleanup cannot delete a labelled source curve until capture status is `done`.
Failed captures are retried. If the extracted live array is already missing,
the worker can stream the target object from its original compressed `diprod`
file without reconstructing GP interpolation. Existing labels can be queued for
the same process.

These paths and job tables are MicroFind deployment details. The reusable
microeden API consumes the resulting raw arrays or immutable snapshots and does
not control the live service.

## Pre-July 2026 training snapshot

```bash
microeden-export-microfind artifacts/datasets/pre-2026-07-manual-v2 \
  --labeled-before 2026-07-01 \
  --timezone Africa/Johannesburg \
  --manual-events-only \
  --labels m mm v g \
  --recover-diprod
```

The adapter opens SQLite read-only. It selects the latest eligible manual event
before the cutoff, then obtains raw observations from live arrays or performs a
targeted streaming recovery from historical `diprod` files. Recovery never
turns the legacy 200-point GP/grid arrays into observed data.

The exporter performs exact and conservative near-duplicate detection. Similar
curves may have different point counts: candidate matching aligns only their
overlapping observed interval for the duplicate audit. It does not create model
inputs. A duplicate group with conflicting labels is excluded; otherwise the
best finite representative is retained. The stable `group_id` also prevents a
group from crossing train, validation, and test splits.

Create the finalized causal-prefix training artifact without changing the raw
parent snapshot:

```bash
microeden-build-causal-views \
  artifacts/datasets/pre-2026-07-manual-v2 \
  artifacts/datasets/pre-2026-07-causal-v1
```

Each derived record ends on a real observation and contains no later row.
Microlensing records carry conditional rising/post-peak targets when the robust
peak proxy passes QA; uncertain phase is masked without discarding the human
object label. Periodicity is calculated independently on each prefix.

## Historical labels

Legacy label CSV files can be rejoined to pre-extracted raw `.npy` files:

```bash
microeden-export-microfind artifacts/datasets/legacy-20251103 \
  --legacy-label-csv ../MicroFind/train/20251103/label_final.csv \
  --lightcurve-root /path/to/raw/lightcurves
```

The importer deliberately refuses to treat fixed-grid `X_train/E_train` arrays
as raw observations. Labels whose raw observations cannot be found are reported
rather than silently dropped.

Raw datasets and snapshots are excluded from Git. Before production training,
select an immutable artifact backend and register snapshot checksums there.
