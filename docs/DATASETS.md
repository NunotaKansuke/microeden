# Dataset snapshots

## Why raw observations are preserved

The historical MicroFind `train/*/data.npz` files contain 200-point interpolated
arrays. They remain useful for reproducing the legacy GP-plus-RNN model, but
they cannot train the observed-only models because the original cadence and
unobserved intervals are no longer distinguishable.

MicroEden snapshots therefore preserve one compressed file per object with:

- original observation times;
- measured flux or magnitude;
- photometric error, including explicit missing values;
- optional band IDs;
- stable three-class label and original source label;
- window end and provenance metadata.

`manifest.jsonl` identifies every object and includes a SHA-256 checksum.
`dataset.json` checksums the manifest and records label counts and source
provenance. A finalized snapshot is immutable.

## MicroFind label mapping

| MicroFind label | MicroEden class |
| --- | --- |
| `m`, `mm` | `microlensing` |
| `v` | `variable_star` |
| `g`, `o` | `garbage_other` |
| `u` | excluded |

The original label is retained. In particular, `mm` can later be excluded or
treated as weak supervision without reconstructing the export.

## Live capture

MicroFind now archives the raw light curve asynchronously when the app applies a
final label. Captures are written beneath:

```text
/prime02_1/AlertData/live/labeled_lightcurves/<source-label>/
```

This protects new labels from later live-data cleanup. The application process
must be restarted through its normal deployment procedure before this new code
becomes active. Existing labels are exported from any still-available live
arrays; missing objects are listed in `export_issues.json`.

## Current labels

```bash
microeden-export-microfind artifacts/datasets/live-20260715
```

The adapter opens SQLite read-only and queries only `human_labels`. It avoids a
large unindexed join against the operational `lightcurves` table.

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

