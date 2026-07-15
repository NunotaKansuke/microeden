# Observed-only classifiers

## Shared input contract

After filtering to the configured 700-day window, observations are sorted and
duplicate timestamps are combined. No row is added outside or inside the
observed sequence. The default per-point channels are:

```text
normalized_flux
normalized_photometric_error
relative_time
normalized_log_delta_time
error_missing
```

Relative time is `(time - window_end) / 700`. Thus a 200-day series occupies
only approximately `[-0.286, 0]`. Missing or invalid errors receive a
conservative finite value plus a missingness mask; they never become zero-error
observations.

Median/MAD normalization is the default. `FluxNormalizer` is a replaceable
interface for a future domain-specific baseline estimator. Photometric error is
scaled by the same flux scale.

## Global features

Cadence features include count, observed span, median/mean cadence, maximum gap,
coverage, last-observation gap, median error, and count of gaps of at least 100
days. They can be disabled. `CadenceMLPClassifier` uses only these features to
measure shortcut learning.

Optional area features use trapezoids between observed neighbors. Intervals
larger than the configured threshold are excluded. No spline or GP value is
used to bridge a gap.

## Irregular-time GRU

`IrregularGRUClassifier` receives padded batches but uses
`pack_padded_sequence`; padding does not update the hidden state. The final
hidden state is optionally concatenated with global features and mapped to
three logits.

## Neural CDE

`NeuralCDEClassifier` builds one control per object and integrates exactly from
that control's first knot to its last knot. This simple per-object execution is
semantically safe for variable lengths; length bucketing is a later performance
optimization.

Linear interpolation plus fixed-step RK4 is the default. Cubic Hermite with
backward differences is selectable. Both are restricted to the supplied
observations. Linear is preferred initially to avoid cubic curvature across
large seasonal gaps.

## Augmentation

Only the training split can apply random truncation, point dropout, cadence
thinning, and contiguous gaps. Every operation is rejected if it would violate
the configured minimum observation count. Validation, test, and inference
ignore augmentation even if an enabled config is supplied.

## Release contents

Training writes a new directory containing the checkpoint, preprocessing and
model config, immutable split manifest, validation/test predictions, metrics,
environment versions, and SHA-256 checksums. Promotion to MicroFind is not part
of training.

Use `microeden-compare` to extract these cohorts:

- legacy microlensing → new garbage;
- legacy microlensing → new variable;
- new false microlensing;
- new microlensing with at most 200 observed days.

