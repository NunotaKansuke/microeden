# Contributing

MicroEden is in its initial extraction phase. Keep changes small, tested, and
independent of a particular production filesystem.

Before submitting a change:

```bash
ruff check .
pytest
```

New ML behavior should include:

- an explicit input/output contract;
- tests for malformed and missing inputs;
- training/inference preprocessing parity;
- deterministic fixture-based comparison where practical;
- documentation of data provenance and leakage controls.

Do not commit raw survey data, credentials, model weights, or generated
experiment directories. Do not copy code from MicroFind without first recording
the legacy behavior it must preserve.

