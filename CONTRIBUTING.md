# Contributing

`microeden` is in alpha development. Keep changes small, tested, and
independent of a particular production filesystem.

## Setup

```bash
git clone https://github.com/NunotaKansuke/microeden.git
cd microeden
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,train,cde,periodic]'
```

Before submitting a change:

```bash
ruff check .
pytest
python -m build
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

Imports documented in `microeden.__all__` are the supported API. Changes to
that surface require tests, documentation, and a changelog entry. Internal
module changes should preserve serialized schema readers or include an explicit
migration.

Pull requests should explain the scientific or engineering reason, identify
changed contracts, list verification performed, and call out any data leakage,
calibration, or deployment implications.
