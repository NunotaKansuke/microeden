# 0001: Keep MicroEden in a separate repository

- Status: accepted
- Date: 2026-07-15

## Context

MicroFind is an active operational pipeline with deployment-specific paths,
state, services, review tools, and historical research material. The new work
needs an independently testable and releasable ML package without changing that
pipeline during initial development.

## Decision

MicroEden is initialized as a sibling repository of MicroFind. No source files,
models, or datasets are moved during initialization.

MicroFind remains responsible for operational orchestration. MicroEden will own
reusable ML behavior and expose it through explicit APIs. A future integration
will use a thin adapter and parity tests.

## Consequences

- The projects can have separate dependencies, CI, versions, and release cycles.
- MicroEden cannot accidentally import MicroFind by relative filesystem layout.
- Shared behavior must be extracted intentionally rather than copied indefinitely.
- Migration requires cross-repository compatibility tests and coordinated model
  release identifiers.
- An artifact backend and licensing must be selected before public release.

