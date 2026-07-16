# 0001: Keep microeden in a separate repository

- Status: accepted
- Date: 2026-07-15

## Context

MicroFind is an active operational pipeline with deployment-specific paths,
state, services, review tools, and historical research material. The new work
needs an independently testable and releasable ML package without changing that
pipeline during initial development.

## Decision

microeden is initialized as a sibling repository of MicroFind. No source files,
models, or datasets are moved during initialization.

MicroFind remains responsible for operational orchestration. microeden owns
reusable ML behavior and exposes it through explicit APIs. Integration uses a
thin external adapter and versioned classifier releases; microeden does not
import the operational application.

## Consequences

- The projects can have separate dependencies, CI, versions, and release cycles.
- microeden cannot accidentally import MicroFind by relative filesystem layout.
- Shared behavior must be extracted intentionally rather than copied indefinitely.
- Migration requires cross-repository compatibility tests and coordinated model
  release identifiers.
- An artifact backend and licensing must be selected before public release.
