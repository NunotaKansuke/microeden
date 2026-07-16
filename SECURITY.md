# Security policy

## Supported versions

Only the latest source on `main` is supported during the alpha period.

## Reporting a vulnerability

Do not open a public issue for a vulnerability that could expose credentials,
restricted survey data, or unsafe artifact-loading behavior. Use GitHub's
private vulnerability reporting for this repository. If private reporting is
not enabled, contact the repository owner privately through their GitHub
profile before disclosing details.

Include the affected version or commit, reproduction steps, impact, and any
known mitigation. Please avoid attaching real credentials or restricted data.

## Model and data files

Treat checkpoints and datasets from unknown sources as untrusted. A checksum
detects accidental or unauthorized byte changes but does not make a malicious
PyTorch checkpoint safe to load. Run third-party artifacts only in an isolated
environment and confirm their provenance.
