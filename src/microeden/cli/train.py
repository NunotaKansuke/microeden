"""Train a MicroEden classifier and write an immutable model-release bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..training import load_training_config, train_release


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    release = train_release(args.snapshot, args.output, load_training_config(args.config))
    print(f"release: {release}")


if __name__ == "__main__":
    main()

