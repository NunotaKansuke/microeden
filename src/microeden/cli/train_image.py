"""Train a task-defined CNN from an immutable MicroEden image snapshot."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..image_training import load_image_training_config, train_image_release


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    release = train_image_release(
        args.snapshot, args.output, load_image_training_config(args.config)
    )
    print(f"release: {release}")


if __name__ == "__main__":
    main()
