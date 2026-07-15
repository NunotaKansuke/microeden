"""Compare MicroEden predictions with the legacy GP plus RNN output."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..evaluation import compare_with_legacy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_predictions", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--legacy-predictions", type=Path)
    args = parser.parse_args()
    counts = compare_with_legacy(
        args.new_predictions, args.legacy_predictions, args.output_dir
    )
    for name, count in counts.items():
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()

