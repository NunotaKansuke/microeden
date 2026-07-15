"""Build an immutable leakage-safe causal-prefix training snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..causal_views import CausalViewConfig, finalize_causal_snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minimum-peak-score", type=float, default=8.0)
    parser.add_argument("--minimum-strong-nights", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    descriptor, report = finalize_causal_snapshot(
        args.parent_snapshot,
        args.output,
        CausalViewConfig(
            minimum_peak_score=args.minimum_peak_score,
            minimum_strong_nights=args.minimum_strong_nights,
        ),
    )
    print(f"snapshot: {descriptor}")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
