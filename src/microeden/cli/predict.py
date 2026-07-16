"""Run a microeden model release on a dataset snapshot."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..evaluation import write_prediction_csv
from ..inference import predict_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    records = predict_snapshot(
        args.release,
        args.snapshot,
        batch_size=args.batch_size,
        device=args.device,
    )
    write_prediction_csv(records, args.output)
    print(f"predictions: {args.output} ({len(records)})")


if __name__ == "__main__":
    main()

