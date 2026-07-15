"""Export raw, labelled MicroFind light curves to an immutable MicroEden snapshot."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..adapters.microfind import (
    MicroFindExportConfig,
    exportable_legacy_examples,
    exportable_live_examples,
    issues_as_json,
)
from ..snapshot import write_snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New immutable snapshot directory")
    parser.add_argument("--database", type=Path, default=MicroFindExportConfig.database)
    parser.add_argument("--live-data-dir", type=Path, default=MicroFindExportConfig.live_data_dir)
    parser.add_argument("--captured-dir", type=Path, default=MicroFindExportConfig.captured_dir)
    parser.add_argument("--window-end", type=float)
    parser.add_argument("--legacy-label-csv", type=Path)
    parser.add_argument("--lightcurve-root", type=Path, action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.legacy_label_csv:
        if not args.lightcurve_root:
            raise SystemExit("--legacy-label-csv requires at least one --lightcurve-root")
        examples, issues = exportable_legacy_examples(
            args.legacy_label_csv, args.lightcurve_root
        )
        source = {"kind": "microfind_legacy_csv", "label_csv": str(args.legacy_label_csv)}
    else:
        config = MicroFindExportConfig(
            database=args.database,
            live_data_dir=args.live_data_dir,
            captured_dir=args.captured_dir,
            window_end=args.window_end,
        )
        examples, issues = exportable_live_examples(config)
        source = {"kind": "microfind_live_db", "database": str(args.database)}
    if not examples:
        raise SystemExit(f"no exportable light curves; issues={len(issues)}")
    descriptor = write_snapshot(examples, args.output, source=source)
    (args.output / "export_issues.json").write_text(issues_as_json(issues), encoding="utf-8")
    print(f"snapshot: {descriptor}")
    print(f"exported: {len(examples)}")
    print(f"issues: {len(issues)}")


if __name__ == "__main__":
    main()

