"""Export raw, labelled MicroFind light curves to an immutable MicroEden snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ..adapters.microfind import (
    MicroFindExportConfig,
    exportable_legacy_examples,
    exportable_live_examples,
    issues_as_json,
)
from ..deduplication import DuplicateConfig, deduplicate_examples, duplicate_report_json
from ..snapshot import write_snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New immutable snapshot directory")
    parser.add_argument("--database", type=Path, default=MicroFindExportConfig.database)
    parser.add_argument("--live-data-dir", type=Path, default=MicroFindExportConfig.live_data_dir)
    parser.add_argument("--captured-dir", type=Path, default=MicroFindExportConfig.captured_dir)
    parser.add_argument("--window-end", type=float)
    parser.add_argument(
        "--labeled-before",
        help="Exclusive local date cutoff (YYYY-MM-DD), interpreted in --timezone",
    )
    parser.add_argument("--timezone", default="Africa/Johannesburg")
    parser.add_argument("--manual-events-only", action="store_true")
    parser.add_argument("--labels", nargs="+", default=["m", "mm", "v", "g", "o"])
    parser.add_argument("--read-workers", type=int, default=16)
    parser.add_argument("--recover-diprod", action="store_true")
    parser.add_argument("--diprod-dir", type=Path, default=MicroFindExportConfig.diprod_dir)
    parser.add_argument("--diprod-workers", type=int, default=4)
    parser.add_argument("--legacy-label-csv", type=Path)
    parser.add_argument("--lightcurve-root", type=Path, action="append", default=[])
    parser.add_argument(
        "--deduplicate", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--duplicate-correlation", type=float, default=0.995)
    parser.add_argument("--duplicate-rmse", type=float, default=0.15)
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
        labeled_before = None
        if args.labeled_before:
            cutoff = datetime.strptime(args.labeled_before, "%Y-%m-%d").replace(
                tzinfo=ZoneInfo(args.timezone)
            )
            labeled_before = cutoff.timestamp()
        config = MicroFindExportConfig(
            database=args.database,
            live_data_dir=args.live_data_dir,
            captured_dir=args.captured_dir,
            window_end=args.window_end,
            labeled_before=labeled_before,
            manual_events_only=args.manual_events_only,
            labels=tuple(args.labels),
            read_workers=args.read_workers,
            recover_diprod=args.recover_diprod,
            diprod_dir=args.diprod_dir,
            diprod_workers=args.diprod_workers,
        )
        examples, issues = exportable_live_examples(config)
        source = {
            "kind": "microfind_live_db",
            "database": str(args.database),
            "labeled_before": args.labeled_before,
            "timezone": args.timezone,
            "manual_events_only": args.manual_events_only,
            "labels": args.labels,
        }
    if not examples:
        raise SystemExit(f"no exportable light curves; issues={len(issues)}")
    duplicate_report = None
    if args.deduplicate:
        raw_examples = [example for example, _ in examples]
        source_labels = {example.object_id: source_label for example, source_label in examples}
        deduplicated, duplicate_report = deduplicate_examples(
            raw_examples,
            DuplicateConfig(
                correlation_threshold=args.duplicate_correlation,
                normalized_rmse_threshold=args.duplicate_rmse,
            ),
        )
        examples = [(example, source_labels[example.object_id]) for example in deduplicated]
    descriptor = write_snapshot(examples, args.output, source=source)
    (args.output / "export_issues.json").write_text(issues_as_json(issues), encoding="utf-8")
    if duplicate_report is not None:
        (args.output / "duplicate_report.json").write_text(
            duplicate_report_json(duplicate_report), encoding="utf-8"
        )
    print(f"snapshot: {descriptor}")
    print(f"exported: {len(examples)}")
    print(f"issues: {len(issues)}")


if __name__ == "__main__":
    main()
