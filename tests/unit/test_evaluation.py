from __future__ import annotations

import csv
import json

from microeden.evaluation import compare_with_legacy


def test_comparison_extracts_requested_cohorts(tmp_path):
    predictions = tmp_path / "predictions.csv"
    fields = [
        "object_id",
        "true_class",
        "predicted_class",
        "observed_span_days",
        "legacy_mic",
        "legacy_var",
        "legacy_gomi",
    ]
    rows = [
        {
            "object_id": "a",
            "true_class": "garbage_other",
            "predicted_class": "garbage_other",
            "observed_span_days": "300",
            "legacy_mic": "0.9",
            "legacy_var": "0.05",
            "legacy_gomi": "0.05",
        },
        {
            "object_id": "b",
            "true_class": "variable_star",
            "predicted_class": "microlensing",
            "observed_span_days": "120",
            "legacy_mic": "0.1",
            "legacy_var": "0.8",
            "legacy_gomi": "0.1",
        },
    ]
    with predictions.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    counts = compare_with_legacy(predictions, None, tmp_path / "comparison")

    assert counts["legacy_mic_new_garbage"] == 1
    assert counts["new_false_microlensing"] == 1
    assert counts["short_span_microlensing"] == 1
    summary = json.loads((tmp_path / "comparison" / "comparison_summary.json").read_text())
    assert summary == counts

