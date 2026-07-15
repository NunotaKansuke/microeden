from __future__ import annotations

import csv
import json

import numpy as np

from microeden.evaluation import (
    classification_metrics,
    compare_with_legacy,
    prediction_slice_metrics,
)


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


def test_prediction_metrics_are_sliced_by_observed_span():
    rows = []
    for object_id, true_class, span in (
        ("short-m", "microlensing", 100.0),
        ("short-v", "variable_star", 200.0),
        ("long-g", "garbage_other", 201.0),
    ):
        row = {
            "object_id": object_id,
            "true_class": true_class,
            "observed_span_days": span,
            "probability_microlensing": 0.05,
            "probability_variable_star": 0.05,
            "probability_garbage_other": 0.05,
        }
        row[f"probability_{true_class}"] = 0.9
        rows.append(row)

    metrics = prediction_slice_metrics(rows)

    assert metrics["observed_span_le_200_days"]["count"] == 2
    assert metrics["observed_span_gt_200_days"]["count"] == 1
    assert metrics["observed_span_le_200_days"]["accuracy"] == 1.0


def test_metrics_accept_task_defined_classes():
    metrics = classification_metrics(
        [0, 1, 2, 3],
        np.eye(4),
        ("rise", "post", "variable", "garbage"),
    )

    assert metrics["accuracy"] == 1.0
    assert set(metrics["per_class"]) == {"rise", "post", "variable", "garbage"}
