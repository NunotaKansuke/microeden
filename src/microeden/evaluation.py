"""Evaluation, prediction records, and legacy-model comparisons."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .contracts import CLASS_NAMES
from .data import IrregularBatch


def classification_metrics(
    labels: Sequence[int],
    probabilities: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    class_names = tuple(class_names)
    labels_array = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(class_names):
        raise ValueError(
            f"probabilities must have shape [objects, {len(class_names)}]"
        )
    predictions = probabilities.argmax(axis=1)
    confusion = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    for target, prediction in zip(labels_array, predictions, strict=True):
        confusion[int(target), int(prediction)] += 1
    per_class = {}
    recalls = []
    for index, name in enumerate(class_names):
        true_positive = int(confusion[index, index])
        support = int(confusion[index].sum())
        predicted_count = int(confusion[:, index].sum())
        recall = true_positive / support if support else None
        precision = true_positive / predicted_count if predicted_count else None
        if recall is not None:
            recalls.append(recall)
        per_class[name] = {
            "support": support,
            "precision": precision,
            "recall": recall,
        }
    metrics: dict[str, Any] = {
        "count": int(len(labels_array)),
        "accuracy": float(np.mean(predictions == labels_array)) if len(labels_array) else None,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
    }
    try:
        if set(labels_array.tolist()) != set(range(len(class_names))):
            raise ValueError("ranking metrics require every class")
        from sklearn.metrics import average_precision_score, roc_auc_score

        one_hot = np.eye(len(class_names))[labels_array]
        metrics["macro_roc_auc_ovr"] = float(
            roc_auc_score(one_hot, probabilities, average="macro", multi_class="ovr")
        )
        metrics["macro_average_precision"] = float(
            average_precision_score(one_hot, probabilities, average="macro")
        )
    except (ImportError, ValueError):
        metrics["macro_roc_auc_ovr"] = None
        metrics["macro_average_precision"] = None
    return metrics


def batch_prediction_records(
    batch: IrregularBatch,
    logits: torch.Tensor,
    class_names: Sequence[str] = CLASS_NAMES,
) -> list[dict[str, Any]]:
    class_names = tuple(class_names)
    if logits.shape[-1] != len(class_names):
        raise ValueError("logit count does not match configured classes")
    probabilities = torch.softmax(logits.detach(), dim=-1).cpu().numpy()
    records = []
    for index, object_id in enumerate(batch.object_ids):
        metadata = batch.metadata[index]
        prediction = int(np.argmax(probabilities[index]))
        record = {
            "object_id": object_id,
            "true_class": (
                "" if int(batch.labels[index]) < 0 else class_names[int(batch.labels[index])]
            ),
            "predicted_class": class_names[prediction],
            **{
                f"probability_{name}": float(probabilities[index, class_index])
                for class_index, name in enumerate(class_names)
            },
            "observed_span_days": float(metadata.get("observed_span_days", np.nan)),
            "observation_count": int(metadata.get("observation_count", batch.lengths[index])),
            "maximum_gap_days": float(metadata.get("maximum_gap_days", np.nan)),
            "coverage_fraction": float(metadata.get("coverage_fraction", np.nan)),
        }
        legacy = metadata.get("legacy_probabilities", {})
        for name in ("mic", "var", "gomi"):
            record[f"legacy_{name}"] = legacy.get(name, "")
        records.append(record)
    return records


def prediction_slice_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    short_span_days: float = 200.0,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, dict[str, Any]]:
    """Measure performance on short and long observed spans separately."""

    class_names = tuple(class_names)
    class_indices = {name: index for index, name in enumerate(class_names)}
    slices: dict[str, list[Mapping[str, Any]]] = {
        f"observed_span_le_{short_span_days:g}_days": [],
        f"observed_span_gt_{short_span_days:g}_days": [],
    }
    for record in records:
        span = float(record["observed_span_days"])
        key = (
            f"observed_span_le_{short_span_days:g}_days"
            if span <= short_span_days
            else f"observed_span_gt_{short_span_days:g}_days"
        )
        slices[key].append(record)

    result = {}
    for name, selected in slices.items():
        labels = [class_indices[str(record["true_class"])] for record in selected]
        probabilities = np.asarray(
            [
                [float(record[f"probability_{class_name}"]) for class_name in class_names]
                for record in selected
            ],
            dtype=np.float64,
        ).reshape((-1, len(class_names)))
        result[name] = classification_metrics(labels, probabilities, class_names)
    return result


def write_prediction_csv(records: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    records = list(records)
    if not records:
        raise ValueError("cannot write empty predictions")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def _legacy_class(row: Mapping[str, str]) -> str:
    candidates = {
        "microlensing": float(row.get("mic", row.get("legacy_mic", 0)) or 0),
        "variable_star": float(row.get("var", row.get("legacy_var", 0)) or 0),
        "garbage_other": float(row.get("gomi", row.get("legacy_gomi", 0)) or 0),
    }
    return max(candidates, key=candidates.get)


def compare_with_legacy(
    new_predictions: str | Path,
    legacy_predictions: str | Path | None,
    output_dir: str | Path,
) -> dict[str, int]:
    """Extract scientifically useful disagreement cohorts as separate CSV files."""

    with Path(new_predictions).open(newline="", encoding="utf-8") as handle:
        new_rows = list(csv.DictReader(handle))
    legacy_by_id: dict[str, Mapping[str, str]] = {}
    if legacy_predictions is not None:
        with Path(legacy_predictions).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                object_id = row.get("object_id")
                if not object_id and all(name in row for name in ("run", "field", "chip", "id")):
                    object_id = (
                        f"{row['run']}/GB{int(float(row['field']))}/"
                        f"H/{int(float(row['chip']))}/{int(float(row['id']))}"
                    )
                if object_id:
                    legacy_by_id[object_id] = row

    cohorts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in new_rows:
        legacy = legacy_by_id.get(row["object_id"])
        legacy_class = _legacy_class(legacy) if legacy else _legacy_class(row)
        new_class = row["predicted_class"]
        combined = dict(row)
        combined["legacy_predicted_class"] = legacy_class
        if legacy_class == "microlensing" and new_class == "garbage_other":
            cohorts["legacy_mic_new_garbage"].append(combined)
        if legacy_class == "microlensing" and new_class == "variable_star":
            cohorts["legacy_mic_new_variable"].append(combined)
        if new_class == "microlensing" and row.get("true_class") not in {"", "microlensing"}:
            cohorts["new_false_microlensing"].append(combined)
        try:
            span = float(row["observed_span_days"])
        except (KeyError, TypeError, ValueError):
            span = float("inf")
        if new_class == "microlensing" and span <= 200.0:
            cohorts["short_span_microlensing"].append(combined)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in (
        "legacy_mic_new_garbage",
        "legacy_mic_new_variable",
        "new_false_microlensing",
        "short_span_microlensing",
    ):
        rows = cohorts[name]
        counts[name] = len(rows)
        if rows:
            write_prediction_csv(rows, output_dir / f"{name}.csv")
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return counts
