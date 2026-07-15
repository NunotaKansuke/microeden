"""Read-only adapter from MicroFind labels to MicroEden raw snapshots."""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import LightCurveExample, MicrolensingClass

MICROFIND_LABEL_MAP = {
    "m": MicrolensingClass.MICROLENSING,
    "mm": MicrolensingClass.MICROLENSING,
    "v": MicrolensingClass.VARIABLE_STAR,
    "g": MicrolensingClass.GARBAGE_OTHER,
    "o": MicrolensingClass.GARBAGE_OTHER,
}
NPY_NAME = re.compile(
    r"^(?P<run>.+)-GB(?P<field>\d+)-H-(?P<chip>\d+)-(?P<id>\d+)-.*\.npy$"
)


def microfind_object_id(row: Mapping[str, Any]) -> str:
    return f"{row['run']}/GB{int(row['field'])}/H/{int(row['chip'])}/{int(row['id'])}"


def captured_filename(row: Mapping[str, Any]) -> str:
    return (
        f"{row['run']}-GB{int(row['field'])}-H-{int(row['chip'])}-"
        f"{int(row['id'])}-{int(float(row['x']))}-{int(float(row['y']))}.npz"
    )


def map_microfind_label(label: str) -> int:
    try:
        return int(MICROFIND_LABEL_MAP[str(label)])
    except KeyError as error:
        raise ValueError(f"unsupported MicroFind label: {label}") from error


def load_lightcurve(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if {"times", "values", "errors"}.issubset(data.files):
                bands = np.asarray(data["band_ids"]) if "band_ids" in data.files else None
                return (
                    np.asarray(data["times"], dtype=np.float64),
                    np.asarray(data["values"], dtype=np.float64),
                    np.asarray(data["errors"], dtype=np.float64),
                    bands,
                )
            raise ValueError(f"unsupported captured npz schema: {path}")
    data = np.asarray(np.load(path, allow_pickle=False))
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"expected [observation, column] light curve: {path}")
    errors = data[:, 2] if data.shape[1] >= 3 else np.full(len(data), np.nan)
    return data[:, 0], data[:, 1], errors, None


@dataclass(frozen=True)
class MicroFindExportConfig:
    database: Path = Path("/prime02_1/AlertData/live/state.sqlite3")
    live_data_dir: Path = Path("/prime02_1/AlertData/live/data")
    captured_dir: Path = Path("/prime02_1/AlertData/live/labeled_lightcurves")
    window_end: float | None = None


@dataclass(frozen=True)
class ExportIssue:
    object_id: str
    reason: str
    source_label: str


def _open_readonly(database: Path) -> sqlite3.Connection:
    uri = f"file:{database.resolve()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA busy_timeout=10000")
    return connection


def current_label_rows(database: Path) -> list[dict[str, Any]]:
    connection = _open_readonly(database)
    try:
        rows = connection.execute(
            """
            SELECT h.run, h.field, h.chip, h.id, h.x, h.y, h.label,
                   h.username, h.labeled_at, h.mic, h.var, h.gomi,
                   h.sn, h.Heff, h.pe
            FROM human_labels h
            WHERE h.label IN ('m', 'mm', 'v', 'g', 'o')
            ORDER BY h.run, h.field, h.chip, h.id
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def _candidate_paths(row: Mapping[str, Any], config: MicroFindExportConfig) -> list[Path]:
    label = str(row["label"])
    candidates = [config.captured_dir / label / captured_filename(row)]
    if row.get("file_path"):
        candidates.append(Path(str(row["file_path"])))
    candidates.append(
        config.live_data_dir
        / (
            f"{row['run']}-GB{int(row['field'])}-H-{int(row['chip'])}-"
            f"{int(row['id'])}-{int(float(row['x']))}-{int(float(row['y']))}.npy"
        )
    )
    return list(dict.fromkeys(candidates))


def exportable_live_examples(
    config: MicroFindExportConfig,
) -> tuple[list[tuple[LightCurveExample, str]], list[ExportIssue]]:
    examples: list[tuple[LightCurveExample, str]] = []
    issues: list[ExportIssue] = []
    for row in current_label_rows(config.database):
        object_id = microfind_object_id(row)
        source_label = str(row["label"])
        path = next(
            (candidate for candidate in _candidate_paths(row, config) if candidate.exists()),
            None,
        )
        if path is None:
            issues.append(ExportIssue(object_id, "light_curve_missing", source_label))
            continue
        try:
            times, values, errors, bands = load_lightcurve(path)
        except (OSError, ValueError, KeyError) as error:
            issues.append(
                ExportIssue(object_id, f"unreadable:{type(error).__name__}", source_label)
            )
            continue
        metadata = {
            "source": "microfind_live_label",
            "source_label": source_label,
            "source_path": str(path),
            "run": str(row["run"]),
            "field": int(row["field"]),
            "chip": int(row["chip"]),
            "id": int(row["id"]),
            "x": int(float(row["x"])),
            "y": int(float(row["y"])),
            "username": row.get("username"),
            "labeled_at": row.get("labeled_at"),
            "legacy_probabilities": {
                "mic": row.get("mic"),
                "var": row.get("var"),
                "gomi": row.get("gomi"),
            },
        }
        examples.append(
            (
                LightCurveExample(
                    object_id=object_id,
                    times=times,
                    values=values,
                    errors=errors,
                    band_ids=bands,
                    label=map_microfind_label(source_label),
                    window_end=(
                        float(config.window_end)
                        if config.window_end is not None
                        else float(np.nanmax(times))
                    ),
                    metadata=metadata,
                ),
                source_label,
            )
        )
    return examples, issues


def build_npy_index(roots: Iterable[str | Path]) -> dict[tuple[str, int, int, int], Path]:
    """Index pre-extracted raw arrays for reusing historical label CSVs."""

    index: dict[tuple[str, int, int, int], Path] = {}
    for root_value in roots:
        root = Path(root_value)
        for path in root.rglob("*.npy"):
            match = NPY_NAME.match(path.name)
            if match is None:
                continue
            values = match.groupdict()
            key = (
                values["run"],
                int(values["field"]),
                int(values["chip"]),
                int(values["id"]),
            )
            index.setdefault(key, path)
    return index


def exportable_legacy_examples(
    label_csv: str | Path,
    lightcurve_roots: Iterable[str | Path],
) -> tuple[list[tuple[LightCurveExample, str]], list[ExportIssue]]:
    """Rejoin legacy labels to raw arrays; fixed-grid legacy NPZ is never used."""

    index = build_npy_index(lightcurve_roots)
    examples: list[tuple[LightCurveExample, str]] = []
    issues: list[ExportIssue] = []
    with Path(label_csv).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            source_label = str(row.get("label", "")).strip()
            if source_label not in MICROFIND_LABEL_MAP:
                continue
            key = (str(row["run"]), int(row["field"]), int(row["chip"]), int(row["id"]))
            object_id = microfind_object_id(row)
            path = index.get(key)
            if path is None:
                issues.append(ExportIssue(object_id, "raw_light_curve_not_indexed", source_label))
                continue
            try:
                times, values, errors, bands = load_lightcurve(path)
            except (OSError, ValueError, KeyError) as error:
                issues.append(
                    ExportIssue(object_id, f"unreadable:{type(error).__name__}", source_label)
                )
                continue
            examples.append(
                (
                    LightCurveExample(
                        object_id=object_id,
                        times=times,
                        values=values,
                        errors=errors,
                        band_ids=bands,
                        label=map_microfind_label(source_label),
                        window_end=float(np.nanmax(times)),
                        metadata={
                            "source": "microfind_legacy_label_csv",
                            "source_label": source_label,
                            "label_csv": str(label_csv),
                            "source_path": str(path),
                        },
                    ),
                    source_label,
                )
            )
    return examples, issues


def issues_as_json(issues: Iterable[ExportIssue]) -> str:
    return json.dumps([issue.__dict__ for issue in issues], indent=2, sort_keys=True) + "\n"
