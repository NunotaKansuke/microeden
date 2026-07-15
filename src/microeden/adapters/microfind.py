"""Read-only adapter from MicroFind labels to MicroEden raw snapshots."""

from __future__ import annotations

import csv
import gzip
import json
import re
import sqlite3
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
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
    labeled_before: float | None = None
    manual_events_only: bool = False
    labels: tuple[str, ...] = ("m", "mm", "v", "g", "o")
    read_workers: int = 16
    recover_diprod: bool = False
    diprod_dir: Path = Path("/xion1/rc/DATA/diprod")
    diprod_workers: int = 4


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


def current_label_rows(config: MicroFindExportConfig | Path) -> list[dict[str, Any]]:
    if isinstance(config, Path):
        config = MicroFindExportConfig(database=config)
    connection = _open_readonly(config.database)
    try:
        if config.manual_events_only:
            if config.labeled_before is None:
                raise ValueError("manual event export requires labeled_before")
            placeholders = ",".join("?" for _ in config.labels)
            rows = connection.execute(
                f"""
                WITH ranked AS (
                    SELECT e.*,
                           ROW_NUMBER() OVER (
                               PARTITION BY run, field, chip, id
                               ORDER BY labeled_at DESC, event_id DESC
                           ) AS rank
                    FROM human_label_events e
                    WHERE manual = 1 AND labeled_at < ?
                )
                SELECT run, field, chip, id, x, y, label,
                       username, labeled_at, mic, var, gomi, sn, Heff, pe
                FROM ranked
                WHERE rank = 1 AND label IN ({placeholders})
                ORDER BY run, field, chip, id
                """,
                (config.labeled_before, *config.labels),
            ).fetchall()
        else:
            conditions = []
            parameters: list[Any] = []
            if config.labeled_before is not None:
                conditions.append("h.labeled_at < ?")
                parameters.append(config.labeled_before)
            placeholders = ",".join("?" for _ in config.labels)
            conditions.append(f"h.label IN ({placeholders})")
            parameters.extend(config.labels)
            rows = connection.execute(
                f"""
            SELECT h.run, h.field, h.chip, h.id, h.x, h.y, h.label,
                   h.username, h.labeled_at, h.mic, h.var, h.gomi,
                   h.sn, h.Heff, h.pe
            FROM human_labels h
            WHERE {" AND ".join(conditions)}
            ORDER BY h.run, h.field, h.chip, h.id
                """,
                parameters,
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
    def load_row(
        row: Mapping[str, Any],
    ) -> tuple[tuple[LightCurveExample, str] | None, ExportIssue | None]:
        object_id = microfind_object_id(row)
        source_label = str(row["label"])
        path = next(
            (candidate for candidate in _candidate_paths(row, config) if candidate.exists()),
            None,
        )
        if path is None:
            return None, ExportIssue(object_id, "light_curve_missing", source_label)
        try:
            times, values, errors, bands = load_lightcurve(path)
        except (OSError, ValueError, KeyError) as error:
            return None, (
                ExportIssue(object_id, f"unreadable:{type(error).__name__}", source_label)
            )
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
            "sn": row.get("sn"),
            "Heff": row.get("Heff"),
            "pe": row.get("pe"),
        }
        return (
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
            ),
            None,
        )

    rows = current_label_rows(config)
    with ThreadPoolExecutor(max_workers=max(1, config.read_workers)) as executor:
        results = list(executor.map(load_row, rows))
    examples = [example for example, _ in results if example is not None]
    issues = [issue for _, issue in results if issue is not None]
    if config.recover_diprod and issues:
        missing_ids = {issue.object_id for issue in issues if issue.reason == "light_curve_missing"}
        missing_rows = [row for row in rows if microfind_object_id(row) in missing_ids]
        recovered, recovery_issues = recover_examples_from_diprod(missing_rows, config)
        examples.extend(recovered)
        issues = [issue for issue in issues if issue.object_id not in missing_ids]
        issues.extend(recovery_issues)
    return examples, issues


def _parse_diprod_targets(
    diprod_path: str | Path, target_ids: tuple[int, ...]
) -> tuple[str, dict[int, np.ndarray], str | None]:
    """Stream one diprod file and retain only requested object IDs."""

    path = Path(diprod_path)
    targets = set(target_ids)
    observations: dict[int, list[list[float]]] = {object_id: [] for object_id in targets}
    current_time: float | None = None
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "#":
                    if len(parts) >= 4:
                        try:
                            current_time = float(parts[3])
                        except ValueError:
                            current_time = None
                    continue
                if current_time is None or len(parts) < 10:
                    continue
                try:
                    object_id = int(parts[0])
                except ValueError:
                    continue
                if object_id not in targets:
                    continue
                try:
                    flux = float(parts[6])
                    error = float(parts[8]) * float(parts[9])
                    x = float(parts[1])
                    y = float(parts[2])
                except ValueError:
                    continue
                if (
                    not np.isfinite(flux)
                    or not np.isfinite(error)
                    or error <= 20.0
                    or abs(flux / error) >= 100.0
                ):
                    continue
                observations[object_id].append([current_time, flux, error, x, y])
    except (OSError, EOFError) as error:
        return str(path), {}, f"{type(error).__name__}:{error}"
    arrays = {
        object_id: np.asarray(rows, dtype=np.float64)[
            np.argsort(np.asarray(rows, dtype=np.float64)[:, 0], kind="stable")
        ]
        for object_id, rows in observations.items()
        if rows
    }
    return str(path), arrays, None


def recover_examples_from_diprod(
    rows: list[Mapping[str, Any]],
    config: MicroFindExportConfig,
) -> tuple[list[tuple[LightCurveExample, str]], list[ExportIssue]]:
    grouped: dict[tuple[str, int, int], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row["run"]), int(row["field"]), int(row["chip"]))
        grouped.setdefault(key, []).append(row)
    tasks = {}
    recovered: list[tuple[LightCurveExample, str]] = []
    issues: list[ExportIssue] = []
    with ProcessPoolExecutor(max_workers=max(1, config.diprod_workers)) as executor:
        for key, group_rows in grouped.items():
            run, field, chip = key
            path = config.diprod_dir / f"{run}-GB{field}-H-{chip}.qp.dat.gz"
            future = executor.submit(
                _parse_diprod_targets,
                path,
                tuple(sorted({int(row["id"]) for row in group_rows})),
            )
            tasks[future] = (path, group_rows)
        completed = 0
        for future in as_completed(tasks):
            path, group_rows = tasks[future]
            _, arrays, group_error = future.result()
            for row in group_rows:
                object_id = microfind_object_id(row)
                source_label = str(row["label"])
                data = arrays.get(int(row["id"]))
                if data is None:
                    reason = "diprod_unreadable" if group_error else "object_not_found_in_diprod"
                    issues.append(ExportIssue(object_id, reason, source_label))
                    continue
                metadata = {
                    "source": "microfind_diprod_recovery",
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
                    "sn": row.get("sn"),
                    "Heff": row.get("Heff"),
                    "pe": row.get("pe"),
                }
                recovered.append(
                    (
                        LightCurveExample(
                            object_id=object_id,
                            times=data[:, 0],
                            values=data[:, 1],
                            errors=data[:, 2],
                            label=map_microfind_label(source_label),
                            window_end=(
                                float(config.window_end)
                                if config.window_end is not None
                                else float(np.max(data[:, 0]))
                            ),
                            metadata=metadata,
                        ),
                        source_label,
                    )
                )
            completed += 1
            if completed % 25 == 0 or completed == len(tasks):
                print(
                    f"diprod recovery: {completed}/{len(tasks)} groups, "
                    f"objects={len(recovered)} issues={len(issues)}",
                    flush=True,
                )
    return recovered, issues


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
