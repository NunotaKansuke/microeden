"""Immutable, manifest-backed storage for labelled raw light curves."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import CLASS_NAMES, LightCurveExample

SNAPSHOT_SCHEMA_VERSION = "microeden.light-curves.v1"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _object_path(root: Path, object_id: str) -> Path:
    digest = hashlib.sha256(object_id.encode("utf-8")).hexdigest()
    return root / "objects" / digest[:2] / f"{digest}.npz"


@dataclass(frozen=True)
class SnapshotRecord:
    object_id: str
    path: str
    sha256: str
    label: int
    class_name: str
    source_label: str
    observation_count: int
    time_start: float
    time_end: float
    window_end: float
    metadata: Mapping[str, Any]


class DatasetSnapshotWriter:
    """Write a new snapshot without mutating a previous dataset release."""

    def __init__(
        self,
        root: str | Path,
        *,
        source: Mapping[str, Any] | None = None,
        class_names: Sequence[str] = CLASS_NAMES,
        allow_existing_empty: bool = True,
    ) -> None:
        self.root = Path(root)
        self.source = _json_safe(source or {})
        self.class_names = tuple(class_names)
        if not self.class_names or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must be non-empty and unique")
        self.records: list[SnapshotRecord] = []
        self._object_ids: set[str] = set()
        if self.root.exists():
            entries = [entry for entry in self.root.iterdir() if not entry.name.startswith(".")]
            if entries or not allow_existing_empty:
                raise FileExistsError(f"snapshot directory is not empty: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)

    def add(self, example: LightCurveExample, *, source_label: str) -> SnapshotRecord:
        if example.label is None:
            raise ValueError(f"{example.object_id}: labelled snapshot requires a class label")
        if int(example.label) not in range(len(self.class_names)):
            raise ValueError(
                f"{example.object_id}: label {example.label} is outside configured classes"
            )
        times = np.asarray(example.times, dtype=np.float64)
        values = np.asarray(example.values, dtype=np.float64)
        errors = (
            np.full(len(times), np.nan, dtype=np.float64)
            if example.errors is None
            else np.asarray(example.errors, dtype=np.float64)
        )
        bands = (
            np.zeros(len(times), dtype=np.int64)
            if example.band_ids is None
            else np.asarray(example.band_ids, dtype=np.int64)
        )
        if not (len(times) == len(values) == len(errors) == len(bands)):
            raise ValueError(f"{example.object_id}: inconsistent observation array lengths")
        if len(times) == 0:
            raise ValueError(f"{example.object_id}: empty light curve")
        if example.object_id in self._object_ids:
            raise ValueError(f"duplicate object_id in snapshot: {example.object_id}")

        destination = _object_path(self.root, example.object_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".npz.tmp")
        metadata = _json_safe(dict(example.metadata))
        window_end = (
            float(example.window_end)
            if example.window_end is not None
            else float(np.nanmax(times))
        )
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                times=times,
                values=values,
                errors=errors,
                band_ids=bands,
                object_id=np.asarray(example.object_id),
                label=np.asarray(int(example.label), dtype=np.int64),
                source_label=np.asarray(source_label),
                window_end=np.asarray(window_end),
                metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        checksum = sha256_file(destination)
        record = SnapshotRecord(
            object_id=example.object_id,
            path=str(destination.relative_to(self.root)),
            sha256=checksum,
            label=int(example.label),
            class_name=self.class_names[int(example.label)],
            source_label=str(source_label),
            observation_count=int(len(times)),
            time_start=float(np.nanmin(times)),
            time_end=float(np.nanmax(times)),
            window_end=window_end,
            metadata=metadata,
        )
        self.records.append(record)
        self._object_ids.add(example.object_id)
        return record

    def finalize(self) -> Path:
        if not self.records:
            raise ValueError("cannot finalize an empty snapshot")
        manifest_path = self.root / "manifest.jsonl"
        manifest_tmp = manifest_path.with_suffix(".jsonl.tmp")
        with manifest_tmp.open("w", encoding="utf-8") as handle:
            for record in sorted(self.records, key=lambda item: item.object_id):
                handle.write(json.dumps(_json_safe(record.__dict__), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(manifest_tmp, manifest_path)
        counts = Counter(record.class_name for record in self.records)
        descriptor = {
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "created_at_unix": time.time(),
            "classes": list(self.class_names),
            "record_count": len(self.records),
            "class_counts": dict(sorted(counts.items())),
            "manifest": manifest_path.name,
            "manifest_sha256": sha256_file(manifest_path),
            "source": self.source,
        }
        descriptor_path = self.root / "dataset.json"
        descriptor_tmp = descriptor_path.with_suffix(".json.tmp")
        descriptor_tmp.write_text(json.dumps(descriptor, indent=2, sort_keys=True) + "\n")
        os.replace(descriptor_tmp, descriptor_path)
        return descriptor_path


class DatasetSnapshot:
    def __init__(self, root: str | Path, *, verify_checksums: bool = False) -> None:
        self.root = Path(root)
        self.descriptor = json.loads((self.root / "dataset.json").read_text())
        if self.descriptor.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
            schema = self.descriptor.get("schema_version")
            raise ValueError(f"unsupported snapshot schema: {schema}")
        manifest_path = self.root / self.descriptor["manifest"]
        if sha256_file(manifest_path) != self.descriptor["manifest_sha256"]:
            raise ValueError("snapshot manifest checksum mismatch")
        self.records = [json.loads(line) for line in manifest_path.read_text().splitlines() if line]
        if verify_checksums:
            for record in self.records:
                if sha256_file(self.root / record["path"]) != record["sha256"]:
                    raise ValueError(f"checksum mismatch: {record['object_id']}")

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[LightCurveExample]:
        return (self.load(record) for record in self.records)

    def load(self, record: Mapping[str, Any] | int) -> LightCurveExample:
        selected = self.records[record] if isinstance(record, int) else record
        with np.load(self.root / selected["path"], allow_pickle=False) as data:
            return LightCurveExample(
                object_id=str(data["object_id"].item()),
                times=np.asarray(data["times"], dtype=np.float64),
                values=np.asarray(data["values"], dtype=np.float64),
                errors=np.asarray(data["errors"], dtype=np.float64),
                band_ids=np.asarray(data["band_ids"], dtype=np.int64),
                label=int(data["label"].item()),
                window_end=float(data["window_end"].item()),
                metadata=json.loads(str(data["metadata_json"].item())),
            )


def write_snapshot(
    examples: Iterable[tuple[LightCurveExample, str]],
    root: str | Path,
    *,
    source: Mapping[str, Any] | None = None,
    class_names: Sequence[str] = CLASS_NAMES,
) -> Path:
    writer = DatasetSnapshotWriter(root, source=source, class_names=class_names)
    for example, source_label in examples:
        writer.add(example, source_label=source_label)
    return writer.finalize()
