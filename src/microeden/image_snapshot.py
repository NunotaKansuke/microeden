"""Immutable manifest-backed storage for labelled images."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .image import ImageExample, canonical_image
from .snapshot import sha256_file

IMAGE_SNAPSHOT_SCHEMA = "microeden.images.v1"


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


def _image_path(root: Path, object_id: str) -> Path:
    digest = hashlib.sha256(object_id.encode()).hexdigest()
    return root / "objects" / digest[:2] / f"{digest}.npz"


@dataclass(frozen=True)
class ImageSnapshotRecord:
    object_id: str
    path: str
    sha256: str
    label: int
    class_name: str
    source_label: str
    shape: tuple[int, int, int]
    metadata: Mapping[str, Any]


class ImageSnapshotWriter:
    def __init__(
        self,
        root: str | Path,
        *,
        class_names: Sequence[str],
        source: Mapping[str, Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.class_names = tuple(class_names)
        if not self.class_names or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("class_names must be non-empty and unique")
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(f"image snapshot directory is not empty: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.source = _json_safe(source or {})
        self.records: list[ImageSnapshotRecord] = []
        self.object_ids: set[str] = set()
        self.expected_shape: tuple[int, int, int] | None = None

    def add(self, example: ImageExample, *, source_label: str) -> ImageSnapshotRecord:
        if example.label is None or int(example.label) not in range(len(self.class_names)):
            raise ValueError(f"{example.object_id}: invalid image label")
        if example.object_id in self.object_ids:
            raise ValueError(f"duplicate object_id: {example.object_id}")
        pixels = canonical_image(example.pixels)
        shape = tuple(int(value) for value in pixels.shape)
        if self.expected_shape is None:
            self.expected_shape = shape
        elif shape != self.expected_shape:
            raise ValueError(
                f"{example.object_id}: image shape {shape} != expected {self.expected_shape}"
            )
        metadata = _json_safe(dict(example.metadata))
        destination = _image_path(self.root, example.object_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".npz.tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                pixels=pixels,
                object_id=np.asarray(example.object_id),
                label=np.asarray(int(example.label), dtype=np.int64),
                source_label=np.asarray(source_label),
                metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        record = ImageSnapshotRecord(
            object_id=example.object_id,
            path=str(destination.relative_to(self.root)),
            sha256=sha256_file(destination),
            label=int(example.label),
            class_name=self.class_names[int(example.label)],
            source_label=str(source_label),
            shape=shape,
            metadata=metadata,
        )
        self.records.append(record)
        self.object_ids.add(example.object_id)
        return record

    def finalize(self) -> Path:
        if not self.records:
            raise ValueError("cannot finalize an empty image snapshot")
        manifest = self.root / "manifest.jsonl"
        temporary = manifest.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for record in sorted(self.records, key=lambda item: item.object_id):
                handle.write(json.dumps(_json_safe(asdict(record)), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, manifest)
        counts = Counter(record.class_name for record in self.records)
        descriptor = {
            "schema_version": IMAGE_SNAPSHOT_SCHEMA,
            "created_at_unix": time.time(),
            "classes": list(self.class_names),
            "record_count": len(self.records),
            "class_counts": dict(sorted(counts.items())),
            "image_shape": list(self.expected_shape or ()),
            "manifest": manifest.name,
            "manifest_sha256": sha256_file(manifest),
            "source": self.source,
        }
        path = self.root / "dataset.json"
        temporary = path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(descriptor, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        return path


class ImageSnapshot:
    def __init__(self, root: str | Path, *, verify_checksums: bool = False) -> None:
        self.root = Path(root)
        self.descriptor = json.loads((self.root / "dataset.json").read_text())
        if self.descriptor.get("schema_version") != IMAGE_SNAPSHOT_SCHEMA:
            raise ValueError(f"unsupported image snapshot: {self.descriptor.get('schema_version')}")
        manifest = self.root / self.descriptor["manifest"]
        if sha256_file(manifest) != self.descriptor["manifest_sha256"]:
            raise ValueError("image manifest checksum mismatch")
        self.records = [json.loads(line) for line in manifest.read_text().splitlines() if line]
        if verify_checksums:
            for record in self.records:
                if sha256_file(self.root / record["path"]) != record["sha256"]:
                    raise ValueError(f"checksum mismatch: {record['object_id']}")

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[ImageExample]:
        return (self.load(record) for record in self.records)

    def load(self, record: Mapping[str, Any] | int) -> ImageExample:
        selected = self.records[record] if isinstance(record, int) else record
        with np.load(self.root / selected["path"], allow_pickle=False) as data:
            return ImageExample(
                object_id=str(data["object_id"].item()),
                pixels=np.asarray(data["pixels"], dtype=np.float32),
                label=int(data["label"].item()),
                metadata=json.loads(str(data["metadata_json"].item())),
            )
