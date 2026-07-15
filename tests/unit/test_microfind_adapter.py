from __future__ import annotations

import sqlite3

import numpy as np

from microeden.adapters.microfind import (
    MicroFindExportConfig,
    captured_filename,
    exportable_live_examples,
    map_microfind_label,
)


def _database(path):
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE human_labels (
            run TEXT, field INTEGER, chip INTEGER, id INTEGER, x INTEGER, y INTEGER,
            label TEXT, username TEXT, labeled_at REAL, mic REAL, var REAL, gomi REAL,
            sn REAL, Heff REAL, pe REAL, PRIMARY KEY (run, field, chip, id)
        );
        CREATE TABLE lightcurves (
            file_path TEXT PRIMARY KEY, run TEXT, field INTEGER, chip INTEGER, id INTEGER
        );
        """
    )
    connection.execute(
        "INSERT INTO human_labels VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("run1", 7, 2, 42, 100, 200, "mm", "annotator", 10.0, 0.8, 0.1, 0.1, 3, 4, 5),
    )
    connection.commit()
    connection.close()


def test_live_adapter_reads_captured_raw_light_curve(tmp_path):
    database = tmp_path / "state.sqlite3"
    _database(database)
    row = {"run": "run1", "field": 7, "chip": 2, "id": 42, "x": 100, "y": 200}
    captured = tmp_path / "captured" / "mm" / captured_filename(row)
    captured.parent.mkdir(parents=True)
    np.savez_compressed(
        captured,
        times=np.array([1.0, 3.0, 4.0]),
        values=np.array([10.0, 12.0, 11.0]),
        errors=np.array([1.0, 1.5, 1.0]),
    )
    config = MicroFindExportConfig(
        database=database,
        live_data_dir=tmp_path / "live",
        captured_dir=tmp_path / "captured",
    )

    examples, issues = exportable_live_examples(config)

    assert not issues
    assert len(examples) == 1
    example, source_label = examples[0]
    assert example.object_id == "run1/GB7/H/2/42"
    assert source_label == "mm"
    assert example.label == map_microfind_label("m")
    assert np.array_equal(example.times, [1.0, 3.0, 4.0])


def test_live_adapter_reports_missing_light_curve(tmp_path):
    database = tmp_path / "state.sqlite3"
    _database(database)
    config = MicroFindExportConfig(
        database=database,
        live_data_dir=tmp_path / "live",
        captured_dir=tmp_path / "captured",
    )

    examples, issues = exportable_live_examples(config)

    assert not examples
    assert issues[0].reason == "light_curve_missing"

