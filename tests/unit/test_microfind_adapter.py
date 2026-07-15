from __future__ import annotations

import gzip
import sqlite3

import numpy as np

from microeden.adapters.microfind import (
    MicroFindExportConfig,
    _parse_diprod_targets,
    captured_filename,
    current_label_rows,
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
        CREATE TABLE human_label_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run TEXT, field INTEGER, chip INTEGER, id INTEGER, x INTEGER, y INTEGER,
            label TEXT, username TEXT, labeled_at REAL, mic REAL, var REAL, gomi REAL,
            sn REAL, Heff REAL, pe REAL, manual INTEGER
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


def test_manual_event_export_uses_latest_label_before_cutoff(tmp_path):
    database = tmp_path / "state.sqlite3"
    _database(database)
    connection = sqlite3.connect(database)
    base = ("run1", 7, 2, 42, 100, 200)
    connection.execute(
        "INSERT INTO human_label_events "
        "(run,field,chip,id,x,y,label,username,labeled_at,mic,var,gomi,sn,Heff,pe,manual) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (*base, "m", "human", 10.0, 0.8, 0.1, 0.1, 3, 4, 5, 1),
    )
    connection.execute(
        "INSERT INTO human_label_events "
        "(run,field,chip,id,x,y,label,username,labeled_at,mic,var,gomi,sn,Heff,pe,manual) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (*base, "v", "human", 20.0, 0.1, 0.8, 0.1, 3, 4, 5, 1),
    )
    connection.execute(
        "INSERT INTO human_label_events "
        "(run,field,chip,id,x,y,label,username,labeled_at,mic,var,gomi,sn,Heff,pe,manual) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (*base, "g", "human", 30.0, 0.1, 0.1, 0.8, 3, 4, 5, 1),
    )
    connection.commit()
    connection.close()
    config = MicroFindExportConfig(
        database=database,
        live_data_dir=tmp_path,
        captured_dir=tmp_path,
        labeled_before=25.0,
        manual_events_only=True,
        labels=("m", "mm", "v", "g"),
    )

    rows = current_label_rows(config)
    assert len(rows) == 1
    assert rows[0]["label"] == "v"


def test_targeted_diprod_parser_keeps_only_requested_valid_rows(tmp_path):
    path = tmp_path / "sample.qp.dat.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("# FRAME frame1 100.0 0 0\n")
        handle.write("42 1 2 0 0 0 1000 0 30 1 0\n")
        handle.write("43 1 2 0 0 0 2000 0 30 1 0\n")
        handle.write("# FRAME frame2 102.0 0 0\n")
        handle.write("42 1 2 0 0 0 1100 0 0 1 0\n")
        handle.write("# FRAME frame3 103.0 0 0\n")
        handle.write("42 1 2 0 0 0 1200 0 40 1 0\n")

    _, arrays, error = _parse_diprod_targets(path, (42,))

    assert error is None
    assert set(arrays) == {42}
    assert np.array_equal(arrays[42][:, 0], [100.0, 103.0])
    assert np.array_equal(arrays[42][:, 1], [1000.0, 1200.0])
