"""Files in, arrays out: the BDF reader, the ZIP reader and the movement table."""

import json

import numpy as np
import pytest

from stepahead import eeg
from stepahead.bdf import Dataset, parse_bdf, write_bdf
from stepahead.prepare import MARGIN_MS, movement_table, prepare_subject
from stepahead.synth import make_dataset


def test_bdf_round_trip():
    rng = np.random.default_rng(0)
    limits = np.array([5000.0, 16.0, 2000.0])
    x = (rng.uniform(-0.9, 0.9, (3, 2500)) * limits[:, None]).astype(np.float32)
    rec = parse_bdf(write_bdf(x, ["Cz", "ACC-X9", "GYR-X9"], 1000, limits))
    assert rec.fs == 1000 and rec.names == ["Cz", "ACC-X9", "GYR-X9"]
    assert rec.data.shape == (3, 2000)  # whole seconds only
    assert np.all(np.abs(rec.data - x[:, :2000]).max(1) < limits * 1e-6)


def test_truncated_file_is_refused():
    raw = write_bdf(np.zeros((2, 3000), np.float32), ["a", "b"], 1000, np.array([1.0, 1.0]))
    with pytest.raises(ValueError, match="truncated"):
        parse_bdf(raw[:-1000])


def test_zip_and_folder_give_the_same_recording(tmp_path):
    folder = Dataset(make_dataset(tmp_path / "bids", ("sub-st02",)))
    archive = Dataset(make_dataset(tmp_path / "data.zip", ("sub-st02",), zipped=True))
    assert folder.subjects() == archive.subjects() == ["sub-st02"]
    assert folder.events("sub-st02") == archive.events("sub-st02")
    a, b = folder.recording("sub-st02"), archive.recording("sub-st02")
    assert a.names == b.names and np.array_equal(a.data, b.data)


def test_missing_download_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        Dataset(tmp_path / "nothing.zip")


def _events(*rows):
    return sorted(rows)


def test_movement_table():
    ev = _events((1.0, "0"), (5.0, "0e"),
                 (6.0, "2"), (6.6, "2e"), (6.9, "10"), (7.5, "10e"),  # first pass: calibration
                 (8.0, "3"), (9.0, "3e"),
                 (10.0, "2"), (10.6, "2e"),
                 (13.0, "4"), (13.9, "4e"), (13.0, "4"),  # an exact duplicate
                 (20.0, "11"), (21.0, "11e"),
                 (23.0, "8"), (23.7, "8e"), (39.5, "7"))  # the last one is too close to the end
    t = movement_table(ev, 40_000)
    assert t["label"].tolist() == [0, 0, 0, 1, 2]
    assert t["side"].tolist() == [0, 1, 0, 0, 1]
    assert t["calibration"].tolist() == [True, True, False, False, False]
    assert t["quiet"].tolist() == [1000, 300, 1000, 2400, 2000]
    assert t["turn_block"].tolist() == [0, 1]
    assert t["rest"].tolist() == [[1000, 5000]]
    assert np.all(t["start"] + MARGIN_MS <= 40_000)


def test_failed_eeg_cleaning_does_not_stop_the_study(dataset, tmp_path, monkeypatch):
    def broken(*_):
        raise RuntimeError("no solution")

    monkeypatch.setattr(eeg, "ica_matrix", broken)
    done = prepare_subject(str(dataset), "sub-st02", str(tmp_path), "ica")
    assert done["eeg"] == {"mode": "ica", "fallback": "RuntimeError: no solution"}  # and it is written down
    with np.load(tmp_path / "sub-st02.npz") as d:
        assert json.loads(str(d["eeg_info"])) == done["eeg"] and np.isfinite(d["eeg"]).all()


def test_prepared_people(cache):
    with np.load(cache / "sub-st02.npz") as d:
        assert np.bincount(d["ev_label"]).tolist() == [14, 10, 10, 10]
        assert d["ev_calibration"].sum() == 6
        assert d["acc"].shape[1:] == (8, 3) and d["emg"].shape[1:] == (8, 4) and d["eeg"].shape[1] == 59
        assert len(d["acc"]) == len(d["emg"]) == len(d["eeg"])
        assert all(np.isfinite(d[k]).all() for k in d.files if d[k].dtype.kind == "f")
    with np.load(cache / "sub-hc02.npz") as d:
        assert d["emg_bad"].tolist() == [False, True] + [False] * 6  # EMG10 is marked bad for this person
