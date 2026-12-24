"""Turn one raw recording into the small per-person file that everything else reads.

Frames: all model inputs run at 100 frames per second. Frame ``k`` summarizes samples up to and including sample
``10 k + 9``. For a movement whose foot lift is at sample ``s``, the first model frame is ``s // 10``, so the ``j``-th
output (counting from 0) has never seen anything later than ``(j + 1) * 10`` ms after foot lift.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from . import eeg as eeg_cleaning
from .bdf import Dataset
from .constants import (
    EEG_SCALE,
    EMG_BANDS,
    EVENT_CLASS,
    EVENT_SIDE,
    FS,
    FS_RAW,
    GYR_SCALE,
    MODULES,
    REST_CODE,
    TURN_CODES,
)
from .machine import pool
from .signals import (
    RECIPE_EEG_BANDS,
    band_sos,
    causal_filter,
    causal_log_power,
    notch_sos,
    recipe_features,
    to_frames,
    zero_phase,
)

VERSION = 5
HOP = FS_RAW // FS
WINDOWS_MS = (250, 500, 750, 1000, 1250)  # windows after foot lift for the re-created baseline
EEG_WINDOWS_MS = (500, 1250)
MARGIN_MS = 1300  # every kept movement has this much signal on both sides


def movement_table(events: list[tuple[float, str]], n_samples: int) -> dict[str, np.ndarray]:
    """Movements, turns and rests as arrays of sample indices."""
    ends: dict[str, list[float]] = {}
    for t, code in events:
        if code.endswith("e"):
            ends.setdefault(code[:-1], []).append(t)

    def end_of(code: str, t: float) -> float:
        return next((e for e in ends.get(code, []) if e > t), t + 1.0)

    rows, turns, rests, seen = [], [], [], set()
    for t, code in events:
        if code.endswith("e") or (t, code) in seen:  # sub-st18 holds one exact duplicate row
            continue
        seen.add((t, code))
        s, e = int(round(t * FS_RAW)), int(round(end_of(code, t) * FS_RAW))
        inside = s >= MARGIN_MS and s + MARGIN_MS <= n_samples
        if code in EVENT_CLASS and inside:
            rows.append((s, e, EVENT_CLASS[code], EVENT_SIDE[code]))
        elif code in TURN_CODES and inside and rows:
            turns.append((s, e, (0, 1, 2, 2)[rows[-1][2]]))  # block: walking, obstacle or step
        elif code == REST_CODE:
            rests.append((s, e))
    moves = np.array(rows, dtype=np.int64).reshape(-1, 4)

    # Calibration: the opening seated rest and the first walking pass, taken without labels. The steps in that pass are
    # never scored.
    walk = np.flatnonzero(moves[:, 2] == 0)
    first_pass = np.zeros(len(moves), dtype=bool)
    if len(walk):
        turn_starts = np.array([s for s, _, _ in turns])
        last = walk[0]
        first_pass[last] = True
        for i in walk[1:]:
            gap = moves[i, 0] - moves[last, 0]
            turned = np.any((turn_starts > moves[last, 0]) & (turn_starts < moves[i, 0]))
            if gap > 2500 or turned:
                break
            first_pass[i] = True
            last = i
    # Time since anything else annotated (a movement, a turn or a rest) last ended.
    busy = np.array(sorted([e for _, e, _, _ in rows] + [e for _, e, _ in turns] + [e for _, e in rests]))
    quiet = [int(s - busy[busy <= s].max()) if (busy <= s).any() else int(s) for s in moves[:, 0]]
    running = [any(a < s < b for a, b, _, _ in rows) or any(a < s < b for a, b, _ in turns) for s in moves[:, 0]]
    return {
        "quiet": np.where(running, 0, quiet).astype(np.int64),
        "start": moves[:, 0], "end": moves[:, 1], "label": moves[:, 2], "side": moves[:, 3], "calibration": first_pass,
        "turn_start": np.array([s for s, _, _ in turns], dtype=np.int64),
        "turn_end": np.array([e for _, e, _ in turns], dtype=np.int64),
        "turn_block": np.array([b for _, _, b in turns], dtype=np.int64),
        "rest": np.array(rests, dtype=np.int64).reshape(-1, 2),
    }


def _cut(x: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    """events x channels x length"""
    return np.stack([x[:, s : s + length] for s in starts]) if len(starts) else np.zeros((0, x.shape[0], length))


def prepare_subject(source: str, subject: str, out_dir: str, eeg_mode: str) -> dict:
    t0 = time.time()
    ds = Dataset(source)
    rec = ds.recording(subject)
    if rec.fs != FS_RAW:
        raise ValueError(f"{subject}: expected {FS_RAW} Hz, found {rec.fs}")
    rows = ds.channels(subject)
    index = {n: i for i, n in enumerate(rec.names)}
    bad = np.array([r["status"] != "good" for r in rows])
    x = rec.data
    ev = movement_table(ds.events(subject), x.shape[1])
    out: dict[str, np.ndarray] = {f"ev_{k}": v for k, v in ev.items()}

    # ---- motion
    def module_axes(sensor: str) -> list[int]:
        return [index[f"{sensor}-{a}{m}"] for m in MODULES for a in "XYZ"]

    low = band_sos(None, 30.0, FS_RAW)
    motion = {}
    for sensor, scale in (("ACC", 1.0), ("GYR", GYR_SCALE), ("MAG", 1.0)):
        raw = x[module_axes(sensor)].astype(np.float64)
        motion[sensor] = raw
        out[sensor.lower()] = to_frames(causal_filter(raw, low), HOP).T.reshape(-1, 8, 3) / scale

    # ---- muscle
    emg_index = [index[f"EMG{m}"] for m in MODULES]
    emg_bad = bad[emg_index]
    emg = x[emg_index].astype(np.float64)
    emg[emg_bad] = 0.0
    clean = causal_filter(emg, notch_sos(FS_RAW, 450.0))
    power = [causal_log_power(causal_filter(clean, band_sos(lo, hi, FS_RAW)), HOP, 50) for lo, hi in EMG_BANDS]
    out["emg"] = np.stack(power, axis=-1).transpose(1, 0, 2)
    out["emg_bad"] = emg_bad

    # ---- brain
    eeg_index = [i for i, r in enumerate(rows) if r["type"] == "EEG"]
    eeg_names = [rec.names[i] for i in eeg_index]
    eeg = x[eeg_index].astype(np.float64)
    del rec, x
    eeg_bad = bad[eeg_index]
    info: dict = {"mode": eeg_mode}
    if eeg_mode == "ica":
        try:
            matrix, extra = eeg_cleaning.ica_matrix(eeg, eeg_names, eeg_bad, FS_RAW)
        except Exception as error:  # EEG only feeds the teachers: one difficult recording must not stop the study
            matrix, extra = eeg_cleaning.simple_matrix(eeg_bad), {"fallback": f"{type(error).__name__}: {error}"[:300]}
        info.update(extra)
    else:
        matrix = eeg_cleaning.simple_matrix(eeg_bad)
    eeg = matrix @ eeg
    y = causal_filter(eeg, np.vstack([notch_sos(FS_RAW, 101.0), band_sos(1.0, None, FS_RAW, 2)]))
    y = to_frames(causal_filter(y, band_sos(None, 35.0, FS_RAW, 6)), HOP)
    out["eeg"] = np.clip(y.T / EEG_SCALE, -100, 100)
    out["eeg_bad"] = eeg_bad

    # ---- the authors' features, for movements at several window lengths and for turns
    notched = zero_phase(emg, notch_sos(FS_RAW, 450.0))
    band = zero_phase(notched, band_sos(20.0, 450.0, FS_RAW))
    envelope = zero_phase(np.abs(band), band_sos(None, 10.0, FS_RAW))
    recipe = {"emg": ("emg", band), "env": ("env", envelope)}
    smooth = band_sos(None, 20.0, FS_RAW)
    for sensor in ("ACC", "GYR", "MAG"):
        recipe[sensor.lower()] = ("imu", zero_phase(motion[sensor], smooth))
    for name, (kind, signal) in recipe.items():
        for ms in WINDOWS_MS:
            out[f"rx_{name}_{ms}"] = recipe_features(kind, _cut(signal, ev["start"], ms), FS_RAW)
        if len(ev["turn_start"]):
            out[f"tx_{name}"] = recipe_features(kind, _cut(signal, ev["turn_start"], 1250), FS_RAW)

    fs_low, step = 200, FS_RAW // 200
    slow = zero_phase(eeg, np.vstack([notch_sos(FS_RAW, 101.0), band_sos(1.0, 45.0, FS_RAW)]))[:, ::step]
    upper = np.triu_indices(len(eeg_names))
    covariances: dict[int, list] = {ms: [] for ms in EEG_WINDOWS_MS}
    turn_power = []
    for lo, hi in RECIPE_EEG_BANDS:
        z = zero_phase(slow, band_sos(lo, hi, fs_low))
        for ms in EEG_WINDOWS_MS:
            trials = _cut(z, ev["start"] // step, ms // step)
            covariances[ms].append(np.einsum("nct,ndt->ncd", trials, trials)[:, upper[0], upper[1]] / trials.shape[-1])
        if len(ev["turn_start"]):
            turns = _cut(z, ev["turn_start"] // step, 250)
            turn_power.append(np.log((turns**2).mean(-1) + 1e-3))
    for ms, c in covariances.items():
        out[f"rx_eegcov_{ms}"] = np.stack(c, axis=1)
    if turn_power:
        out["tx_eeg"] = np.stack(turn_power, axis=-1)

    # ---- calibration constants
    first = ev["start"][ev["calibration"]]
    out["walk_frames"] = np.array([first[0], first[-1] + 1000]) // HOP

    half = ("acc", "gyr", "mag", "emg", "eeg")
    saved = {k: v.astype(np.float16) if k in half else (v.astype(np.float32) if v.dtype == np.float64 else v)
             for k, v in out.items()}
    path = Path(out_dir) / f"{subject}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, version=VERSION, eeg_info=json.dumps(info), eeg_names=np.array(eeg_names), **saved)
    os.replace(tmp, path)
    counts = np.bincount(ev["label"], minlength=4).tolist()
    return {"subject": subject, "movements": counts, "turns": len(ev["turn_start"]), "eeg": info,
            "minutes": round(len(out["emg"]) / FS / 60, 1), "seconds": round(time.time() - t0, 1)}


def _is_current(path: Path, eeg_mode: str) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as f:
            return int(f["version"]) == VERSION and json.loads(str(f["eeg_info"]))["mode"] == eeg_mode
    except Exception:  # an interrupted or older file: make it again
        return False


def prepare_all(source: str, cache: str, eeg_mode: str = "auto", workers: int = 4, subjects: list[str] | None = None):
    if eeg_mode == "auto":
        eeg_mode = "ica" if eeg_cleaning.ica_available() else "simple"
    if eeg_mode == "ica" and not eeg_cleaning.ica_available():
        raise SystemExit("EEG mode 'ica' needs mne and mne-icalabel: pip install -e '.[eeg]'")
    Path(cache).mkdir(parents=True, exist_ok=True)
    ds = Dataset(source)
    people = ds.subjects()
    if subjects:
        people = [p for p in people if p in set(subjects)]
    todo = [p for p in people if not _is_current(Path(cache) / f"{p}.npz", eeg_mode)]
    keys = ("participant_id", "group", "age", "sex", "affected_side", "days_from_symptom_onset_to_recording",
            "fma_le", "bbs", "fac", "borg")
    table = [{k: r.get(k, "n/a") for k in keys} for r in ds.participants() if r["participant_id"] in set(people)]
    (Path(cache) / "participants.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(f"{len(people)} people, {len(todo)} to prepare, EEG cleaning: {eeg_mode}, {workers} workers", flush=True)
    failed = []
    if workers <= 1:
        for p in todo:
            print(prepare_subject(source, p, cache, eeg_mode), flush=True)
    else:
        with pool(workers) as processes:
            jobs = {processes.submit(prepare_subject, source, p, cache, eeg_mode): p for p in todo}
            for n, job in enumerate(as_completed(jobs), 1):
                try:
                    r = job.result()
                    print(f"[{n}/{len(todo)}] {r['subject']} walk/obstacle/ascent/descent {r['movements']} "
                          f"turns {r['turns']} eeg {r['eeg']} {r['seconds']} s", flush=True)
                except BrokenProcessPool:
                    raise SystemExit("A worker process was stopped, most likely because memory ran out. Start again with fewer "
                                     "workers; finished recordings are kept:  PREPARE_WORKERS=2 bash hpc/run_here.sh") from None
                except Exception as error:
                    failed.append(jobs[job])
                    print(f"[{n}/{len(todo)}] {jobs[job]} FAILED: {type(error).__name__}: {error}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} recordings failed: {failed}. Run the same command again to retry only those.")
