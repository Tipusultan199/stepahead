"""A small made-up dataset with the same file layout as the real one, for tests and for trying the pipeline without a download.

The signals are simple bumps plus noise. They only have to be readable and learnable; nothing can be concluded from them.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import numpy as np

from .bdf import write_bdf
from .constants import FS_RAW, MIRROR_SIGN, MODULES

EEG_NAMES = (
    "Fpz Fp1 Fp2 AF3 AF4 AF7 AF8 Fz F1 F2 F3 F4 F5 F6 F7 F8 FCz FC1 FC2 FC3 FC4 FC5 FC6 FT7 FT8 Cz C1 C2 C3 C4 C5 C6 T7 T8 "
    "CP1 CP2 CP3 CP4 CP5 CP6 TP7 TP8 Pz P3 P4 P5 P6 P7 P8 POz PO3 PO4 PO5 PO6 PO7 PO8 Oz O1 O2"
).split()
PEOPLE = ("sub-hc01", "sub-hc02", "sub-hc03", "sub-st01", "sub-st02", "sub-st03")
CODES = {0: ("2", "10"), 1: ("4", "5"), 2: ("6", "8"), 3: ("9", "7")}  # class -> (left, right)
SHAPE = {0: (0.55, 260.0), 1: (0.9, 420.0), 2: (0.75, 180.0), 3: (0.65, -240.0)}  # class -> swing time (s), peak rotation (deg/s)


def _schedule() -> list[tuple[float, float, str, int, int]]:
    """(start, end, code, class, leg); class -1 for turns and rest."""
    rows, t, leg = [(0.5, 8.0, "0", -1, 0)], 10.0, 0

    def moves(c: int, n: int, every: float):
        nonlocal t, leg
        for _ in range(n):
            rows.append((t, t + SHAPE[c][0], CODES[c][leg], c, leg))
            t += every
            leg = 1 - leg

    def turn():
        nonlocal t
        rows.append((t, t + 1.5, "3", -1, 0))
        t += 2.0

    moves(0, 6, 0.9); turn(); moves(0, 8, 0.9); turn()
    moves(1, 5, 2.4); turn(); moves(1, 5, 2.4); turn()
    for _ in range(5):
        moves(2, 1, 2.2); moves(3, 1, 2.2)
    turn()
    for _ in range(5):
        moves(3, 1, 2.2); moves(2, 1, 2.2)
    return rows


def _signals(rng: np.random.Generator, seconds: int, rows) -> tuple[np.ndarray, list[str], list[str]]:
    n = seconds * FS_RAW
    t = np.arange(n) / FS_RAW
    swing = np.zeros((2, 4, n))  # leg x class x time
    for start, _, _, c, leg in rows:
        if c >= 0:
            length, _ = SHAPE[c]
            for who, delay, size in ((leg, 0.0, 1.0), (1 - leg, length, 0.6)):  # the other leg follows
                x = (t - start - delay) / length
                swing[who, c] += size * np.where((x > 0) & (x < 1), np.sin(np.pi * np.clip(x, 0, 1)), 0)
    size = rng.normal(1, 0.1)
    data, names, kinds = [], [], []
    eeg = np.cumsum(rng.normal(0, 1, (len(EEG_NAMES), n)), axis=1)
    eeg -= np.linspace(0, 1, n) * eeg[:, -1:]
    data.append(5 * eeg / eeg.std(1, keepdims=True) + 8 * np.sin(2 * np.pi * 10 * t) + rng.normal(0, 3, eeg.shape))
    names += EEG_NAMES; kinds += ["EEG"] * len(EEG_NAMES)
    emg = np.stack([rng.normal(0, 1, n) * (4 + 40 * (swing[k // 4] * np.roll([1.0, 1.4, 0.8, 0.5], k % 4)[:, None]).sum(0)) for k in range(8)])
    data.append(emg)
    names += [f"EMG{m}" for m in MODULES]; kinds += ["EMG"] * 8
    for sensor in ("ACC", "GYR", "MAG"):
        for k, m in enumerate(MODULES):
            leg, sign = k // 4, MIRROR_SIGN if k >= 4 else np.ones(6)
            turn = sum(size * SHAPE[c][1] * swing[leg, c] for c in range(4))
            lift = sum(a * swing[leg, c] for c, a in enumerate((0.2, 0.7, 0.9, -0.4)))
            if sensor == "ACC":
                xyz = np.stack([0.15 + 0.3 * lift, 0.95 + 0.2 * lift, 0.2 + 0.5 * lift]) * sign[:3, None] + rng.normal(0, 0.02, (3, n))
            elif sensor == "GYR":
                xyz = np.stack([0.15 * turn, 0.1 * turn, turn]) * sign[3:, None] + rng.normal(0, 3, (3, n))
            else:
                xyz = rng.normal(0, 0.01, (3, n)) + np.array([0.3, -0.2, 0.4])[:, None]
            data.append(xyz)
            names += [f"{sensor}-{a}{m}" for a in "XYZ"]; kinds += [sensor] * 3
    return np.concatenate(data).astype(np.float32), names, kinds


def _tsv(rows: list[dict]) -> str:
    out = io.StringIO()
    w = csv.DictWriter(out, list(rows[0]), delimiter="\t", lineterminator="\n")
    w.writeheader(); w.writerows(rows)
    return out.getvalue()


def make_dataset(where: str | Path, people: tuple[str, ...] = PEOPLE, zipped: bool = False) -> Path:
    """Write the made-up dataset as a folder, or as one ZIP with a top folder like the real download."""
    where = Path(where)
    files: dict[str, bytes] = {}
    table = []
    for i, p in enumerate(people):
        sick = p.startswith("sub-st")
        table.append({"participant_id": p, "group": "stroke" if sick else "healthy", "age": 55 + i, "sex": "MF"[i % 2],
                      "affected_side": ("left", "right")[i % 2] if sick else "n/a", "fma_le": 24 + i if sick else "n/a",
                      "bbs": 40 + i if sick else "n/a", "fac": 2 + i % 3 if sick else "n/a", "borg": "n/a",
                      "days_from_symptom_onset_to_recording": 3 + i if sick else "n/a"})
        rng, rows = np.random.default_rng(i), _schedule()
        seconds = int(rows[-1][1]) + 4
        data, names, kinds = _signals(rng, seconds, rows)
        limits = np.array([{"EEG": 5000, "EMG": 5000, "ACC": 16, "GYR": 2000, "MAG": 10}[k] for k in kinds], dtype=float)
        stem = f"{p}/ses-01/eeg/{p}_ses-01_task-locomotion"
        files[f"{stem}_eeg.bdf"] = write_bdf(data, names, FS_RAW, limits)
        bad = {"EMG10"} if i == 1 else set()
        files[f"{stem}_channels.tsv"] = _tsv([{"name": n, "type": k if k in ("EEG", "EMG") else "MISC", "units": "n/a",
                                              "status": "bad" if n in bad or (n == "T7" and i == 0) else "good"} for n, k in zip(names, kinds, strict=True)]).encode()
        events = [{"onset": round(t, 3), "duration": 0, "trial_type": c} for s, e, code, _, _ in rows for t, c in ((s, code), (e, code + "e"))]
        files[f"{stem}_events.tsv"] = _tsv(sorted(events, key=lambda r: r["onset"])).encode()
    files["participants.tsv"] = _tsv(table).encode()
    if zipped:
        where.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(where, "w") as z:  # not compressed: noise does not shrink
            for name, content in files.items():
                z.writestr(f"dataset_v1/{name}", content)
        return where
    for name, content in files.items():
        path = where / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return where
