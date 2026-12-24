"""Checks for shortcuts: could a model score well without recognizing the movement?

Everyone in this dataset did the tasks in the same order (walking, then obstacles, then steps), so the class is also a
clock. Three checks:

* ``order``: where in the session each class sits.
* ``turns``: people turn around in all three blocks. A turn is the same movement each time, so if a classifier can tell
  from a turn which block it belongs to, the signals carry the time or place of recording and not only movement.
* ``mirror``: the sensor axes of the two legs should be mirror images, which the left-right augmentation relies on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baselines import RecipeFeatures, make_svm, seed_of
from .constants import CLASSES, MIRROR_SIGN
from .data import make_folds, read_participants
from .machine import pool

TURN_SENSORS = ("imu", "mag", "emg", "env", "eeg")


def people_in(cache: str | Path) -> list[str]:
    return [r["participant_id"] for r in read_participants(cache) if (Path(cache) / f"{r['participant_id']}.npz").exists()]


def balanced_accuracy(label: np.ndarray, guess: np.ndarray) -> float:
    return float(np.mean([(guess[label == c] == c).mean() for c in np.unique(label)]))


def _turn_check(job) -> tuple[str, list[float], list[float]]:
    cache, sensors, folds = job
    subjects = people_in(cache)
    x, y, person = RecipeFeatures(cache, subjects).turns(sensors)
    f = make_folds(subjects, folds, evaluate="all")
    real, mixed = [], []
    for k, (train, test) in enumerate(zip(f.train, f.test, strict=True)):
        rng = np.random.default_rng(seed_of("turns", k))
        rows = np.flatnonzero(np.isin(person, train))
        n = min(np.sum(y[rows] == c) for c in range(3))
        rows = np.concatenate([rng.choice(rows[y[rows] == c], min(n, 400), replace=False) for c in range(3)])
        for scores, target in ((real, y[rows]), (mixed, rng.permutation(y[rows]))):
            guess = make_svm(0.01).fit(x[rows], target).predict(x)
            scores += [balanced_accuracy(y[person == p], guess[person == p]) for p in test if len(np.unique(y[person == p])) == 3]
    return sensors, real, mixed


def _waveforms(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Average shin signals around walking steps: the left sensor on left steps, the right one on right steps."""
    with np.load(path) as d:
        signal = np.concatenate([d["acc"][:, (0, 4)], d["gyr"][:, (0, 4)]], axis=-1).astype(np.float64)
        start, label, side = d["ev_start"] // 10, d["ev_label"], d["ev_side"]
    both = []
    for s in (0, 1):
        rows = start[(label == 0) & (side == s)]
        if len(rows) < 3:
            return None
        both.append(np.mean([signal[r - 20 : r + 100, s] for r in rows], axis=0))
    return both[0], both[1]


def run_audit(cache: str, out: str, workers: int = 4, folds: int = 10) -> dict:
    subjects = people_in(cache)
    report: dict = {"people": len(subjects)}
    position: dict[str, list[float]] = {c: [] for c in CLASSES}
    minutes, movements, lead = 0.0, np.zeros(4, dtype=int), []
    pairs = []
    for s in subjects:
        with np.load(Path(cache) / f"{s}.npz") as d:
            n = len(d["emg"]) * 10
            minutes += n / 60000
            for c, name in enumerate(CLASSES):
                rows = d["ev_label"] == c
                movements[c] += rows.sum()
                position[name] += (d["ev_start"][rows] / n).tolist()
            steps = np.isin(d["ev_label"], (1, 2))
            share = d["ev_side"][steps].mean()
            lead.append({"person": s, "same_leg": float(max(share, 1 - share))})
        w = _waveforms(Path(cache) / f"{s}.npz")
        if w is not None:
            pairs.append(w)
    report["hours"] = round(minutes / 60, 2)
    report["movements"] = dict(zip(CLASSES, movements.tolist(), strict=True))
    report["order"] = {c: [round(float(q), 3) for q in np.quantile(v, (0.05, 0.5, 0.95))] for c, v in position.items()}
    report["leading_leg"] = lead

    left, right = (np.mean([p[i] for p in pairs], axis=0) for i in (0, 1))
    r = [float(np.corrcoef(left[:, a], right[:, a])[0, 1]) for a in range(6)]
    report["mirror"] = {"axes": ["ACC-X", "ACC-Y", "ACC-Z", "GYR-X", "GYR-Y", "GYR-Z"], "correlation": [round(v, 3) for v in r],
                        "signs_as_expected": bool(np.all(np.sign(r) == MIRROR_SIGN))}

    table = {r["participant_id"]: r for r in read_participants(cache)}
    groups = {}
    for g in ("stroke", "healthy"):
        rows = [table[s] for s in subjects if table[s]["group"] == g]
        if rows:
            groups[g] = {"n": len(rows), "male": sum(r["sex"] == "M" for r in rows),
                         "age_median": float(np.median([float(r["age"]) for r in rows]))}
    report["groups"] = groups

    with pool(workers) as processes:
        turns = {}
        for name, real, mixed in processes.map(_turn_check, [(cache, s, folds) for s in TURN_SENSORS]):
            turns[name] = {"per_person": real, "mean": float(np.mean(real)), "shuffled_labels": float(np.mean(mixed)), "chance": 1 / 3}
            print(f"  turns -> block, {name:4s} {np.mean(real):.3f}  (chance 0.333, shuffled labels {np.mean(mixed):.3f})", flush=True)
    report["turns"] = turns
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"  mirror check: signs as expected = {report['mirror']['signs_as_expected']}, r = {report['mirror']['correlation']}")
    return report
