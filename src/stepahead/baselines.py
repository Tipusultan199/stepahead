"""The dataset authors' released baseline, re-created: hand-made features (for EEG, filter-bank common spatial patterns)
and a linear SVM.

Differences from their script, kept small and stated in docs/METHODS.md: the folds are ours (the same ones the networks
use), all people are pooled instead of analyzing the two cohorts separately, step descent is a fourth class, and shorter
windows are evaluated too. Sampling, imputation, scaling and the classifier follow their code.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import make_folds
from .machine import pool
from .prepare import EEG_WINDOWS_MS

SENSOR_SETS = {
    # name: (feature blocks, modules)
    "emg": (("emg",), range(8)),
    "env": (("env",), range(8)),
    "imu+mag": (("acc", "gyr", "mag"), range(8)),
    "imu": (("acc", "gyr"), range(8)),
    "mag": (("mag",), range(8)),
    "shin imu": (("acc", "gyr"), (0, 4)),
    "shin imu+env": (("acc", "gyr", "env"), (0, 4)),
}


def seed_of(*parts) -> int:
    """A seed that does not change between Python sessions (unlike ``hash``)."""
    return zlib.crc32("|".join(map(str, parts)).encode())


class RecipeFeatures:
    """Per-person feature tables written by ``prepare``."""

    def __init__(self, cache: str | Path, subjects: list[str]):
        self.subjects = subjects
        self.data = []
        for s in subjects:
            with np.load(Path(cache) / f"{s}.npz") as f:
                self.data.append({k: f[k] for k in f.files if k.startswith(("rx_", "tx_", "ev_")) or k == "emg_bad"})
        self.label = np.concatenate([d["ev_label"] for d in self.data])
        self.person = np.concatenate([np.full(len(d["ev_label"]), i) for i, d in enumerate(self.data)])
        self.calibration = np.concatenate([d["ev_calibration"] for d in self.data])

    def _block(self, d: dict, prefix: str, name: str, modules, ms: int | None) -> np.ndarray:
        x = d[f"{prefix}_{name}" + (f"_{ms}" if ms else "")].astype(np.float64)  # events x channels x features
        if name in ("emg", "env"):
            x = x.copy()
            x[:, d["emg_bad"]] = np.nan  # as in the original: unusable channels are imputed, not zero-filled
            return x[:, list(modules)].reshape(len(x), -1)
        return x.reshape(len(x), 8, 3, -1)[:, list(modules)].reshape(len(x), -1)

    def matrix(self, sensors: str, ms: int) -> np.ndarray:
        blocks, modules = SENSOR_SETS[sensors]
        return np.concatenate([np.concatenate([self._block(d, "rx", b, modules, ms) for b in blocks], axis=1) for d in self.data])

    def turns(self, sensors: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Features of the turns, with the task block each one happened in and the person."""
        x, y, p = [], [], []
        for i, d in enumerate(self.data):
            if "tx_acc" not in d:
                continue
            if sensors == "eeg":
                x.append(d["tx_eeg"].reshape(len(d["tx_eeg"]), -1).astype(np.float64))
            else:
                blocks, modules = SENSOR_SETS[sensors]
                x.append(np.concatenate([self._block(d, "tx", b, modules, None) for b in blocks], axis=1))
            y.append(d["ev_turn_block"]); p.append(np.full(len(d["ev_turn_block"]), i))
        return np.concatenate(x), np.concatenate(y), np.concatenate(p)


def balanced_rows(label: np.ndarray, person: np.ndarray, rows: np.ndarray, seed: int) -> np.ndarray:
    """Authors' sampling: thin out walking within each person, then equalize the classes of the training set."""
    rng = np.random.default_rng(seed)
    kept = []
    for p in np.unique(person[rows]):
        mine = rows[person[rows] == p]
        counts = np.bincount(label[mine], minlength=4)
        target = counts[1:][counts[1:] > 0].min() if (counts[1:] > 0).any() else counts[0]
        walk = mine[label[mine] == 0]
        kept += [rng.choice(walk, target, replace=False) if len(walk) > target else walk, mine[label[mine] != 0]]
    rows = np.concatenate(kept)
    n = min(np.sum(label[rows] == c) for c in np.unique(label[rows]))
    return np.concatenate([rng.choice(rows[label[rows] == c], n, replace=False) for c in np.unique(label[rows])])


def make_svm(c: float = 1.0) -> object:
    # keep_empty_features=False drops columns that are entirely missing in training, as the original does.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(C=c, kernel="linear", class_weight="balanced"))


def fit_predict(x: np.ndarray, label: np.ndarray, person: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int) -> np.ndarray:
    rows = balanced_rows(label, person, train, seed)
    return make_svm().fit(x[rows], label[rows]).predict(x[test])


def _full(upper: np.ndarray) -> np.ndarray:
    """Symmetric matrices from their stored upper triangles."""
    n = int((np.sqrt(8 * upper.shape[-1] + 1) - 1) / 2)
    out = np.zeros((*upper.shape[:-1], n, n))
    i, j = np.triu_indices(n)
    out[..., i, j] = out[..., j, i] = upper
    return out


def spatial_filters(cov: np.ndarray, label: np.ndarray, shrink: float = 0.05) -> np.ndarray:
    """One common-spatial-pattern filter per class (that class against the others), classes x electrodes."""
    mean = np.stack([cov[label == c].mean(0) for c in np.unique(label)])
    n = mean.shape[-1]
    mean = (1 - shrink) * mean + shrink * np.trace(mean, axis1=1, axis2=2)[:, None, None] / n * np.eye(n)
    # the filter with the largest share of this class's power in the power of all classes, or the smallest if that stands out more
    chosen = []
    for own in mean:
        value, vector = eigh(own, mean.sum(0))
        far = np.abs(value - np.median(value))
        chosen.append(vector[:, 0 if far[0] > far[-1] else -1])
    return np.stack(chosen)


_FEATURES: RecipeFeatures | None = None


def _load(cache: str, subjects: list[str]) -> None:
    global _FEATURES
    _FEATURES = RecipeFeatures(cache, subjects)


def _eeg_fold(f: RecipeFeatures, ms: int, train_rows: np.ndarray, test_rows: np.ndarray, seed: int) -> np.ndarray:
    """Spatial filters and classifier are both fitted on the same balanced training movements."""
    rows = balanced_rows(f.label, f.person, train_rows, seed)
    stored = np.concatenate([d[f"rx_eegcov_{ms}"] for d in f.data])
    train, test = [], []
    for band in range(stored.shape[1]):
        a, b = _full(stored[rows, band]), _full(stored[test_rows, band])
        w = spatial_filters(a, f.label[rows])
        for out, c in ((train, a), (test, b)):
            out.append(np.log(np.maximum(np.einsum("fe,neg,fg->nf", w, c, w), 1e-12)))
    return make_svm().fit(np.concatenate(train, axis=1), f.label[rows]).predict(np.concatenate(test, axis=1))


def _fold(job) -> dict:
    sensors, ms, k, train, test = job
    f, seed = _FEATURES, seed_of("recipe", sensors, ms, k)
    rows = np.flatnonzero(np.isin(f.person, test) & ~f.calibration)
    learn = np.flatnonzero(np.isin(f.person, train))
    if sensors == "eeg":
        guess = _eeg_fold(f, ms, learn, rows, seed)
    else:
        guess = fit_predict(f.matrix(sensors, ms), f.label, f.person, learn, rows, seed)
    return {"sensors": sensors, "ms": ms, "guess": guess, "label": f.label[rows], "person": f.person[rows]}


def run_baselines(cache: str, out: str, folds: int, evaluate: str, windows: tuple[int, ...], workers: int = 4) -> None:
    from .audit import people_in

    subjects = people_in(cache)
    f = make_folds(subjects, folds, evaluate=evaluate)
    jobs = [(s, ms, k, f.train[k], f.test[k]) for s in (*SENSOR_SETS, "eeg") for ms in windows
            if s != "eeg" or ms in EEG_WINDOWS_MS for k in range(len(f.test))]
    parts: dict[tuple[str, int], list[dict]] = {}
    with pool(workers, _load, (cache, subjects)) as processes:
        for r in processes.map(_fold, jobs):
            parts.setdefault((r["sensors"], r["ms"]), []).append(r)
    arrays = {}
    for (s, ms), rs in parts.items():
        for k in ("guess", "label", "person"):
            arrays[f"{s}|{ms}|{k}"] = np.concatenate([r[k] for r in rs])
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out) / "baselines.npz", subjects=np.array(subjects), **arrays)
    print(f"  {len(jobs)} SVMs fitted ({len(parts)} settings x {len(f.test)} folds)", flush=True)
