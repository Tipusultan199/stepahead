"""Filters and window features.

Two families, on purpose:

* ``causal_*`` functions only use past samples. Everything a wearable model sees goes through these, so the reported
  decision times are ones a real device could reach.
* ``recipe_*`` functions re-create the zero-phase filters and hand-made features of the dataset authors' released
  baseline (MIT-licensed ``07_run_loso_task_decoding.py``), so that the comparison is with their method.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, sosfiltfilt, tf2sos

MAINS = 50.0
_TINY = np.finfo(np.float64).tiny


def notch_sos(fs: float, top: float, q: float = 30.0) -> np.ndarray:
    """Cascade of notches at the mains frequency and its harmonics below ``top``."""
    return np.vstack([tf2sos(*iirnotch(f, q, fs)) for f in np.arange(MAINS, top, MAINS)])


def band_sos(low: float | None, high: float | None, fs: float, order: int = 4) -> np.ndarray:
    if low is None:
        return butter(order, high, "lowpass", fs=fs, output="sos")
    if high is None:
        return butter(order, low, "highpass", fs=fs, output="sos")
    return butter(order, [low, high], "bandpass", fs=fs, output="sos")


def causal_filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Forward-only filtering of channels x samples, started in the steady state of the first sample."""
    zi = sosfilt_zi(sos)[:, None, :] * x[None, :, :1]
    return sosfilt(sos, x, axis=-1, zi=zi)[0]


def to_frames(x: np.ndarray, hop: int) -> np.ndarray:
    """Keep the last sample of every block of ``hop`` samples: frame k is known at time (k + 1) * hop / fs."""
    n = x.shape[-1] // hop
    return x[..., hop - 1 : n * hop : hop]


def causal_log_power(x: np.ndarray, hop: int, window: int) -> np.ndarray:
    """log10 of the mean square over the trailing ``window`` samples, once every ``hop`` samples."""
    n = x.shape[-1] // hop
    total = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x.astype(np.float64) ** 2, axis=-1)], axis=-1)
    end = (np.arange(n) + 1) * hop
    start = np.maximum(end - window, 0)
    return np.log10((total[:, end] - total[:, start]) / (end - start) + 0.1)


# --------------------------------------------------------------------------------------------------------------------
# The dataset authors' features
# --------------------------------------------------------------------------------------------------------------------
RECIPE_BANDS = {
    "emg": ((20, 60), (60, 110)),
    "env": ((0.5, 3), (3, 8)),
    "imu": ((0.5, 3), (3, 8), (8, 15)),
}
RECIPE_EEG_BANDS = ((13, 16), (16, 19), (19, 22), (22, 25), (25, 28), (28, 30))


def zero_phase(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    return sosfiltfilt(sos, x, axis=-1)


def _log_variance(x: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(x.var(axis=-1), _TINY))


def recipe_features(kind: str, x: np.ndarray, fs: float) -> np.ndarray:
    """Features of one window, channels x samples -> channels x features. ``kind`` is emg, env or imu."""
    if kind == "emg":
        columns = [np.sqrt((x**2).mean(-1)), np.abs(x).mean(-1), _log_variance(x), np.abs(np.diff(x)).sum(-1)]
    elif kind == "env":
        columns = [x.mean(-1), x.std(-1), x.max(-1), x.sum(-1) / fs, x.argmax(-1) / fs]
    elif kind == "imu":
        low, high = x.min(-1), x.max(-1)
        energy = np.log(np.maximum((x**2).sum(-1), _TINY))
        columns = [x.mean(-1), x.std(-1), low, high, high - low, energy, np.abs(np.diff(x)).sum(-1)]
    else:
        raise ValueError(kind)
    for low, high in RECIPE_BANDS[kind]:
        columns.append(_log_variance(zero_phase(x, band_sos(low, high, fs))))
    return np.stack(columns, axis=-1)
