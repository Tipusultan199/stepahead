"""EEG cleaning as one spatial matrix.

Interpolating bad electrodes, re-referencing and removing ICA components are all weighted sums over electrodes. They are
therefore folded into a single electrode x electrode matrix, estimated once per recording and then applied to causally
filtered data. The matrix is fitted offline, which is fine here: EEG is only ever used by the teacher during training.
"""

from __future__ import annotations

import numpy as np

from .signals import band_sos, notch_sos, zero_phase

# Same rejection rule as the dataset authors' released pipeline.
ICLABEL_THRESHOLDS = {
    "eye blink": 0.90,
    "muscle artifact": 0.90,
    "heart beat": 0.95,
    "line noise": 0.95,
    "channel noise": 0.90,
}
MAX_EXCLUDED = 10
MAX_EXCLUDED_FRACTION = 0.20


def ica_available() -> bool:
    try:
        import mne  # noqa: F401
        import mne_icalabel  # noqa: F401
    except ImportError:
        return False
    return True


def simple_matrix(bad: np.ndarray) -> np.ndarray:
    """Common average over good electrodes; bad electrodes become that average, which is zero after re-referencing."""
    n = len(bad)
    good = ~bad
    keep = np.diag(good.astype(float))
    return keep - np.outer(good.astype(float), good.astype(float)) / max(good.sum(), 1) if n else keep


def ica_matrix(x: np.ndarray, names: list[str], bad: np.ndarray, fs: float, seed: int = 97) -> tuple[np.ndarray, dict]:
    """Interpolation, average reference and ICA + ICLabel cleaning for ``x`` (electrodes x samples, microvolt)."""
    import mne
    from mne_icalabel import label_components

    def linear_part(function, sfreq=fs) -> np.ndarray:
        """Matrix of a (possibly affine) operation on electrodes, read off by applying it to unit inputs."""
        n = len(names)
        probe = np.concatenate([np.eye(n), np.zeros((n, 1))], axis=1) * 1e-6
        raw = mne.io.RawArray(probe, mne.create_info(list(names), sfreq, "eeg"), verbose="ERROR")
        raw.set_montage("standard_1020", verbose="ERROR")
        out = function(raw).get_data() * 1e6
        return out[:, :n] - out[:, n:]

    def interpolate(raw):
        raw.info["bads"] = [n for n, b in zip(names, bad, strict=True) if b]
        return raw.interpolate_bads(reset_bads=True, mode="accurate", verbose="ERROR") if bad.any() else raw

    n = len(names)
    base = (np.eye(n) - np.ones((n, n)) / n) @ linear_part(interpolate)

    y = zero_phase(zero_phase(x.astype(np.float64), notch_sos(fs, 101.0)), band_sos(1.0, 100.0, fs))
    step = int(fs // 250)
    fit = mne.io.RawArray(base @ y[:, ::step] * 1e-6, mne.create_info(list(names), fs / step, "eeg"), verbose="ERROR")
    fit.set_montage("standard_1020", verbose="ERROR")
    fit.set_eeg_reference("average", projection=False, verbose="ERROR")
    # Windows with extreme swings would dominate the decomposition, as in the authors' pipeline.
    width = int(2 * fit.info["sfreq"])
    blocks = fit.get_data()[:, : fit.n_times // width * width].reshape(n, -1, width) * 1e6
    noisy = np.ptp(blocks, axis=-1).max(axis=0) > 500.0
    if (~noisy).sum() * 2 >= 120:  # keep them all when less than two clean minutes would remain
        clean = blocks[:, ~noisy].reshape(n, -1) * 1e-6
        raw_fit = mne.io.RawArray(clean, fit.info.copy(), verbose="ERROR")
    else:
        raw_fit = fit
    ica = mne.preprocessing.ICA(
        method="infomax", fit_params={"extended": True}, random_state=seed, max_iter=512, verbose="ERROR"
    )
    ica.fit(raw_fit, verbose="ERROR")
    labels = label_components(raw_fit, ica, method="iclabel")
    scored = [
        (float(p), i)
        for i, (label, p) in enumerate(zip(labels["labels"], labels["y_pred_proba"], strict=True))
        if p >= ICLABEL_THRESHOLDS.get(label, 2.0)
    ]
    limit = min(MAX_EXCLUDED, int(MAX_EXCLUDED_FRACTION * ica.n_components_))
    exclude = sorted(i for _, i in sorted(scored, reverse=True)[:limit])
    matrix = linear_part(lambda raw: ica.apply(raw, exclude=exclude, verbose="ERROR"), fit.info["sfreq"]) @ base
    if not np.isfinite(matrix).all():
        raise ValueError("the ICA solution holds invalid numbers")
    names_found = {label: labels["labels"].count(label) for label in sorted(set(labels["labels"]))}
    return matrix, {"components": int(ica.n_components_), "excluded": len(exclude), "labels": names_found}
