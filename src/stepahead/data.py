"""All prepared recordings on one device, plus cross-validation folds and window sampling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .constants import DEV_SUBJECTS, FS, MIRROR_ORDER, MIRROR_SIGN

POST = 124  # input frames after foot lift (10 ms each)
OUTPUT_MS = 20  # the network gives one decision every 20 ms
N_WEAR = 12  # per module: ACC xyz, GYR xyz, |ACC|, |GYR|, four EMG bands
EMG_SLICE = slice(8, 12)
IMU_SLICE = slice(0, 8)


def load_person(path: Path) -> dict[str, np.ndarray]:
    """One person's model inputs.

    Motion signals stay in physical units, so a motion-only model needs no calibration. EMG and EEG have no common scale
    across people; they are scaled with the opening rest and the first walking pass, without using any labels.
    """
    with np.load(path) as f:
        d = {k: f[k] for k in f.files if not k.startswith(("rx_", "tx_"))}
    acc, gyr, emg, eeg = (d[k].astype(np.float32) for k in ("acc", "gyr", "emg", "eeg"))
    # Express the right leg in the left leg's mirrored frame, so both legs mean the same thing to a shared encoder.
    acc[:, 4:] *= MIRROR_SIGN[:3]
    gyr[:, 4:] *= MIRROR_SIGN[3:]
    a, b = d["walk_frames"]
    mean, sd = emg[a:b].mean(0), emg[a:b].std(0)
    emg = np.clip((emg - mean) / np.maximum(sd, 0.1), -6, 6)
    emg[:, d["emg_bad"]] = 0
    r0 = int(d["ev_rest"][0, 0] // 10) if len(d["ev_rest"]) else 0
    calm = np.concatenate([eeg[r0 : r0 + 3000], eeg[a:b]])
    spread = np.median(np.abs(calm - np.median(calm, axis=0)), axis=0) * 1.4826
    eeg = np.clip(eeg / np.maximum(spread, 0.05), -6, 6)
    eeg[:, d["eeg_bad"]] = 0
    norms = np.stack([np.linalg.norm(acc, axis=-1), np.linalg.norm(gyr, axis=-1)], axis=-1)
    d["wear"] = np.concatenate([acc, gyr, norms, emg], axis=-1)
    d["eeg"] = eeg
    return d


def smoothed_activity(wear: np.ndarray) -> np.ndarray:
    """Measured activity of the eight muscles for a whole recording, outputs x 8 (the target of the muscle networks)."""
    x = wear[: len(wear) // 2 * 2, :, EMG_SLICE].mean(-1)
    total = np.cumsum(np.concatenate([np.zeros((1, 8)), np.pad(x, ((2, 2), (0, 0)), mode="edge")]), axis=0)
    return ((total[6:] - total[:-6]) / 6)[::2].astype(np.float32)


def read_participants(cache: str | Path) -> list[dict]:
    return json.loads((Path(cache) / "participants.json").read_text(encoding="utf-8"))


@dataclass
class Folds:
    train: list[np.ndarray]  # person indices
    test: list[np.ndarray]


def make_folds(subjects: list[str], k: int, seed: int = 0, evaluate: str = "held_out") -> Folds:
    """Person-level folds, balanced between patients and healthy adults.

    ``held_out``: only people outside the development set are ever tested; the development people always train.
    ``dev``: only the development people are used at all (for design work).
    ``all``: everyone is tested once (for the shortcut checks, which involve no model of ours).
    """
    dev = np.array([s in DEV_SUBJECTS for s in subjects])
    stroke = np.array([s.startswith("sub-st") for s in subjects])
    if evaluate == "all":
        pool, always = np.arange(len(subjects)), np.array([], dtype=int)
    elif evaluate == "dev" or dev.all():
        pool, always = np.flatnonzero(dev), np.array([], dtype=int)
    else:
        pool, always = np.flatnonzero(~dev), np.flatnonzero(dev)
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(pool[stroke[pool]]), rng.permutation(pool[~stroke[pool]])])
    k = min(k, len(pool))
    test = [np.sort(order[i::k]) for i in range(k)]
    train = [np.sort(np.concatenate([np.setdiff1d(pool, t), always])) for t in test]
    return Folds(train, test)


class Store:
    """Every person's frames in one tensor per signal; movements are looked up by global frame index."""

    def __init__(self, cache: str | Path, device: str = "cpu", subjects: list[str] | None = None,
                 with_eeg: bool = True, half: bool | None = None):
        table = read_participants(cache)
        self.subjects = [r["participant_id"] for r in table if (Path(cache) / f"{r['participant_id']}.npz").exists()]
        if subjects is not None:
            self.subjects = [s for s in self.subjects if s in set(subjects)]
        if not self.subjects:
            raise SystemExit(f"no prepared recordings in {cache}; run: stepahead prepare")
        self.people = {r["participant_id"]: r for r in table}
        self.stroke = np.array([s.startswith("sub-st") for s in self.subjects])
        half = device.startswith("cuda") if half is None else half  # half precision keeps all 70 people under 2 GB
        kind = torch.float16 if half else torch.float32
        wear, eeg, starts, labels, person, calib, sides, quiet, emg_ok, offset = [], [], [], [], [], [], [], [], [], 0
        self.offsets, self.lengths, self.raw_events = [], [], []
        for i, s in enumerate(self.subjects):
            d = load_person(Path(cache) / f"{s}.npz")
            wear.append(torch.from_numpy(d["wear"]).to(device, kind))
            if with_eeg:
                eeg.append(torch.from_numpy(d["eeg"]).to(device, kind))
            starts.append(offset + d["ev_start"] // 10)
            labels.append(d["ev_label"]); calib.append(d["ev_calibration"]); sides.append(d["ev_side"])
            quiet.append(d["ev_quiet"]); emg_ok.append(~d["emg_bad"])
            person.append(np.full(len(d["ev_label"]), i))
            self.offsets.append(offset); self.lengths.append(len(d["wear"]))
            self.raw_events.append({k[3:]: v for k, v in d.items() if k.startswith("ev_")})
            offset += len(d["wear"])
        self.device = device
        self.wear = torch.cat(wear)
        self.eeg = torch.cat(eeg) if with_eeg else None
        self.start = np.concatenate(starts)
        self.label = np.concatenate(labels)
        self.person = np.concatenate(person)
        self.calibration = np.concatenate(calib)
        self.side = np.concatenate(sides)
        self.quiet_ms = np.concatenate(quiet)
        self.emg_ok = torch.as_tensor(np.stack(emg_ok), device=device)  # person x muscle
        self.person_t = torch.as_tensor(self.person, device=device)
        self._start = torch.as_tensor(self.start, device=device)
        self.label_t = torch.as_tensor(self.label, device=device)

    def events_of(self, people: np.ndarray, scored_only: bool = False) -> np.ndarray:
        keep = np.isin(self.person, people)
        return np.flatnonzero(keep & ~self.calibration) if scored_only else np.flatnonzero(keep)

    def cut(self, start: torch.Tensor, length: int, modules: tuple[int, ...]) -> torch.Tensor:
        """Wearable signals from global frame ``start`` on: rows x modules x features x frames."""
        t = start[:, None] + torch.arange(length, device=self.device)
        return self.wear[t][:, :, list(modules)].permute(0, 2, 3, 1).float()

    def _first(self, events: torch.Tensor, pre: int, shift: torch.Tensor | None) -> torch.Tensor:
        return self._start[events] - pre + (0 if shift is None else shift)

    def windows(self, events: torch.Tensor, modules: tuple[int, ...], pre: int = 0, post: int = POST,
                shift: torch.Tensor | None = None) -> torch.Tensor:
        """The same around movements: from ``pre`` frames before foot lift to ``post`` frames after it."""
        return self.cut(self._first(events, pre, shift), pre + post, modules)

    def eeg_windows(self, events: torch.Tensor, pre: int = 0, post: int = POST,
                    shift: torch.Tensor | None = None) -> torch.Tensor:
        t = self._first(events, pre, shift)[:, None] + torch.arange(pre + post, device=self.device)
        return self.eeg[t].transpose(1, 2).float()


def mirror_modules(modules: tuple[int, ...]) -> list[int]:
    """Where each used module goes when left and right are swapped (positions within ``modules``)."""
    swapped = [MIRROR_ORDER[m] for m in modules]
    return [modules.index(m) for m in swapped] if set(swapped) == set(modules) else list(range(len(modules)))


def frame_of(ms: int, pre: int = 0) -> int:
    """Index of the newest output that is available ``ms`` after foot lift (inputs start ``pre`` frames before it)."""
    return (ms + pre * 1000 // FS) // OUTPUT_MS - 1
