"""Do the trained networks use the clock?

Everyone did the tasks in the same order, and ``audit`` finds that a turn gives its task block away a little more often
than chance. Two checks ask whether this matters for the two-sensor networks that were evaluated:

* ``on_turns``: the networks are given turns. A turn is none of the four movements and looks much the same in every
  block, but a network that reads the clock would still lean towards the block the turn came from.
* ``mix_ups``: obstacles came right before steps. If the clock mattered, the last obstacles would be mistaken for step
  ups more often than the first ones, and the first step ups for obstacles more often than the last ones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax
from scipy.stats import rankdata

from .constants import FS
from .data import frame_of, load_person
from .model import load_model

BLOCK = np.array([0, 1, 2, 2])  # the task block of each movement: walking, obstacles, steps (up and down)


def block_scores(logits: np.ndarray) -> np.ndarray:
    """Log probability of each task block from the four movement outputs."""
    p = log_softmax(logits.astype(np.float64), axis=-1)
    return np.stack([p[:, 0], p[:, 1], np.logaddexp(p[:, 2], p[:, 3])], axis=1)


def lean(score: np.ndarray, block: np.ndarray) -> float:
    """How often a block's score is higher for a row of that block than for a row of another one: 0.5 is chance, 1 is always."""
    out = []
    for b in np.unique(block):
        own = block == b
        if own.all():
            return float("nan")  # nothing to compare with
        out.append((rankdata(score[:, b])[own].mean() - (own.sum() + 1) / 2) / (~own).sum())
    return float(np.mean(out)) if out else float("nan")


@torch.no_grad()
def on_turns(r, cache: str | Path, ms: int) -> np.ndarray:
    """``lean`` for the turns of each person, from the networks that never saw this person, ``ms`` after the turn started."""
    nets = [load_model(f) for f in sorted((r.run / "raw" / "shin_imu").glob("f*_s*.pt"))]
    out = []
    for name in (r.subjects[p] for p in r.people):
        d = load_person(Path(cache) / f"{name}.npz")
        scores = []
        if len(d["ev_turn_start"]):
            turns = np.stack([d["wear"][t : t + ms * FS // 1000] for t in d["ev_turn_start"] // 10])
            x = torch.from_numpy(turns).permute(0, 2, 3, 1)  # turns x modules x features x frames
            scores = [lean(block_scores(net(x[:, list(net.modules_used)])[:, :4, -1].numpy()), d["ev_turn_block"])
                      for net, unseen in nets if name in unseen]
        out.append(np.mean(scores) if scores else np.nan)
    return np.array(out)


def on_movements(r, ms: int) -> np.ndarray:
    """The same number for the real movements, to show what a clear signal looks like."""
    seeds = [[lean(block_scores(d["x"][m, frame_of(ms)]), BLOCK[d["label"][m]]) for m in (d["person"] == p for p in r.people)]
             for d in r.by_seed("shin_imu").values()]
    return np.mean(seeds, axis=0)


def mix_ups(r, ms: int) -> np.ndarray:
    """Share of obstacle/step-up mix-ups that follow the clock minus those that go against it; 0 if the clock does not matter."""
    seeds = []
    for d in r.by_seed("shin_imu").values():
        order = np.argsort(d["event"])  # the movements of a person are numbered in the order they were made
        guess, label, person = d["x"][order, frame_of(ms)].argmax(-1), d["label"][order], d["person"][order]
        row = []
        for p in r.people:
            parts = []
            for true, other, sign in ((1, 2, 1), (2, 1, -1)):
                wrong = guess[(person == p) & (label == true)] == other
                half = len(wrong) // 2
                parts.append(sign * (wrong[-half:].mean() - wrong[:half].mean()) if half else np.nan)
            row.append(np.mean(parts))
        seeds.append(row)
    return np.mean(seeds, axis=0)


def clock(r, cache: str | Path, ms: int) -> dict:
    return {"ms": ms, "turns": r.split(on_turns(r, cache, ms)), "movements": r.split(on_movements(r, ms)), "mix_ups": r.split(mix_ups(r, ms))}
