"""Continuous mode: one network runs through a whole recording and reports, every 20 ms, the current movement and the
estimated activity of eight muscles, from two shin motion sensors.

Labels. Rests and turns are "no step movement". Time without any annotation is mostly the few steps between obstacles or
step boxes, so it only tells us that no obstacle, step up or step down is happening: there the loss accepts both
"no step movement" and "walk".
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .constants import FS_RAW
from .data import FS, OUTPUT_MS, Store
from .train import Average, Recipe, _optimizer, _step, augment, muscle_loss, smooth_activity
from .variants import Variant

LENGTH = 300  # input frames per training window (3 s)
WARM_UP = 40  # outputs at the start of a training window that are not scored
NONE, UNLABELED = 0, -1
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def output_labels(raw: dict[str, np.ndarray], n_outputs: int) -> np.ndarray:
    """Label of every output: -1 not annotated, 0 turn or rest, 1-4 walk, obstacle, ascent, descent."""
    y = np.full(n_outputs, UNLABELED, dtype=np.int64)
    per = OUTPUT_MS * FS_RAW // 1000

    def mark(start, end, value):
        for a, b in zip(start, end, strict=True):
            y[max(int(a) // per, 0) : max(int(b) // per, 0)] = value

    mark(raw["rest"][:, 0], raw["rest"][:, 1], NONE)
    mark(raw["turn_start"], raw["turn_end"], NONE)
    for c in range(4):
        keep = raw["label"] == c
        mark(raw["start"][keep], raw["end"][keep], c + 1)
    return y


def movement_loss(logits: torch.Tensor, y: torch.Tensor, smoothing: float) -> torch.Tensor:
    known = y >= 0
    loss = F.cross_entropy(logits, y.clamp(min=0), reduction="none", label_smoothing=smoothing) * known
    either = -torch.logsumexp(F.log_softmax(logits, 1)[:, :2], 1) * ~known
    return (loss + either).mean()


def fit_stream(store: Store, people: np.ndarray, v: Variant, recipe: Recipe, steps: int, seed: int):
    from dataclasses import replace

    from .model import StepNet

    recipe = replace(recipe, steps=steps)
    torch.manual_seed(seed)
    dev, rng = store.device, np.random.default_rng(seed)
    gen = torch.Generator(device=dev).manual_seed(seed)
    y_all, offsets = [], []
    pools: list[list[int]] = [[] for _ in range(6)]  # anchors: four movements, turns, anywhere
    for p in people:
        raw, off, n = store.raw_events[p], store.offsets[p], store.lengths[p]
        y_all.append(torch.as_tensor(output_labels(raw, n // 2), device=dev))
        offsets.append((off, n))
        for c in range(4):
            pools[c] += [(len(y_all) - 1, int(s) // 10) for s in raw["start"][raw["label"] == c]]
        pools[4] += [(len(y_all) - 1, int(s) // 10) for s in raw["turn_start"]]
        pools[5] += [(len(y_all) - 1, int(s)) for s in rng.integers(0, n, 100)]
    pools = [p for p in pools if p]
    net = StepNet(v.modules, v.signals, 5 + 8, recipe.width, recipe.dropout).to(dev)
    opt, plan = _optimizer(net, recipe)
    average = Average(net, recipe.ema)
    net.train()
    per = max(recipe.batch // len(pools), 1)
    span = torch.arange(LENGTH // 2, device=dev)
    begin = torch.as_tensor(np.cumsum([0] + [len(y) for y in y_all[:-1]]), device=dev)
    y_flat = torch.cat(y_all)
    for _ in range(steps):
        rows = [pool[i] for pool in pools for i in rng.integers(0, len(pool), per)]
        who = np.array([r[0] for r in rows])
        lead = rng.integers(WARM_UP * 2, LENGTH - 20, len(rows))  # the anchor can fall anywhere in the scored part
        first = np.array([r[1] for r in rows]) - lead
        first = np.clip(first, 0, np.array([offsets[w][1] for w in who]) - LENGTH - 2) // 2 * 2
        start = torch.as_tensor(first + np.array([offsets[w][0] for w in who]), device=dev)
        person = torch.as_tensor(np.asarray(people)[who], device=dev)
        flip = torch.rand(len(rows), device=dev, generator=gen) < recipe.mirror
        wear = store.cut(start, LENGTH, tuple(range(8)))
        x = augment(wear[:, list(v.modules)], v.modules, recipe, gen, flip)
        on = torch.rand(len(rows), len(v.modules), device=dev, generator=gen) >= recipe.module_drop
        on[on.sum(1) == 0] = True
        out = net(x, None, on)[:, :, WARM_UP:]
        y = y_flat[(begin[torch.as_tensor(who, device=dev)] + torch.as_tensor(first // 2, device=dev))[:, None] + span]
        loss = movement_loss(out[:, :5], y[:, WARM_UP:], recipe.smoothing)
        loss = loss + recipe.muscle_weight * muscle_loss(out[:, 5:], smooth_activity(wear)[:, :, WARM_UP:],
                                                         store.emg_ok[person], flip)
        _step(net, loss, opt, plan, average)
    net.load_state_dict(average.state)
    return net.eval()


@torch.no_grad()
def run_person(net, store: Store, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Movement probabilities (outputs x 5), estimated and measured muscle activity (outputs x 8) for a full recording."""
    n = store.lengths[p] // 2 * 2
    wear = store.cut(torch.tensor([store.offsets[p]], device=store.device), n, tuple(range(8)))
    out = net(wear[:, list(net.modules_used)])[0]
    return (out[:5].softmax(0).T.cpu().numpy(), out[5:].T.cpu().numpy(), smooth_activity(wear)[0].T.cpu().numpy())


def activations(prob: np.ndarray, threshold: float, hold: int = 3) -> list[tuple[int, int, int]]:
    """When the device would act: (class, first output, last output + 1).

    It commits once the probability of one step movement, averaged over the last ``hold`` outputs (60 ms), reaches the
    threshold, and lets go when that average falls below half the threshold or another movement reaches the threshold.
    """
    total = np.cumsum(np.vstack([np.zeros((1, prob.shape[1])), prob]), axis=0)
    end = np.arange(1, len(prob) + 1)
    begin = np.maximum(end - hold, 0)
    mean = (total[end] - total[begin]) / (end - begin)[:, None]
    best = mean[:, 1:].argmax(1) + 1
    sure = mean[np.arange(len(mean)), best] >= threshold
    starts = np.flatnonzero(sure)
    stops = [np.flatnonzero((mean[:, c] < threshold / 2) | (sure & (best != c))) for c in range(prob.shape[1])]
    found, i = [], 0
    while (k := np.searchsorted(starts, i)) < len(starts):
        since = int(starts[k])
        c = int(best[since])
        later = np.searchsorted(stops[c], since + 1)
        i = int(stops[c][later]) if later < len(stops[c]) else len(mean)
        found.append((c, since, i))
    return found


def score_stream(prob: np.ndarray, raw: dict[str, np.ndarray], threshold: float, early: int = 5) -> dict:
    """Detection of obstacles, steps up and steps down in a continuous recording.

    A movement counts as detected if the device commits to the right class between 100 ms before foot lift and the end of
    the movement. Any commitment to one of these three classes that touches no movement of that class is a false alarm.
    """
    per = OUTPUT_MS * FS_RAW // 1000
    acts = [a for a in activations(prob, threshold) if a[0] >= 2]
    detected, delays, wrong = [], [], []
    for s, e, c in zip(raw["start"], raw["end"], raw["label"], strict=True):
        if c == 0:
            continue
        a, b = int(s) // per - early, int(e) // per
        inside = [(k, i) for k, i, j in acts if i < b and j > a]
        right = [i for k, i in inside if k == c + 1]
        detected.append((c, bool(right)))
        wrong.append(any(k != c + 1 for k, _ in inside))
        if right:
            delays.append((max(right[0], a) + 1) * OUTPUT_MS - s * 1000 / FS_RAW)
    false = 0
    for k, i, j in acts:
        touch = [(int(s) // per - 15 < j and int(e) // per + 15 > i) for s, e, c in
                 zip(raw["start"], raw["end"], raw["label"], strict=True) if c + 1 == k]
        false += not any(touch)
    hits = {c: [h for k, h in detected if k == c] for c in (1, 2, 3)}
    return {"detected": float(np.mean([np.mean(h) for h in hits.values() if h])),
            "wrong": float(np.mean(wrong)), "delay_ms": float(np.median(delays)) if delays else float("nan"),
            "false_per_min": false / (len(prob) * OUTPUT_MS / 60000)}


def run_stream(unit, v: Variant) -> None:
    from .experiment import save_model, save_npz

    s = unit.store
    net = fit_stream(s, unit.train_people, v, unit.cfg.recipe, unit.cfg.stream_steps, unit._seed(v.name))
    path = unit.path(v.name)
    save_model(path.with_suffix(".pt"), net, [s.subjects[p] for p in unit.test_people])
    arrays = {}
    for p in unit.test_people:
        prob, guess, truth = run_person(net, s, p)
        name = s.subjects[p]
        arrays[f"{name}/prob"] = prob.astype(np.float16)
        arrays[f"{name}/guess"], arrays[f"{name}/truth"] = guess.astype(np.float16), truth.astype(np.float16)
    save_npz(path, fs=FS, **arrays)
