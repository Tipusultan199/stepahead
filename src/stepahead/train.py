"""Fitting one network and predicting with it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .constants import MIRROR_ORDER
from .data import EMG_SLICE, POST, Store, mirror_modules
from .model import STRIDE, StepNet


@dataclass(frozen=True)
class Recipe:
    """Training settings shared by every network in an experiment."""

    steps: int = 1200
    batch: int = 256
    lr: float = 3e-3
    weight_decay: float = 0.05
    width: int = 48
    dropout: float = 0.2
    smoothing: float = 0.05
    ema: float = 0.99
    # augmentation
    mirror: float = 0.5  # probability of swapping left and right
    rotate_deg: float = 10.0  # sensor put on slightly differently
    gain: float = 0.1  # motion amplitude
    emg_shift: float = 0.3  # muscle signal level, in calibration SDs
    jitter: int = 4  # frames of uncertainty in the foot-lift mark
    noise: float = 0.05
    module_drop: float = 0.1
    eeg_drop: float = 0.2
    # distillation
    kd_weight: float = 0.5
    kd_temperature: float = 2.0
    muscle_weight: float = 1.0


class Average:
    """Exponential moving average of the weights; the averaged network is the one that is used."""

    def __init__(self, net: torch.nn.Module, decay: float):
        self.decay, self.n = decay, 0
        self.state = {k: v.detach().clone() for k, v in net.state_dict().items()}

    @torch.no_grad()
    def update(self, net: torch.nn.Module) -> None:
        self.n += 1
        d = min(self.decay, self.n / (self.n + 9))
        now = net.state_dict()
        floats = [k for k, v in now.items() if v.dtype.is_floating_point]
        torch._foreach_lerp_([self.state[k] for k in floats], [now[k] for k in floats], 1 - d)
        for k, v in now.items():
            if not v.dtype.is_floating_point:
                self.state[k].copy_(v)


def _optimizer(net: torch.nn.Module, recipe: Recipe):
    decay = [p for p in net.parameters() if p.ndim > 1]
    other = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": recipe.weight_decay}, {"params": other, "weight_decay": 0.0}],
                            lr=recipe.lr)
    return opt, torch.optim.lr_scheduler.OneCycleLR(opt, recipe.lr, total_steps=recipe.steps, pct_start=0.2)


def _step(net, loss, opt, plan, average: Average) -> None:
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    plan.step()
    average.update(net)


def _small_rotations(n: int, degrees: float, device: str, gen: torch.Generator) -> torch.Tensor:
    v = torch.randn(n, 3, device=device, generator=gen) * math.radians(degrees)
    k = torch.zeros(n, 3, 3, device=device)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    k[:, 1, 0], k[:, 2, 0], k[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    return torch.linalg.matrix_exp(k)


def augment(x: torch.Tensor, modules: tuple[int, ...], r: Recipe, gen: torch.Generator, flip: torch.Tensor) -> torch.Tensor:
    """x: batch x modules x features x frames. ``flip``: swap left and right for these rows."""
    b, m, _, _ = x.shape
    dev = x.device
    x = torch.where(flip[:, None, None, None], x[:, mirror_modules(modules)], x)
    if r.rotate_deg:
        rot = _small_rotations(b * m, r.rotate_deg, dev, gen).reshape(b, m, 3, 3)
        x = torch.cat([rot @ x[:, :, 0:3], rot @ x[:, :, 3:6], x[:, :, 6:]], dim=2)
    scale = 1 + r.gain * torch.randn(b, m, 2, 1, device=dev, generator=gen)
    acc, gyr = scale[:, :, :1], scale[:, :, 1:]
    level = r.emg_shift * torch.randn(b, m, 1, 1, device=dev, generator=gen)
    x = torch.cat([x[:, :, 0:3] * acc, x[:, :, 3:6] * gyr, x[:, :, 6:7] * acc, x[:, :, 7:8] * gyr,
                   x[:, :, 8:] + level], dim=2)
    return x + r.noise * torch.randn(x.shape, device=dev, generator=gen)


def class_balanced_batches(labels: np.ndarray, events: np.ndarray, batch: int, steps: int, seed: int):
    """Each batch holds the same number of every class."""
    rng = np.random.default_rng(seed)
    groups = [events[labels[events] == c] for c in np.unique(labels[events])]
    per = max(batch // len(groups), 1)
    for _ in range(steps):
        yield np.concatenate([rng.choice(g, per, replace=len(g) < per) for g in groups])


def muscle_target(store: Store, events: torch.Tensor, pre: int, post: int, shift: torch.Tensor | None = None) -> torch.Tensor:
    """Measured activity of the eight muscles: mean log power over the EMG bands, in calibration SDs, one value per output.

    Smoothed over 60 ms (30 ms to either side is fine: this is what the network has to predict, not something it sees).
    """
    return smooth_activity(store.windows(events, tuple(range(8)), pre, post, shift))


def smooth_activity(wear: torch.Tensor) -> torch.Tensor:
    x = wear[:, :, EMG_SLICE].mean(2)
    return F.avg_pool1d(F.pad(x, (2, 2), mode="replicate"), 6, STRIDE)


def muscle_loss(guess: torch.Tensor, goal: torch.Tensor, usable: torch.Tensor, flip: torch.Tensor) -> torch.Tensor:
    """Error against measured muscle activity, batch x 8 x outputs. Broken electrodes (``usable`` 0) do not count."""
    order = list(MIRROR_ORDER)
    goal = torch.where(flip[:, None, None], goal[:, order], goal)
    weight = torch.where(flip[:, None], usable[:, order], usable).float()[:, :, None]
    error = F.smooth_l1_loss(guess, goal, reduction="none") * weight
    return error.sum() / (weight.sum().clamp(min=1) * goal.shape[-1])


def shuffle_within_person(store: Store, events: np.ndarray, seed: int) -> np.ndarray:
    """For every event of the store, another random event of the same person (events outside ``events`` map to themselves)."""
    rng = np.random.default_rng(seed)
    out = np.arange(len(store.label))
    for p in np.unique(store.person[events]):
        mine = events[store.person[events] == p]
        out[mine] = rng.permutation(mine)
    return out


def fit(store: Store, events: np.ndarray, modules: tuple[int, ...], signals: tuple[str, ...], recipe: Recipe, seed: int,
        *, task: str = "movement", labels: np.ndarray | None = None, n_classes: int = 4, pre: int = 0, post: int = POST,
        soft_labels: torch.Tensor | None = None, eeg_source: np.ndarray | None = None,
        muscle_source: np.ndarray | None = None, one_strap: bool = False, start_from: dict | None = None,
        rebalance: bool = True) -> StepNet:
    """Train on ``events`` (indices into the store).

    task: "movement" gives every output the movement's class; "muscle" predicts the eight muscles instead.
    soft_labels: events x outputs x classes, probabilities from a teacher (indexed like the store's events).
    eeg_source: for the shuffled-EEG control, the event whose EEG each event receives instead of its own.
    muscle_source: adds the muscle prediction as a second training goal; the event whose muscle activity is the target.
    """
    torch.manual_seed(seed)
    dev = store.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    classes = 8 if task == "muscle" else n_classes
    net = StepNet(modules, signals, classes + (8 if muscle_source is not None else 0), recipe.width, recipe.dropout).to(dev)
    if start_from is not None:
        net.load_state_dict(start_from)
    labels = store.label if labels is None else labels
    y_all = torch.as_tensor(labels, device=dev)
    eeg_from = None if eeg_source is None else torch.as_tensor(eeg_source, device=dev)
    muscle_from = None if muscle_source is None else torch.as_tensor(muscle_source, device=dev)
    first = pre // STRIDE  # outputs before foot lift do not count, except when the whole window is before it
    first = 0 if post <= 0 else first
    opt, plan = _optimizer(net, recipe)
    average = Average(net, recipe.ema)
    net.train()
    groups = labels if rebalance else np.zeros_like(labels)
    for chosen in class_balanced_batches(groups, events, recipe.batch, recipe.steps, seed):
        e = torch.as_tensor(chosen, device=dev)
        b = len(e)
        shift = torch.randint(-recipe.jitter, recipe.jitter + 1, (b,), device=dev, generator=gen) if recipe.jitter else None
        flip = torch.rand(b, device=dev, generator=gen) < recipe.mirror
        x = augment(store.windows(e, modules, pre, post, shift), modules, recipe, gen, flip)
        if one_strap:
            on = F.one_hot(torch.randint(len(modules), (b,), device=dev, generator=gen), len(modules)).bool()
        else:
            on = torch.rand(b, len(modules), device=dev, generator=gen) >= recipe.module_drop
            on[on.sum(1) == 0] = True  # never drop everything
        z = None
        if "eeg" in signals:
            z = store.eeg_windows(e if eeg_from is None else eeg_from[e], pre, post, shift)
            if len(signals) > 1:
                z = z * (torch.rand(b, 1, 1, device=dev, generator=gen) >= recipe.eeg_drop)
        out = net(x, z, on)
        if task == "muscle" or muscle_from is not None:
            goal = muscle_target(store, e if muscle_from is None else muscle_from[e], pre, post, shift)
            loss = muscle_loss(out[:, -8:, first:], goal[:, :, first:], store.emg_ok[store.person_t[e]], flip)
        if task == "movement":
            logits = out[:, :classes, first:]
            y = y_all[e][:, None].expand(-1, logits.shape[-1])
            main = F.cross_entropy(logits, y, label_smoothing=recipe.smoothing)
            if soft_labels is not None:
                t = recipe.kd_temperature
                target = soft_labels[e].transpose(1, 2).clamp(min=1e-6) ** (1 / t)
                target = target / target.sum(1, keepdim=True)
                kd = F.kl_div(F.log_softmax(logits / t, 1), target, reduction="none").sum(1).mean() * t * t
                main = (1 - recipe.kd_weight) * main + recipe.kd_weight * kd
            loss = main if muscle_from is None else main + recipe.muscle_weight * loss
        _step(net, loss, opt, plan, average)
    net.load_state_dict(average.state)
    return net.eval()


@torch.no_grad()
def predict(net: StepNet, store: Store, events: np.ndarray, pre: int = 0, post: int = POST, on: torch.Tensor | None = None,
            eeg_source: np.ndarray | None = None, batch: int = 1024) -> torch.Tensor:
    """Logits, events x outputs x classes."""
    out = []
    for part in np.array_split(events, max(1, math.ceil(len(events) / batch))):
        e = torch.as_tensor(part, device=store.device)
        z = None
        if "eeg" in net.signals:
            z = store.eeg_windows(e if eeg_source is None else torch.as_tensor(eeg_source[part], device=store.device), pre, post)
        mask = None if on is None else on[None].expand(len(part), -1).to(store.device)
        out.append(net(store.windows(e, net.modules_used, pre, post), z, mask).transpose(1, 2))
    return torch.cat(out)
