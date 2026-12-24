"""Cross-validation over people for every network in the study.

One *unit* is one fold with one random seed: all networks are trained on the same people and tested on the same unseen
people. Every result is its own file, so a stopped run continues where it left off.
"""

from __future__ import annotations

import os
import time
import traceback
from collections.abc import Callable
from concurrent.futures import as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
import yaml

from .baselines import seed_of
from .constants import FS
from .data import POST, Store, make_folds
from .machine import pool
from .train import Recipe, fit, muscle_target, predict, shuffle_within_person
from .variants import VARIANTS, Variant

BEFORE_QUIET_MS = 1000  # "before" windows must not contain the end of another movement


@dataclass
class Config:
    name: str = "main"
    folds: int = 10
    seeds: int = 3
    inner_folds: int = 4
    evaluate: str = "held_out"
    variants: list[str] = field(default_factory=lambda: list(VARIANTS))
    recipe: Recipe = field(default_factory=Recipe)
    stream_steps: int = 2500
    personal_shots: tuple[int, ...] = (1, 3, 5)
    personal_steps: int = 60
    baseline_windows: tuple[int, ...] = (250, 500, 1250)

    @staticmethod
    def load(path: str | Path) -> Config:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(d) - set(Config.__dataclass_fields__)
        if unknown:
            raise SystemExit(f"{path}: unknown settings {sorted(unknown)}")
        bad = set(d.get("variants") or []) - set(VARIANTS)
        if bad:
            raise SystemExit(f"{path}: unknown variants {sorted(bad)}")
        d["recipe"] = replace(Recipe(), **d.get("recipe", {}))
        for k in ("personal_shots", "baseline_windows"):
            if k in d:
                d[k] = tuple(d[k])
        return Config(**d)

    def dump(self) -> dict:
        d = asdict(self)
        d["personal_shots"], d["baseline_windows"] = list(self.personal_shots), list(self.baseline_windows)
        return d


def save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def save_model(path: Path, net, test_people: list[str]) -> None:
    """Weights plus everything needed to rebuild the network and to know who it has never seen."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "modules": net.modules_used,
                "signals": net.signals, "outputs": net.head.out_channels, "width": net.width,
                "test_people": test_people}, path)


class Unit:
    def __init__(self, store: Store, cfg: Config, fold: int, seed: int, out: Path):
        self.store, self.cfg, self.fold, self.seed, self.out = store, cfg, fold, seed, out
        folds = make_folds(store.subjects, cfg.folds, evaluate=cfg.evaluate)
        self.train_people, self.test_people = folds.train[fold], folds.test[fold]
        self.soft: dict[str, torch.Tensor] = {}

    def path(self, name: str) -> Path:
        return self.out / "raw" / name / f"f{self.fold:02d}_s{self.seed}.npz"

    def _seed(self, name: str, extra: str = "") -> int:
        return seed_of(name, extra, self.fold, self.seed)

    def _people(self, v: Variant, people: np.ndarray) -> np.ndarray:
        stroke = self.store.stroke[people]
        return people if v.train_on == "all" else people[stroke if v.train_on == "stroke" else ~stroke]

    def _fit(self, v: Variant, people: np.ndarray, seed: int, **more):
        s, events = self.store, self.store.events_of(people)
        eeg = shuffle_within_person(s, events, seed) if v.eeg_shuffled else None
        muscle = None
        if v.muscle_loss:
            muscle = shuffle_within_person(s, events, seed + 1) if v.muscle_loss == "shuffled" else np.arange(len(s.label))
        return fit(s, events, v.modules, v.signals, self.cfg.recipe, seed, pre=v.history, eeg_source=eeg,
                   muscle_source=muscle, one_strap=v.one_strap, **more)

    def _predict(self, v: Variant, net, events: np.ndarray, seed: int, **more) -> torch.Tensor:
        eeg = shuffle_within_person(self.store, events, seed + 2) if v.eeg_shuffled else None
        first = v.history // 2  # outputs after foot lift only
        return predict(net, self.store, events, pre=v.history, eeg_source=eeg, **more)[:, first:, :4]

    def soft_labels(self, name: str) -> torch.Tensor:
        """The teacher's answers for the training people, each given by a teacher that never saw that person."""
        if name not in self.soft:
            s, v = self.store, VARIANTS[name]
            table = torch.zeros(len(s.label), POST // 2, 4, device=s.device)
            rng = np.random.default_rng(self._seed(name, "inner"))
            people = self.train_people
            order = np.concatenate([rng.permutation(people[s.stroke[people]]), rng.permutation(people[~s.stroke[people]])])
            for i in range(self.cfg.inner_folds):
                hidden = order[i :: self.cfg.inner_folds]
                seed = self._seed(name, f"inner{i}")
                net = self._fit(v, np.setdiff1d(people, hidden), seed)
                events = s.events_of(hidden)
                table[torch.as_tensor(events, device=s.device)] = self._predict(v, net, events, seed).softmax(-1)
            self.soft[name] = table
        return self.soft[name]

    def movement(self, v: Variant) -> None:
        s, seed = self.store, self._seed(v.name)
        soft = self.soft_labels(v.teacher) if v.teacher else None
        net = self._fit(v, self._people(v, self.train_people), seed, soft_labels=soft)
        events = s.events_of(self.test_people, scored_only=True)
        extra = {}
        if v.name in ("shin_imu", "one_strap"):  # the same network with one strap missing
            for strap, on in (("left", [1, 0]), ("right", [0, 1])):
                extra[f"only_{strap}"] = self._predict(v, net, events, seed, on=torch.tensor(on)).cpu().numpy().astype(np.float16)
        if v.name == "shin_imu":
            extra.update(self.personalize(v, net))
            save_model(self.path(v.name).with_suffix(".pt"), net, [s.subjects[p] for p in self.test_people])
        save_npz(self.path(v.name), logits=self._predict(v, net, events, seed).cpu().numpy().astype(np.float16),
                 event=events, label=s.label[events], person=s.person[events], side=s.side[events], **extra)

    def personalize(self, v: Variant, net) -> dict[str, np.ndarray]:
        """Fine-tune on the first few movements of each kind from the new person; score the ones after those."""
        s, cfg, out = self.store, self.cfg, {}
        most = max(cfg.personal_shots)
        parts: dict[str, list] = {f"personal_{k}": [] for k in (0, *cfg.personal_shots)}
        scored = []
        for p in self.test_people:
            mine = s.events_of([p], scored_only=True)
            by_class = [mine[s.label[mine] == c] for c in range(4)]
            if min(len(e) for e in by_class) < most + 3:
                continue
            rest = np.sort(np.concatenate([e[most:] for e in by_class]))
            scored.append(rest)
            for k in (0, *cfg.personal_shots):
                tuned = net
                if k:
                    few = np.concatenate([e[:k] for e in by_class])
                    recipe = replace(cfg.recipe, steps=cfg.personal_steps, lr=cfg.recipe.lr / 10, batch=64, ema=0.9)
                    tuned = fit(s, few, v.modules, v.signals, recipe, self._seed("personal", f"{p}-{k}"),
                                start_from=net.state_dict())
                parts[f"personal_{k}"].append(self._predict(v, tuned, rest, 0).cpu().numpy().astype(np.float16))
        if scored:
            out = {k: np.concatenate(x) for k, x in parts.items()}
            out["personal_event"] = np.concatenate(scored)
        return out

    def before(self, v: Variant) -> None:
        """Obstacle or step up? Decided from the second before the foot leaves the ground."""
        s, seed = self.store, self._seed(v.name)
        usable = np.isin(s.label, (1, 2)) & (s.quiet_ms >= BEFORE_QUIET_MS)
        train = np.flatnonzero(usable & np.isin(s.person, self.train_people))
        test = np.flatnonzero(usable & np.isin(s.person, self.test_people))
        labels = (s.label == 2).astype(np.int64)
        pre = BEFORE_QUIET_MS * FS // 1000
        recipe = replace(self.cfg.recipe, steps=self.cfg.recipe.steps // 2)
        net = fit(s, train, v.modules, v.signals, recipe, seed, labels=labels, n_classes=2, pre=pre, post=0)
        logits = predict(net, s, test, pre=pre, post=0)
        save_npz(self.path(v.name), logits=logits.cpu().numpy().astype(np.float16), event=test, label=labels[test],
                 person=s.person[test])

    def muscle(self, v: Variant) -> None:
        """Estimate the activity of all eight muscles from motion sensors alone."""
        s, seed, pre = self.store, self._seed(v.name), v.history
        train, test = s.events_of(self.train_people), s.events_of(self.test_people, scored_only=True)
        net = fit(s, train, v.modules, v.signals, self.cfg.recipe, seed, task="muscle", pre=pre)
        first = pre // 2
        guess = predict(net, s, test, pre=pre)[:, first:].transpose(1, 2)

        def goal(events):
            return torch.cat([muscle_target(s, torch.as_tensor(e, device=s.device), pre, POST)[:, :, first:]
                              for e in np.array_split(events, max(1, len(events) // 1024))])

        # A strong baseline that is told the true movement, the leg and the timing: the average training curve.
        curves, ok = goal(train), s.emg_ok[s.person_t[torch.as_tensor(train, device=s.device)]].float()[:, :, None]
        template = torch.zeros(len(test), *curves.shape[1:], device=s.device)
        for c in range(4):
            for side in (0, 1):
                a, b = ((s.label[e] == c) & (s.side[e] == side) for e in (train, test))
                a, b = torch.as_tensor(a, device=s.device), torch.as_tensor(b, device=s.device)
                template[b] = (curves[a] * ok[a]).sum(0) / ok[a].sum(0).clamp(min=1)
        half = {k: x.cpu().numpy().astype(np.float16) for k, x in
                (("guess", guess), ("template", template), ("truth", goal(test)))}
        save_npz(self.path(v.name), event=test, label=s.label[test], person=s.person[test], side=s.side[test],
                 usable=s.emg_ok.cpu().numpy(), **half)

    def stream(self, v: Variant) -> None:
        from .stream import run_stream

        run_stream(self, v)

    def run(self) -> None:
        for name in self.cfg.variants:
            if self.path(name).exists():
                continue
            t = time.time()
            v = VARIANTS[name]
            getattr(self, v.task)(v)
            print(f"  fold {self.fold} seed {self.seed}  {name:22s} {time.time() - t:6.1f} s", flush=True)


_STORE: Store | None = None


def _start(cache: str, device: str, threads: int) -> None:
    global _STORE
    torch.set_num_threads(threads)
    _STORE = Store(cache, device)


def _work(job) -> None:
    cfg, fold, seed, out = job
    Unit(_STORE, cfg, fold, seed, Path(out)).run()


def run_all(cache: str, out: str, cfg: Config, device: str | None = None, workers: int = 1, threads: int = 2,
            after_unit: Callable[[], None] = lambda: None) -> None:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    folds = make_folds([p.stem for p in sorted(Path(cache).glob("sub-*.npz"))], cfg.folds, evaluate=cfg.evaluate)
    jobs = [(cfg, f, s, out) for s in range(cfg.seeds) for f in range(len(folds.test))]
    Path(out).mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} units ({len(folds.test)} folds x {cfg.seeds} seeds), {len(cfg.variants)} networks each, "
          f"{device}, {workers} worker(s)", flush=True)
    t0 = time.time()
    if workers <= 1:
        _start(cache, device, threads)
        for n, job in enumerate(jobs, 1):
            _work(job)
            after_unit()
            print(f"[{n}/{len(jobs)}] units done, {(time.time() - t0) / 60:.1f} min", flush=True)
        return
    failed = []
    with pool(workers, _start, (cache, device, threads)) as processes:
        waiting = {processes.submit(_work, j): j[1:3] for j in jobs}
        for n, job in enumerate(as_completed(waiting), 1):
            f, s = waiting[job]
            try:
                job.result()
            except BrokenProcessPool:
                raise SystemExit("A training process was stopped, most likely because memory ran out. Start again with one process; "
                                 "finished networks are kept:  WORKERS=1 bash hpc/run_here.sh") from None
            except Exception as error:  # the other units go on; this one is tried again at the next start
                failed.append((f, s))
                traceback.print_exception(error)
                print(f"[{n}/{len(jobs)}] fold {f} seed {s} FAILED: {type(error).__name__}", flush=True)
                continue
            after_unit()
            spent = (time.time() - t0) / 60
            left = spent / n * (len(jobs) - n) if n >= workers else float("nan")
            print(f"[{n}/{len(jobs)}] fold {f} seed {s} done after {spent:.0f} min" + (f", about {left:.0f} min left" if left == left else ""), flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(jobs)} units failed (fold, seed): {failed}. Finished networks are kept; "
                         "run the same command again to retry only the failed ones.")
