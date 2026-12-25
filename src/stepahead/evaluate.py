"""From raw predictions to numbers with uncertainty. The unit of analysis is always the person, never the trial."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from .audit import balanced_accuracy
from .clock import clock
from .constants import CLASSES, FS_RAW
from .data import OUTPUT_MS, frame_of, read_participants
from .stream import THRESHOLDS, score_stream
from .variants import BEFORE, MOVEMENT, MUSCLE

TIMES_MS = (100, 250, 500, 750, 1000, 1240)
KEY_MS = 500  # the primary time point, fixed in docs/ANALYSIS_PLAN.md
HYPOTHESES = (
    # name, first, second, question
    ("H1", "shin_imu", "recipe:shin imu", "Better than the dataset authors' method on the same two sensors?"),
    ("H2", "shin_muscle", "shin_muscle_shuffled", "Does learning from real muscle activity help the motion-only model?"),
    ("H3", "shin_kd_full", "shin_kd_shuffled", "Does real EEG in the teacher help the motion-only model?"),
)


def mean_of_known(values, axis: int | None = None) -> np.ndarray:
    """Mean without the missing values; missing where there are none (without NumPy's warning about it)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values, axis=axis)


def boot(values: np.ndarray, seed: int = 0, n: int = 10000) -> list[float]:
    """Mean and 95 % bootstrap interval over people."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return [float("nan")] * 3
    draws = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return [float(v.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Difference per person, for the people who have both values."""
    d = np.asarray(a) - np.asarray(b)
    d = d[np.isfinite(d)]
    p = float(wilcoxon(d).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    return {"difference": boot(d), "p": p, "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "n": len(d)}


def holm(p: list[float]) -> list[float]:
    order, out, worst = np.argsort(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - rank) * p[i]))
        out[i] = worst
    return out


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


class Results:
    def __init__(self, run: str | Path, cache: str | Path):
        self.run = Path(run)
        self._loaded: dict = {}
        self._tables: dict = {}
        with np.load(self.run / "baselines.npz") as b:
            self.recipe = {k: b[k] for k in b.files}
        self.subjects = [str(s) for s in self.recipe["subjects"]]
        self.info = {r["participant_id"]: r for r in read_participants(cache)}
        first = self.files("shin_imu")
        self.people = np.unique(np.concatenate([np.load(f)["person"] for f in first]))
        self.stroke = np.array([self.subjects[p].startswith("sub-st") for p in self.people])

    def files(self, name: str) -> list[Path]:
        return [f for f in sorted((self.run / "raw" / name).glob("f*_s*.npz")) if ".tmp" not in f.name]

    def has(self, name: str) -> bool:
        return bool(self.files(name))

    def by_seed(self, name: str, key: str = "logits", event_key: str = "event") -> dict[int, dict[str, np.ndarray]]:
        """Folds of one seed joined together, so each seed covers every test person once."""
        if (name, key) in self._loaded:
            return self._loaded[name, key]
        out: dict[int, dict[str, list]] = {}
        for f in self.files(name):
            with np.load(f) as d:
                if key not in d.files:
                    continue
                part = out.setdefault(int(f.stem.split("_s")[1]), {})
                part.setdefault("x", []).append(d[key].astype(np.float32))
                part.setdefault("event", []).append(d[event_key])
                if event_key == "event":
                    for k in ("label", "person"):
                        part.setdefault(k, []).append(d[k])
        self._loaded[name, key] = {s: {k: np.concatenate(v) for k, v in p.items()} for s, p in out.items()}
        return self._loaded[name, key]

    def table(self, name: str, key: str = "logits") -> np.ndarray:
        """Balanced accuracy, people x outputs: the average over seeds of single networks (no ensembling)."""
        if (name, key) not in self._tables:
            seeds = []
            for d in self.by_seed(name, key).values():
                right = d["x"].argmax(-1) == d["label"][:, None]
                seeds.append([np.mean([right[m & (d["label"] == c)].mean(0) for c in np.unique(d["label"][m])], axis=0)
                              for m in (d["person"] == p for p in self.people)])
            self._tables[name, key] = np.mean(seeds, axis=0)
        return self._tables[name, key]

    def each_seed(self, name: str, ms: int) -> list[float]:
        """The average over people for every random seed on its own."""
        return [float(np.mean([balanced_accuracy(d["label"][m], d["x"][m, frame_of(ms)].argmax(-1)) for m in (d["person"] == p for p in self.people)]))
                for _, d in sorted(self.by_seed(name).items())]

    def per_person(self, name: str, ms: int, key: str = "logits") -> np.ndarray:
        """Balanced accuracy of each person ``ms`` after foot lift."""
        return self.recipe_person(name[7:], ms) if name.startswith("recipe:") else self.table(name, key)[:, frame_of(ms)]

    def recipe_person(self, sensors: str, ms: int) -> np.ndarray:
        g, y, p = (self.recipe[f"{sensors}|{ms}|{k}"] for k in ("guess", "label", "person"))
        return np.array([balanced_accuracy(y[p == q], g[p == q]) for q in self.people])

    def split(self, values: np.ndarray) -> dict:
        out = {"all": boot(values), "stroke": boot(values[self.stroke]), "healthy": boot(values[~self.stroke])}
        out["per_person"] = [round(float(v), 4) for v in values]
        return out


def movement_table(r: Results) -> dict:
    return {v.name: {"title": v.title, **{str(ms): r.split(r.per_person(v.name, ms)) for ms in TIMES_MS}}
            for v in MOVEMENT if r.has(v.name)}


def recipe_table(r: Results) -> dict:
    keys = sorted({tuple(k.split("|")[:2]) for k in r.recipe if "|" in k})
    out: dict = {}
    for sensors, ms in keys:
        out.setdefault(sensors, {})[ms] = r.split(r.recipe_person(sensors, int(ms)))
    return out


def curves(r: Results) -> dict:
    """Accuracy at every output, 20 ms apart."""
    out: dict = {"ms": [(i + 1) * OUTPUT_MS for i in range(r.table("shin_imu").shape[1])]}
    for name in ("shin_imu", "all_imu", "all_emg", "eeg", "one_strap", "shin_history"):
        if r.has(name):
            rows = r.table(name)
            out[name] = {"all": rows.mean(0).tolist()}
            for group, keep in (("stroke", r.stroke), ("healthy", ~r.stroke)):
                if keep.any():
                    out[name][group] = rows[keep].mean(0).tolist()
    return out


def confusion(r: Results, name: str, ms: int) -> dict:
    out = {}
    for group, members in (("all", r.people), ("stroke", r.people[r.stroke])):
        total = np.zeros((4, 4))
        seeds = r.by_seed(name)
        for d in seeds.values():
            guess = d["x"][:, frame_of(ms)].argmax(-1)
            for p in members:
                m = d["person"] == p
                for c in range(4):
                    k = m & (d["label"] == c)
                    if k.any():
                        total[c] += np.bincount(guess[k], minlength=4) / k.sum()
        out[group] = (total / total.sum(1, keepdims=True)).round(4).tolist()
    return {"classes": list(CLASSES), "ms": ms, **out}


def all_movements(r: Results, cache: str | Path) -> dict[str, np.ndarray]:
    """Class, person and length (ms between the start and end marks) of every movement, numbered as in the predictions."""
    parts = []
    for i, s in enumerate(r.subjects):
        with np.load(Path(cache) / f"{s}.npz") as d:
            parts.append((d["ev_label"], np.full(len(d["ev_label"]), i), (d["ev_end"] - d["ev_start"]) * 1000 // FS_RAW))
    return {k: np.concatenate(x) for k, x in zip(("label", "person", "ms"), zip(*parts, strict=True), strict=True)}


def commit_policy(r: Results, moves: dict[str, np.ndarray], name: str = "shin_imu") -> dict:
    """Decide as soon as the network is sure enough: accuracy against how long that takes, and how often it is before the end mark."""
    out = []
    n_out = None
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
        when, right, early = [], [], []
        for d in r.by_seed(name).values():
            prob = softmax(d["x"])
            n_out = prob.shape[1]
            sure = prob.max(-1) >= threshold
            first = np.where(sure.any(1), sure.argmax(1), n_out - 1)
            guess = prob[np.arange(len(prob)), first].argmax(-1)
            ms = (first + 1) * OUTPUT_MS
            when.append([np.median(ms[d["person"] == p]) for p in r.people])
            early.append([np.mean((ms < moves["ms"][d["event"]])[d["person"] == p]) for p in r.people])
            right.append([balanced_accuracy(d["label"][d["person"] == p], guess[d["person"] == p]) for p in r.people])
        out.append({"threshold": threshold, "median_ms": r.split(np.mean(when, 0)), "accuracy": r.split(np.mean(right, 0)),
                    "before_end": r.split(np.mean(early, 0))})
    return {"points": out}


def calibration(r: Results, name: str = "shin_imu", ms: int = KEY_MS) -> dict:
    confidence, correct = [], []
    for d in r.by_seed(name).values():
        prob = softmax(d["x"][:, frame_of(ms)])
        confidence.append(prob.max(-1)); correct.append(prob.argmax(-1) == d["label"])
    c, k = np.concatenate(confidence), np.concatenate(correct)
    edges = np.linspace(0.25, 1.0, 11)
    which = np.clip(np.digitize(c, edges) - 1, 0, 9)
    bins = [{"confidence": float(c[which == b].mean()), "accuracy": float(k[which == b].mean()), "share": float((which == b).mean())}
            for b in range(10) if (which == b).any()]
    return {"ms": ms, "bins": bins, "ece": float(sum(b["share"] * abs(b["confidence"] - b["accuracy"]) for b in bins))}


def straps(r: Results) -> dict:
    """Losing one strap, and wearing only one: on the weaker or the stronger leg."""
    affected = {p: {"left": 0, "right": 1}.get(r.info[r.subjects[p]]["affected_side"]) for p in r.people}
    out = {}
    for name in ("shin_imu", "one_strap"):
        if not r.has(name):
            continue
        left, right = (r.per_person(name, KEY_MS, f"only_{s}") for s in ("left", "right"))
        weak = np.array([[left, right][affected[p]][i] for i, p in enumerate(r.people) if affected[p] is not None])
        strong = np.array([[right, left][affected[p]][i] for i, p in enumerate(r.people) if affected[p] is not None])
        out[name] = {"either": r.split((left + right) / 2)}
        if len(weak):
            out[name].update(affected_leg=boot(weak), unaffected_leg=boot(strong), affected_minus_unaffected=paired(weak, strong))
    return out


def personal(r: Results, moves: dict[str, np.ndarray]) -> dict:
    """Accuracy after fine-tuning on 0, 1, 3 or 5 movements of each kind from the new person (always the same test movements)."""
    out = {}
    for shots in range(20):
        rows = []
        for d in r.by_seed("shin_imu", f"personal_{shots}", "personal_event").values():
            guess, y, p = d["x"][:, frame_of(KEY_MS)].argmax(-1), moves["label"][d["event"]], moves["person"][d["event"]]
            rows.append([balanced_accuracy(y[p == q], guess[p == q]) if (p == q).any() else np.nan for q in r.people])
        if rows:
            out[str(shots)] = r.split(np.mean(rows, 0))
    return out


def before(r: Results) -> dict:
    out = {}
    for v in BEFORE:
        if not r.has(v.name):
            continue
        rows, ms = [], None
        for d in r.by_seed(v.name).values():
            n = d["x"].shape[1]
            ms = [(i + 1 - n) * OUTPUT_MS for i in range(n)]
            guess = d["x"].argmax(-1)
            rows.append([[balanced_accuracy(d["label"][m], guess[m, j]) if len(np.unique(d["label"][m])) == 2 else np.nan
                          for m in (d["person"] == p for p in r.people)] for j in range(n)])
        table = mean_of_known(rows, axis=0)
        out[v.name] = {"title": v.title, "ms": ms, "curve": mean_of_known(table, axis=1).tolist(), "at_lift": r.split(table[-1])}
    return out


def muscle(r: Results) -> dict:
    """Correlation over time between estimated and measured activity, for each person and muscle."""
    out = {}
    for v in MUSCLE:
        if not r.has(v.name):
            continue
        scores: dict[str, list] = {"model": [], "template": []}
        for f in r.files(v.name):
            with np.load(f) as d:
                seed, person, usable = int(f.stem.split("_s")[1]), d["person"], d["usable"]
                truth, guess, template = (d[k].astype(np.float32) for k in ("truth", "guess", "template"))
            for p in np.unique(person):
                m = person == p
                for key, x in (("model", guess), ("template", template)):
                    row = [np.corrcoef(x[m, k].ravel(), truth[m, k].ravel())[0, 1] if usable[p, k] else np.nan for k in range(8)]
                    scores[key].append((seed, p, row))
        table = {}
        for key, rows in scores.items():
            table[key] = np.array([np.mean([row for _, q, row in rows if q == p], axis=0) for p in r.people])  # person x muscle
        out[v.name] = {"title": v.title, "muscles": {k: mean_of_known(t, axis=0).round(4).tolist() for k, t in table.items()},
                       **{k: r.split(mean_of_known(t, axis=1)) for k, t in table.items()},
                       "gain": paired(mean_of_known(table["model"], 1), mean_of_known(table["template"], 1))}
    return out


def stream(r: Results, cache: str | Path) -> dict:
    if not r.has("stream_shin"):
        return {}
    rows: dict[float, dict[int, list[dict]]] = {t: {} for t in THRESHOLDS}
    for f in r.files("stream_shin"):
        with np.load(f) as d:
            for name in sorted({k.split("/")[0] for k in d.files if "/" in k}):
                with np.load(Path(cache) / f"{name}.npz") as c:
                    raw = {k[3:]: c[k] for k in c.files if k.startswith("ev_")}
                prob = d[f"{name}/prob"].astype(np.float32)
                for t in THRESHOLDS:
                    rows[t].setdefault(r.subjects.index(name), []).append(score_stream(prob, raw, t))
    out = {}
    for t, people in rows.items():
        out[str(t)] = {k: r.split(np.array([mean_of_known([x[k] for x in people[p]]) for p in r.people]))
                       for k in ("detected", "wrong", "delay_ms", "false_per_min")}
    return out


def clinical(r: Results) -> dict:
    """Does it work worse for patients who are more impaired? Rank correlations with the clinical scales."""
    score = r.per_person("shin_imu", KEY_MS)
    out = {}
    for scale, title in (("fma_le", "Fugl-Meyer, leg"), ("bbs", "Berg balance"), ("fac", "Walking independence"), ("age", "Age")):
        x = np.array([float(r.info[r.subjects[p]][scale]) if r.info[r.subjects[p]][scale] not in ("n/a", "") else np.nan for p in r.people])
        ok = np.isfinite(x) & r.stroke
        if ok.sum() >= 5 and len(np.unique(x[ok])) > 1:
            rho, p = spearmanr(x[ok], score[ok])
            out[scale] = {"title": title, "rho": float(rho), "p": float(p), "n": int(ok.sum()), "x": x[ok].tolist(), "y": score[ok].tolist()}
    return out


def eeg_cleaning(r: Results, cache: str | Path) -> str:
    """How the EEG of the recordings was cleaned, in words."""
    how = []
    for s in r.subjects:
        with np.load(Path(cache) / f"{s}.npz") as d:
            info = json.loads(str(d["eeg_info"]))
        how.append("ICA with ICLabel" if info["mode"] == "ica" and "fallback" not in info else "average reference only")
    return ", ".join(f"{h} ({how.count(h)} people)" for h in sorted(set(how), key=how.count, reverse=True))


def evaluate(run: str, cache: str) -> dict:
    r = Results(run, cache)
    moves = all_movements(r, cache)
    summary: dict = {
        "people": len(r.people), "stroke": int(r.stroke.sum()), "healthy": int((~r.stroke).sum()),
        "subjects": [r.subjects[p] for p in r.people], "seeds": len(r.by_seed("shin_imu")), "key_ms": KEY_MS,
        "movement": movement_table(r), "recipe": recipe_table(r), "curves": curves(r),
        "confusion": confusion(r, "shin_imu", KEY_MS), "commit": commit_policy(r, moves), "calibration": calibration(r),
        "straps": straps(r), "personal": personal(r, moves), "before": before(r), "muscle": muscle(r),
        "stream": stream(r, cache), "clinical": clinical(r), "eeg_cleaning": eeg_cleaning(r, cache),
    }
    tests = []
    for name, a, b, question in HYPOTHESES:
        if all(x.startswith("recipe:") or r.has(x) for x in (a, b)):
            tests.append({"name": name, "first": a, "second": b, "question": question, "unit": "points",
                          **paired(r.per_person(a, KEY_MS), r.per_person(b, KEY_MS))})
    if "muscle_shin" in summary["muscle"]:
        tests.append({"name": "H4", "first": "muscle_shin", "second": "average curve", "unit": "correlation",
                      "question": "Can two motion sensors estimate muscle activity better than the average curve of the true movement?",
                      **summary["muscle"]["muscle_shin"]["gain"]})
    for t, p in zip(tests, holm([t["p"] for t in tests]), strict=True):
        t["p_holm"] = p
    summary["hypotheses"] = tests
    more = {}
    for a, b in (("shin_imu", "all_imu"), ("shin_imu", "shin_imu_emg"), ("shin_kd_wear", "shin_imu"), ("shin_kd_full", "shin_imu"),
                 ("shin_muscle", "shin_imu"), ("full", "full_shuffled"), ("shin_history", "shin_imu"), ("shin_imu", "recipe:imu")):
        if all(x.startswith("recipe:") or r.has(x) for x in (a, b)):
            more[f"{a} - {b}"] = paired(r.per_person(a, KEY_MS), r.per_person(b, KEY_MS))
    if r.has("shin_healthy") and r.has("shin_stroke") and r.stroke.any():
        s = r.stroke
        full, healthy, patients = (r.per_person(v, KEY_MS)[s] for v in ("shin_imu", "shin_healthy", "shin_stroke"))
        summary["transfer"] = {"everyone": boot(full), "healthy_only": boot(healthy), "patients_only": boot(patients),
                               "everyone - healthy_only": paired(full, healthy)}
    summary["comparisons"], summary["each_seed"] = more, r.each_seed("shin_imu", KEY_MS)
    if any((r.run / "raw" / "shin_imu").glob("*.pt")):
        summary["clock"] = clock(r, cache, KEY_MS)
    (Path(run) / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
