"""Figures and RESULTS.md, written from summary.json so that no number is ever copied by hand."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from .constants import CLASSES
from .evaluate import KEY_MS, Results, boot

INK, MUTED, GRID, AXIS, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b5b5b5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # motion, muscle, EEG: the same color in every figure
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
NICE = {"walk": "Walking step", "obstacle": "Obstacle", "ascent": "Step up", "descent": "Step down"}
SHORT = ("shin (TA)", "outer calf (LG)", "inner calf (MG)", "deep calf (SO)")
RECIPE = {"emg": "8 muscle sensors (band-passed EMG)", "env": "8 muscle sensors (envelope)", "imu": "8 motion sensors", "imu+mag": "8 motion sensors with magnetometer",
          "mag": "8 magnetometers", "shin imu": "2 shin motion sensors", "shin imu+env": "2 shin sensors, motion + muscle", "eeg": "59 EEG electrodes"}
TURNS = {"imu": "Motion", "mag": "Magnetometer", "emg": "Muscle", "env": "Muscle envelope", "eeg": "EEG"}
SENSOR_ROWS = ("shin_imu", "one_strap", "all_imu", "shin_imu_emg", "all_imu_emg", "all_emg", "eeg", "full", "full_shuffled")


def _style() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans") if f in installed), "sans-serif")
    strong = "semibold" if font in ("Segoe UI", "Helvetica Neue") else "bold"  # the other fonts have no semibold
    plt.rcParams.update({
        "figure.titleweight": strong, "font.family": font, "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.titlesize": 10.5, "axes.titleweight": strong, "axes.titlelocation": "left", "axes.titlepad": 8,
        "legend.frameon": False, "legend.fontsize": 9, "savefig.dpi": 200, "axes.unicode_minus": True,
        "figure.facecolor": "white", "lines.linewidth": 2, "lines.solid_capstyle": "round",
    })


def _figure(width: float, height: float, title: str, subtitle: str, handles: list | None = None):
    """An empty figure with a band on top for the title, the subtitle and, if given, one legend row."""
    band = 0.78 if handles else 0.55  # inches
    total = height + band
    fig = plt.figure(figsize=(width, total), layout="constrained")
    fig.get_layout_engine().set(rect=(0.012, 0.02, 0.976, 1 - band / total - 0.03), w_pad=0.05, h_pad=0.04)
    left = 0.14 / width
    fig.text(left, 1 - 0.12 / total, title, fontsize=13, fontweight=plt.rcParams["figure.titleweight"], va="top")
    fig.text(left, 1 - 0.38 / total, subtitle, fontsize=9.5, color=MUTED, va="top")
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left, 1 - 0.56 / total), ncols=len(handles),
                   borderaxespad=0, borderpad=0, handlelength=1.6, columnspacing=1.8)
    return fig


def _key(color: str, label: str, marker: str = "", line: str = "-", width: float = 2) -> Line2D:
    return Line2D([], [], color=color, label=label, marker=marker, ls=line, lw=width, ms=8, mec="white", mew=1.5)


def _percent(ax, axis: str = "y") -> None:
    getattr(ax, f"{axis}axis").set_major_formatter(lambda v, _: f"{round(100 * v, 2):g}%")


def _reference(ax, value: float, text: str, horizontal: bool = True, below: bool = False) -> None:
    dash = dict(color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1.5)
    if horizontal:
        ax.axhline(value, **dash)
        ax.annotate(text, (0.01, value), xycoords=("axes fraction", "data"), xytext=(0, -4 if below else 3),
                    textcoords="offset points", fontsize=8.5, color=MUTED, va="top" if below else "bottom")
    else:
        ax.axvline(value, **dash)
        ax.annotate(text, (value, 1.0), xycoords=("data", "axes fraction"), xytext=(3, 1), textcoords="offset points",
                    fontsize=8.5, color=MUTED, va="bottom", ha="center")


def _signed(v: float) -> str:
    text = f"{100 * v:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text.replace("-", "\u2212")


def _dots(ax, rows: list[tuple[str, list[float], str]], value_labels: bool = True, fmt=lambda v: f"{100 * v:.0f}%") -> None:
    """Rows of a mean with its 95% interval."""
    for i, (_, (mean, low, high), color) in enumerate(rows):
        ax.plot([low, high], [i, i], color=color, lw=2, zorder=2)
        ax.plot(mean, i, "o", ms=8, color=color, mec="white", mew=1.5, zorder=3)
        if value_labels:
            end, shift, side = (low, -7, "right") if high < 0 else (high, 7, "left")  # never across the zero line
            ax.annotate(fmt(mean), (end, i), xytext=(shift, 0), textcoords="offset points", va="center", ha=side, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)


def _name_line_ends(ax, ends: list[tuple[float, float, str]], gap: float) -> None:
    """Names at the right end of lines, pushed apart when lines end close together."""
    y_text = None
    for x, y, name in sorted(ends, key=lambda e: e[1]):
        y_text = y if y_text is None else max(y, y_text + gap)
        ax.annotate(name, (x, y), xytext=(x + 45, y_text), textcoords="data", va="center", fontsize=9, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8, shrinkA=0, shrinkB=3) if abs(y_text - y) > gap / 4 else None)


def fig_time(s: dict, out: Path) -> None:
    c, series = s["curves"], (("shin_imu", "2 shin motion sensors", BLUE), ("all_emg", "8 muscle sensors", ORANGE),
                              ("eeg", "59 EEG electrodes", AQUA))
    groups = [g for g in ("stroke", "healthy") if s[g]]
    fig = _figure(9.6, 3.5, "How early can the next movement be recognized?", "People the model has never seen, no calibration. Average over people.",
                  [_key(color, title) for name, title, color in series if name in c] + [_key(MUTED, "Dataset authors' method, 2 shin motion sensors", "s", "")])
    axes = fig.subplots(1, len(groups), sharey=True, squeeze=False)
    for ax, group in zip(axes[0], groups, strict=True):
        ends = []
        for name, title, color in series:
            if name in c:
                ax.plot(c["ms"], c[name][group], color=color)
                ends.append((c["ms"][-1], c[name][group][-1], title))
        old = s["recipe"].get("shin imu", {})
        x = [int(k) for k in sorted(old, key=int)]
        ax.plot(x, [old[str(k)][group][0] for k in x], "s", ms=8, color=MUTED, mec="white", mew=1.5, clip_on=False, zorder=4)
        _reference(ax, 0.25, "chance 25%", below=True)
        ax.set_title(f"{'Stroke patients' if group == 'stroke' else 'Healthy adults'} (n = {s[group]})")
        ax.set_xlim(0, 1260); ax.set_ylim(0.2, 1.0); ax.set_xlabel("Time after the foot leaves the ground (ms)")
        _percent(ax)
        if group == groups[-1]:
            _name_line_ends(ax, ends, 0.05)
    axes[0][0].set_ylabel("Balanced accuracy, 4 movements")
    fig.savefig(out); plt.close(fig)


def fig_sensors(s: dict, out: Path) -> None:
    rows = [(s["movement"][n]["title"], s["movement"][n][str(KEY_MS)], BLUE if n == "shin_imu" else PALE)
            for n in SENSOR_ROWS if n in s["movement"] and n != "one_strap"]
    if "one_strap" in s["straps"]:
        rows.insert(1, (s["movement"]["one_strap"]["title"], s["straps"]["one_strap"]["either"], PALE))
    rows.append(("Authors' method, 2 shin motion sensors", s["recipe"]["shin imu"][str(KEY_MS)], PALE))
    groups = [g for g in ("stroke", "healthy") if s[g]]
    fig = _figure(9.6, 0.33 * len(rows) + 1.0, f"Which sensors are needed? Accuracy {KEY_MS / 1000:g} s after foot lift",
                  "Average over people the model has never seen, with 95% intervals.")
    axes = fig.subplots(1, len(groups), sharey=True, squeeze=False)
    for ax, group in zip(axes[0], groups, strict=True):
        _dots(ax, [(t, d[group], color) for t, d, color in rows])
        _reference(ax, 0.25, "chance", horizontal=False)
        ax.set_title(f"{'Stroke patients' if group == 'stroke' else 'Healthy adults'} (n = {s[group]})", pad=18)
        ax.set_xlim(0.2, 1.06); ax.set_xticks([0.25, 0.5, 0.75, 1.0]); _percent(ax, "x"); ax.set_xlabel("Balanced accuracy")
    fig.savefig(out); plt.close(fig)


def fig_questions(s: dict, out: Path) -> None:
    rows = [(f"{t['name']}  {t['question']}", t["difference"], BLUE) for t in s["hypotheses"] if t["unit"] == "points"]
    more = {"shin_imu - all_imu": "2 motion sensors instead of 8", "shin_imu - shin_imu_emg": "Shin motion alone instead of motion + muscle",
            "full - full_shuffled": "Real instead of shuffled EEG, all sensors worn", "shin_history - shin_imu": "Also seeing 1 s before foot lift"}
    rows += [(title, s["comparisons"][k]["difference"], PALE) for k, title in more.items() if k in s["comparisons"]]
    fig = _figure(9.6, 0.36 * len(rows) + 0.7, "What makes a difference?",
                  f"Paired within person, {KEY_MS / 1000:g} s after foot lift, 95% intervals. Blue: questions fixed in advance.")
    ax = fig.subplots()
    _dots(ax, rows, fmt=_signed)
    low, high = min(r[1][1] for r in rows), max(r[1][2] for r in rows)
    ax.set_xlim(low - 0.2 * (high - low), high + 0.06 * (high - low))  # room for a number on the left
    ax.axvline(0, color=AXIS, lw=1.2, zorder=1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(lambda v, _: f"{round(100 * v, 2):+g}".replace("-", "\u2212") if abs(v) > 1e-9 else "0")
    ax.set_xlabel("Change in balanced accuracy (points)")
    fig.savefig(out); plt.close(fig)


def fig_confusion(s: dict, out: Path) -> None:
    c = s["confusion"]
    fig = _figure(8.2, 3.4, f"What gets confused {c['ms'] / 1000:g} s after foot lift", "Two shin motion sensors. Each row adds up to 100%.")
    axes = fig.subplots(1, 2)
    names = [NICE[k] for k in c["classes"]]
    for ax, key, title in zip(axes, ("all", "stroke"), ("Everyone", "Stroke patients"), strict=True):
        m = np.array(c[key])
        ax.pcolormesh(np.arange(5) - 0.5, np.arange(5) - 0.5, m, cmap=BLUES, vmin=0, vmax=1, edgecolors="white", linewidth=2)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{100 * m[i, j]:.0f}%", ha="center", va="center", fontsize=10, color="white" if m[i, j] > 0.45 else INK)
        ax.set_xticks(range(4), names, fontsize=9); ax.set_yticks(range(4), names if ax is axes[0] else [""] * 4)
        ax.set_ylim(3.5, -0.5); ax.grid(False); ax.set_xlabel("Recognized as"); ax.set_title(title)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("What the person did")
    fig.savefig(out); plt.close(fig)


def fig_commit(s: dict, out: Path) -> None:
    points = s["commit"]["points"]
    fig = _figure(5.8, 3.4, "Deciding as soon as the model is sure enough", "Each dot is one confidence threshold.")
    ax = fig.subplots()
    for group, color, name in (("stroke", BLUE, "Stroke patients"), ("healthy", PALE, "Healthy adults")):
        if s[group]:
            x, y = ([p[k][group][0] for p in points] for k in ("median_ms", "accuracy"))
            ax.plot(x, y, "-o", color=color, ms=8, mec="white", mew=1.5, label=f"{name} (n = {s[group]})")
            if group == "stroke":
                for p, a, b in zip(points, x, y, strict=True):
                    if p["threshold"] in (0.5, 0.8, 0.95):
                        ax.annotate(f"{100 * p['threshold']:.0f}% sure", (a, b), xytext=(-7, 8), textcoords="offset points", fontsize=8.5, va="center", ha="right")
    ax.set_xlabel("Median time from foot lift to decision (ms)"); ax.set_ylabel("Balanced accuracy"); _percent(ax)
    ax.margins(y=0.1); ax.set_xlim(left=0); ax.legend(loc="lower right")
    fig.savefig(out); plt.close(fig)


def fig_people(s: dict, out: Path) -> None:
    score = np.array(s["movement"]["shin_imu"][str(KEY_MS)]["per_person"])
    sick = np.array([p.startswith("sub-st") for p in s["subjects"]])
    fig = _figure(9.2, 3.4, f"Every person, two shin motion sensors, {KEY_MS / 1000:g} s after foot lift", "Nobody here was seen in training.")
    axes = fig.subplots(1, 2, sharey=True)
    ax, at = axes[0], 0
    for keep, color, name in ((sick, BLUE, "Stroke patients"), (~sick, PALE, "Healthy adults")):
        if keep.any():
            y = np.sort(score[keep])
            ax.plot(np.arange(len(y)) + at, y, "o", ms=8, color=color, mec="white", mew=1.2)
            ax.annotate(name, (at + (len(y) - 1) / 2, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=9)
            at += len(y) + 3
    ax.set_xticks([]); ax.grid(axis="x", visible=False); ax.set_xlabel("One dot per person, sorted"); ax.set_ylabel("Balanced accuracy")
    _reference(ax, 0.25, "chance 25%"); ax.set_ylim(0.2, 1.02); _percent(ax)
    ax, k = axes[1], s["clinical"].get("fma_le")
    if k:
        ax.plot(k["x"], k["y"], "o", ms=8, color=BLUE, mec="white", mew=1.2)
        ax.set_xlabel("Leg function, Fugl-Meyer score (34 = no impairment)")
        ax.set_title(f"Patients: rank correlation {k['rho']:+.2f} (p = {k['p']:.2f})".replace("-", "\u2212"), fontsize=9.5, fontweight="normal")
    fig.savefig(out); plt.close(fig)


def fig_personal(s: dict, out: Path) -> None:
    d = s["personal"]
    shots = sorted(d, key=int)
    fig = _figure(5.8, 3.2, "Does a little personal data help?", f"Same test movements for every point, {KEY_MS / 1000:g} s after foot lift, 95% intervals.")
    ax = fig.subplots()
    for group, color, name in (("stroke", BLUE, "Stroke patients"), ("healthy", PALE, "Healthy adults")):
        if s[group]:
            m = np.array([d[k][group] for k in shots])
            x = np.array([int(k) for k in shots]) + (0.0 if group == "stroke" else 0.1)
            ax.vlines(x, m[:, 1], m[:, 2], color=color, lw=2, alpha=0.55)
            ax.plot(x, m[:, 0], "-o", color=color, ms=8, mec="white", mew=1.5, label=name)
    ax.set_xticks([int(k) for k in shots]); ax.set_xlabel("Labeled examples of each movement from the new person")
    ax.set_ylabel("Balanced accuracy"); _percent(ax); ax.legend(loc="lower right")
    fig.savefig(out); plt.close(fig)


def fig_before(s: dict, out: Path) -> None:
    fig = _figure(6.4, 3.3, "Obstacle or step up: is it visible before the foot moves?", "Two choices. Only movements with at least one quiet second before them.")
    ax = fig.subplots()
    for name, title, color in (("before_imu", "8 motion sensors", BLUE), ("before_emg", "8 muscle sensors", ORANGE), ("before_eeg", "59 EEG electrodes", AQUA)):
        if name in s["before"]:
            d = s["before"][name]
            ax.plot(d["ms"], d["curve"], color=color, label=title)
    _reference(ax, 0.5, "chance 50%", below=True)
    ax.set_ylim(bottom=min(ax.get_ylim()[0], 0.488))
    ax.set_xlabel("Time before the foot leaves the ground (ms)"); ax.set_ylabel("Balanced accuracy"); _percent(ax)
    ax.set_xlim(min(ax.get_xlim()[0], -980), 0); ax.legend(loc="upper left")
    fig.savefig(out); plt.close(fig)


def fig_muscle(s: dict, r: Results, out: Path) -> None:
    """Measured and estimated activity of one typical patient, and the correlation for each muscle over everyone."""
    d = s["muscle"]["muscle_shin"]
    pool = np.flatnonzero(r.stroke) if r.stroke.any() else np.arange(len(r.people))
    score = np.array(d["model"]["per_person"])[pool]
    typical = r.people[pool[np.argsort(score)[len(score) // 2]]]
    file = next(f for f in r.files("muscle_shin") if typical in np.unique(np.load(f)["person"]))
    with np.load(file) as f:
        mine = f["person"] == typical
        guess, truth, label, side = f["guess"][mine].astype(float), f["truth"][mine].astype(float), f["label"][mine], f["side"][mine]
        usable = f["usable"][typical]
    fig = _figure(10.6, 3.7, "Muscle activity without muscle electrodes",
                  f"Left: leg that makes the movement, average for {r.subjects[typical]}, the patient with the median result. Right: average over people.",
                  [_key(INK, "Measured by EMG electrodes", width=1.6), _key(BLUE, "Estimated from two shin motion sensors"),
                   _key(PALE, "Average curve, told the true movement, leg and time", "o", "")])
    grid = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.5])
    ms = (np.arange(truth.shape[-1]) + 1) * 20
    first = None
    for i, muscle in enumerate((0, 2)):  # shin (lifts the foot) and calf (pushes off) of the leg that makes the movement
        for c in range(4):
            ax = fig.add_subplot(grid[i, c], sharey=first)
            first = first or ax
            m = np.flatnonzero((label == c) & usable[4 * side + muscle])
            if len(m):
                ax.plot(ms, truth[m, 4 * side[m] + muscle].mean(0), color=INK, lw=1.6)
                ax.plot(ms, guess[m, 4 * side[m] + muscle].mean(0), color=BLUE)
            ax.set_xticks([0, 500, 1000], ["0", "500", "1,000"] if i else [""] * 3)
            ax.tick_params(labelleft=c == 0)
            if i == 0:
                ax.set_title(NICE[CLASSES[c]])
            if c == 0:
                ax.set_ylabel(("Shin muscle", "Calf muscle")[i] + "\nactivity (SD)")
            if i == 1 and c == 0:
                ax.set_xlabel("ms after foot lift")
    ax = fig.add_subplot(grid[:, 4])
    order = [m for pair in zip(range(4), range(4, 8), strict=True) for m in pair]
    model, template = (np.array(d["muscles"][k]) for k in ("model", "template"))
    for y, m in enumerate(order):
        ax.plot([template[m], model[m]], [y, y], color=AXIS, lw=2, zorder=1)
        ax.plot(template[m], y, "o", ms=8, color=PALE, mec="white", mew=1.5)
        ax.plot(model[m], y, "o", ms=8, color=BLUE, mec="white", mew=1.5)
    ax.set_yticks(range(8), [f"{('left', 'right')[m // 4]} {SHORT[m % 4]}" for m in order]); ax.set_ylim(7.6, -0.6)
    ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False); ax.set_xlabel("Correlation with measured activity"); ax.set_title("All test people")
    fig.savefig(out); plt.close(fig)


def fig_stream(s: dict, out: Path) -> None:
    fig = _figure(5.8, 3.4, "Running all the time, never told when a step starts", "Whole recordings, two shin motion sensors. Each dot is one threshold.")
    ax = fig.subplots()
    keys = sorted(s["stream"], key=float)
    for group, color, name in (("stroke", BLUE, "Stroke patients"), ("healthy", PALE, "Healthy adults")):
        if s[group]:
            x, y = ([s["stream"][k][m][group][0] for k in keys] for m in ("false_per_min", "detected"))
            ax.plot(x, y, "-o", color=color, ms=8, mec="white", mew=1.5, label=name)
            if group == "stroke":
                for k, a, b in zip(keys, x, y, strict=True):
                    if float(k) in (0.5, 0.8, 0.95):
                        ax.annotate(f"{100 * float(k):.0f}% sure", (a, b), xytext=(9, -5), textcoords="offset points", fontsize=8.5, va="center")
    ax.set_xlabel("False alarms per minute"); ax.set_ylabel("Obstacles and steps detected"); _percent(ax); ax.margins(y=0.1)
    ax.set_xlim(left=0); ax.legend(loc="lower right")
    fig.savefig(out); plt.close(fig)


def fig_audit(a: dict, out: Path) -> None:
    fig = _figure(9.2, 2.6, "Checking for a shortcut", "Turns happen in every block. If they revealed the block, a model could use the clock instead of the movement.")
    axes = fig.subplots(1, 2)
    ax = axes[0]
    for i, c in enumerate(CLASSES):
        low, mid, high = a["order"][c]
        ax.plot([low, high], [i, i], color=PALE, lw=8, solid_capstyle="butt"); ax.plot(mid, i, "o", ms=8, color=INK, mec="white", mew=1.5)
    ax.set_yticks(range(4), [NICE[c] for c in CLASSES], color=INK); ax.set_ylim(3.6, -0.6); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1); _percent(ax, "x"); ax.set_xlabel("Position in the session (5th to 95th percentile)"); ax.set_title("Everyone did the tasks in the same order", pad=18)
    ax = axes[1]
    _dots(ax, [(TURNS[k], boot(np.array(v["per_person"])), PALE) for k, v in a["turns"].items()])
    _reference(ax, 1 / 3, "chance", horizontal=False)
    ax.set_xlim(0.25, 0.8); _percent(ax, "x"); ax.set_xlabel("Balanced accuracy, 3 task blocks"); ax.set_title("Can a turn give away its task block?", pad=18)
    fig.savefig(out); plt.close(fig)


# ------------------------------------------------------------------------------------------------------------ RESULTS.md
def _ci(v: list[float], scale: float = 100, digits: int = 1, unit: str = "%") -> str:
    if not np.isfinite(v[0]):
        return "–"
    return f"{scale * v[0]:.{digits}f}{unit} ({scale * v[1]:.{digits}f} to {scale * v[2]:.{digits}f})"


def _points(v: list[float]) -> str:
    if not np.isfinite(v[0]):
        return "–"
    return f"{100 * v[0]:+.1f} ({100 * v[1]:+.1f} to {100 * v[2]:+.1f})"


def _difference(h: dict) -> str:
    if h["unit"] == "points":
        return f"{_points(h['difference'])} points"
    mean, low, high = h["difference"]
    return f"{mean:+.2f} ({low:+.2f} to {high:+.2f}) in correlation"


def _p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def verdict(t: dict) -> str:
    low, high = t["difference"][1:]
    if t["p_holm"] < 0.05 and low > 0:
        return "Yes"
    if t["p_holm"] < 0.05 and high < 0:
        return "No, it was worse"
    return "No clear difference"


def _table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|",
                      *("| " + " | ".join(r) + " |" for r in rows)])


def clock_note(s: dict, a: dict) -> list[str]:
    """Stands next to the main result if turns give the task block away (docs/ANALYSIS_PLAN.md)."""
    turn = boot(np.array(a["turns"]["imu"]["per_person"])) if a else [0.0] * 3
    if turn[1] <= 1 / 3:
        return []
    # a model that knows the block this well and nothing else: step up and step down share a block, so 3 blocks for 4 movements
    alone, reached = 0.75 * turn[0], s["movement"]["shin_imu"][str(KEY_MS)]["all"][0]
    text = (f"> **Read these numbers together with the [shortcut check](#shortcut-check).** Everyone did the tasks in the same order, and motion signals "
            f"give a little of that away: from a turn, the task block can be guessed in {_ci(turn)} of cases, where chance is 33.3%. The accuracies may partly "
            f"reflect this. A model that knew only this would reach about {100 * alone:.0f}%, and the two-sensor network reaches {100 * reached:.0f}%.")
    return [text + (f" {clock_verdict(s['clock'])}" if "clock" in s else ""), ""]


def clock_verdict(c: dict) -> str:
    turns, mixed = c["turns"]["all"][1] > 0.5, c["mix_ups"]["all"][1] > 0
    if not turns and not mixed:
        return "Two checks on the trained networks find no clear sign that they use it."
    seen = [text for found, text in ((turns, "their answers to turns lean towards the right block"), (mixed, "their mix-ups follow the order of the tasks")) if found]
    return f"The trained networks do use some of it: {' and '.join(seen)}."


def write_results(s: dict, a: dict, run: Path, extra: dict) -> None:
    def picture(name: str, alt: str) -> str:
        return f"![{alt}](figures/{name}.png)\n" if (run / "figures" / f"{name}.png").exists() else ""

    design = extra.get("config", {}).get("evaluate") != "held_out"
    m, key = s["movement"], str(KEY_MS)
    groups = [g for g in ("all", "stroke", "healthy") if g == "all" or s[g]]
    label = {"all": f"Everyone (n = {s['people']})", "stroke": f"Stroke patients (n = {s['stroke']})", "healthy": f"Healthy adults (n = {s['healthy']})"}
    t = ["# Results", "", "This page is written by `stepahead score` from `summary.json`. No number was typed by hand.", ""]
    if design:
        t += ["> **Design-phase run on the development people. These numbers are not results.**", ""]
    t += [f"Tested on {s['people']} people ({s['stroke']} stroke patients, {s['healthy']} healthy adults) that the models never saw in training. "
          f"{s['seeds']} random seed{'s' if s['seeds'] != 1 else ''}. Numbers are averages over people with 95% bootstrap intervals.", ""]
    t += ["## The questions fixed in advance", "",
          _table(["Question", "Difference", "p (Holm)", "People better / worse", "Answer"],
                 [[f"**{h['name']}** {h['question']}", _difference(h), _p(h["p_holm"]), f"{h['better']} / {h['worse']}", verdict(h)] for h in s["hypotheses"]]),
          "", *clock_note(s, a), picture("questions", "Paired differences with intervals")]
    t += ["## How early", "", _table(["Two shin motion sensors, time after foot lift", *(label[g] for g in groups)],
                                     [[f"{ms} ms", *(_ci(m["shin_imu"][ms][g]) for g in groups)] for ms in m["shin_imu"] if ms != "title"]),
          "", picture("time_curve", "Accuracy over time for motion, muscle and EEG")]
    if len(s.get("each_seed", [])) > 1:
        t += [f"At {KEY_MS} ms the random seeds, one by one, give {', '.join(f'{100 * v:.1f}%' for v in s['each_seed'])}.", ""]
    p = {f"{x['threshold']:g}": x for x in s["commit"]["points"]}["0.8"]
    t += [f"Deciding as soon as the model is 80% sure: median {p['median_ms']['all'][0]:.0f} ms after foot lift, balanced accuracy {_ci(p['accuracy']['all'])} "
          f"(patients: {p['median_ms']['stroke'][0]:.0f} ms, {_ci(p['accuracy']['stroke'])}). "
          f"In {_ci(p['before_end']['all'])} of the movements this is before the mark that ends the movement.", "", picture("commit", "Accuracy against decision time")]
    rows = [[d["title"], *(_ci(d[key][g]) for g in groups)] for n, d in m.items() if n != "one_strap"]
    rows += [[f"Authors' method, re-created: {RECIPE[n]}", *(_ci(s["recipe"][n][key][g]) for g in groups)] for n in RECIPE if n in s["recipe"]]
    t += [f"## Every model, {KEY_MS / 1000:g} s after foot lift", "", _table(["Model", *(label[g] for g in groups)], rows), "",
          picture("sensors", "Accuracy by sensor set")]
    if "shin_imu - all_imu" in s["comparisons"]:
        d = s["comparisons"]["shin_imu - all_imu"]["difference"]
        t += [f"Two motion sensors against eight: {_points(d)} points. " + ("Two are as good as eight, by the limit set in advance (at most 3 points worse)."
              if d[1] > -0.03 else "The limit set in advance for \"as good as eight\" (at most 3 points worse) is not met."), ""]
    t += [picture("confusion", "Confusion matrices")]
    if s["straps"]:
        rows = []
        for n, title in (("shin_imu", "Trained with two straps, one is lost"), ("one_strap", "Trained for one strap")):
            d = s["straps"].get(n)
            if d:
                rows.append([title, _ci(d["either"]["all"]), _ci(d["affected_leg"]) if "affected_leg" in d else "–", _ci(d["unaffected_leg"]) if "unaffected_leg" in d else "–"])
        t += ["## Only one strap", "", _table(["", "Either leg, everyone", "Patients, affected leg", "Patients, other leg"], rows), ""]
    if s["personal"]:
        t += ["## A little personal data", "", _table(["Examples per movement", *(label[g] for g in groups)],
              [[k, *(_ci(v[g]) for g in groups)] for k, v in s["personal"].items()]), "", picture("personal", "Accuracy against personal examples")]
    if "transfer" in s:
        x = s["transfer"]
        t += ["## Whose data is needed for patients", "", _table(["Trained on", "Accuracy in patients"],
              [["Patients and healthy adults", _ci(x["everyone"])], ["Healthy adults only", _ci(x["healthy_only"])], ["Patients only", _ci(x["patients_only"])]]), ""]
    if s["muscle"]:
        rows = [[d["title"], *(_ci(d["model"][g], 1, 2, "") for g in groups), _ci(d["template"]["all"], 1, 2, ""), f"{d['gain']['better']} / {d['gain']['n']}"] for d in s["muscle"].values()]
        t += ["## Muscle activity without electrodes", "", "Correlation over time with the activity measured by EMG electrodes. The comparison curve is told the true movement, leg and timing.", "",
              _table(["Estimated from", *(label[g] for g in groups), "Average curve, everyone", "People better"], rows), "", picture("muscle", "Measured and estimated muscle activity")]
    if s["before"]:
        t += ["## Before the foot moves", "", _table(["Obstacle or step up, decided at foot lift", *(label[g] for g in groups)],
              [[d["title"], *(_ci(d["at_lift"][g]) for g in groups)] for d in s["before"].values()]), "", picture("before", "Accuracy before foot lift")]
    if s["stream"]:
        t += ["## Running all the time", "", "Whole recordings, without being told when a step starts. The 80% threshold was fixed in advance.", "",
              _table(["Threshold", "Detected", "Wrong movement", "Delay after foot lift (ms)", "False alarms per minute"],
                     [[f"{100 * float(k):.0f}%", _ci(v["detected"]["all"]), _ci(v["wrong"]["all"]), _ci(v["delay_ms"]["all"], 1, 0, ""), _ci(v["false_per_min"]["all"], 1, 2, "")]
                      for k, v in s["stream"].items()]), "", picture("stream", "Detection against false alarms")]
    t += ["## Every person", "", picture("people", "Accuracy of every person")]
    if s["clinical"]:
        t += [_table(["In patients, accuracy and", "Rank correlation", "p", "n"], [[d["title"], f"{d['rho']:+.2f}", _p(d["p"]), str(d["n"])] for d in s["clinical"].values()]), ""]
    if a:
        t += ["## Shortcut check", "", "Everyone walked first, then stepped over obstacles, then stepped up and down. Is there anything in the signals that gives this order away?", "",
              picture("audit", "Task order and the turn test"),
              _table(["From a turn, guess the task block (chance 33.3%)", "Accuracy", "With shuffled labels"],
                     [[TURNS[k], _ci(boot(np.array(v["per_person"]))), f"{100 * v['shuffled_labels']:.1f}%"] for k, v in a["turns"].items()]), ""]
    if "clock" in s:
        c = s["clock"]
        t += [f"**The trained two-sensor networks.** {clock_verdict(c)} The numbers are from their answers {c['ms']} ms after the start of a turn or movement.", "",
              _table(["Check on the trained networks", *(label[g] for g in groups), "Without a clock"],
                     [["Given a turn, they favor the block it came from", *(_ci(c["turns"][g]) for g in groups), "50%"],
                      ["The same for the real movements, for comparison", *(_ci(c["movements"][g]) for g in groups), "–"],
                      ["Obstacle and step-up mix-ups that follow the task order, minus those against it (points)", *(_points(c["mix_ups"][g]) for g in groups), "0"]]), ""]
    if "export" in extra:
        x = extra["export"]
        t += ["## On the device", "", _table(["", ""], [[k, str(v)] for k, v in x["readable"].items()]), ""]
    if extra.get("machine"):
        t += ["## Run", "", _table(["", ""], [[k, str(v)] for k, v in {**extra["machine"], "EEG cleaning": s["eeg_cleaning"]}.items()]), ""]
    (run / "RESULTS.md").write_text("\n".join(t), encoding="utf-8", newline="\n")


def report(run: str, cache: str) -> None:
    _style()
    folder = Path(run)
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    a = json.loads((folder / "audit.json").read_text(encoding="utf-8")) if (folder / "audit.json").exists() else {}
    extra = {k: json.loads((folder / f"{k}.json").read_text(encoding="utf-8")) for k in ("config", "export", "machine") if (folder / f"{k}.json").exists()}
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    jobs = {"time_curve": lambda f: fig_time(s, f), "sensors": lambda f: fig_sensors(s, f), "questions": lambda f: fig_questions(s, f),
            "confusion": lambda f: fig_confusion(s, f), "commit": lambda f: fig_commit(s, f), "people": lambda f: fig_people(s, f)}
    if s["personal"]:
        jobs["personal"] = lambda f: fig_personal(s, f)
    if s["before"]:
        jobs["before"] = lambda f: fig_before(s, f)
    if "muscle_shin" in s["muscle"]:
        jobs["muscle"] = lambda f: fig_muscle(s, Results(run, cache), f)
    if s["stream"]:
        jobs["stream"] = lambda f: fig_stream(s, f)
    if a:
        jobs["audit"] = lambda f: fig_audit(a, f)
    for name, draw in jobs.items():
        draw(figures / f"{name}.png")
    write_results(s, a, folder, extra)
    print(f"  {len(jobs)} figures and RESULTS.md in {folder}", flush=True)
