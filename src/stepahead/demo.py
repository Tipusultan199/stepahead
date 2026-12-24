"""demo.html: one self-contained page in which the network runs live, in plain JavaScript, on a patient it never saw.

The patient is not picked by hand: it is the one with the median detection rate among all test patients. The three clips
are taken around the middle of the walking, obstacle and step blocks.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import torch

from .constants import DATA_DOI, GYR_SCALE, MIRROR_SIGN
from .data import OUTPUT_MS, load_person, read_participants, smoothed_activity
from .deploy import StreamingStep, multiply_adds, raw_motion
from .model import count_parameters, load_model

THRESHOLD = 0.8  # fixed in docs/ANALYSIS_PLAN.md
CLIP_S, LEAD_S = 32, 4
ACC_CODE, GYR_CODE = 2000.0, 10.0  # integer codes per g and per deg/s


def _b64(x: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode("ascii")


def pack_weights(step: StreamingStep) -> np.ndarray:
    """All weights as one half-precision vector, in the order the JavaScript reads them."""
    parts = [step.first.weight[:, :8], step.first.bias, step.second.weight, step.second.bias, step.muscle, step.fuse.weight, step.fuse.bias]
    for block in step.blocks:
        for layer in block:
            parts += [layer.weight, layer.bias]
    parts += [step.head.weight, step.head.bias]
    return np.concatenate([p.detach().numpy().ravel() for p in parts]).astype(np.float16)


def median_patient(summary: dict) -> str:
    """The test patient in the middle of the ranking by detection rate, then by false alarms."""
    d = summary["stream"][str(THRESHOLD)]
    rows = sorted((hit, -alarm, name) for hit, alarm, name in
                  zip(d["detected"]["per_person"], d["false_per_min"]["per_person"], summary["subjects"], strict=True))
    patients = [r for r in rows if r[2].startswith("sub-st")] or rows
    return patients[len(patients) // 2][2]


def clip_starts(ev: dict[str, np.ndarray], frames: int) -> list[tuple[str, int]]:
    """First frame of each clip: a few movements before the middle one of its kind."""
    out = []
    for name, c in (("Walking", 0), ("Obstacles", 1), ("Steps", 2)):
        starts = ev["start"][(ev["label"] == c) & ~ev["calibration"]]
        if len(starts):
            middle = int(starts[len(starts) // 2]) // 10
            first = middle - (CLIP_S // 2) * 100
            out.append((name, int(np.clip(first, 0, frames - CLIP_S * 100)) // 2 * 2))
    return out


def build(run: str, cache: str, out: str | None = None) -> Path:
    folder = Path(run)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    subject = median_patient(summary)
    for path in sorted((folder / "raw" / "stream_shin").glob("f*_s*.pt")):
        net, unseen = load_model(path)
        if subject in unseen:
            break
    else:
        raise SystemExit(f"no saved network that has never seen {subject}")
    step = StreamingStep(net).eval()
    with torch.no_grad():  # the page holds half-precision weights; the reference below uses exactly the same numbers
        for p in step.parameters():
            p.copy_(p.half().float())
        step.muscle.copy_(step.muscle.half().float())
    person = load_person(Path(cache) / f"{subject}.npz")
    motion = raw_motion(person, net.modules_used)
    ev = {k[3:]: v for k, v in person.items() if k.startswith("ev_")}
    code = np.array([ACC_CODE] * 3 + [GYR_CODE] * 3)
    activity = smoothed_activity(person["wear"])
    a, b = person["walk_frames"]
    axis = int(motion[a:b, 0, 3:].std(0).argmax())
    clips = []
    for name, first in clip_starts(ev, len(motion)):
        stop = min(first + CLIP_S * 100, len(motion) // 2 * 2)
        coded = np.clip(np.round(motion[first:stop] * code), -32767, 32767).astype(np.int16)
        reference = reference_run(step, (coded / code).astype(np.float32))
        measured = activity[first // 2 : stop // 2].copy()
        measured[:, person["emg_bad"]] = np.nan
        inside = (ev["end"] > first * 10) & (ev["start"] < stop * 10)
        moves = [[int(s) - first * 10, int(e) - first * 10, int(c) + 1, int(k)] for s, e, c, k in
                 zip(ev["start"][inside], ev["end"][inside], ev["label"][inside], ev["side"][inside], strict=True)]
        turns = [[int(s) - first * 10, int(e) - first * 10] for s, e in zip(ev["turn_start"], ev["turn_end"], strict=True) if e > first * 10 and s < stop * 10]
        clips.append({"name": name, "motion": _b64(coded), "measured": _b64(measured.astype(np.float16)),
                      "reference": _b64(reference.astype(np.float16)), "moves": moves, "turns": turns})
    info = {r["participant_id"]: r for r in read_participants(cache)}[subject]
    d = summary["stream"][str(THRESHOLD)]
    at = summary["subjects"].index(subject)
    design = subject_is_development(subject)
    data = {
        "net": {"sensors": len(net.modules_used), "width": net.width, "outputs": net.head.out_channels, "dilations": step.dilations,
                "sign": [[1] * 6 if m < 4 else [int(v) for v in MIRROR_SIGN] for m in net.modules_used], "gyrScale": GYR_SCALE,
                "weights": _b64(pack_weights(step)), "parameters": count_parameters(net), "work": multiply_adds(step)},
        "threshold": THRESHOLD, "msPerOutput": OUTPUT_MS, "accCode": ACC_CODE, "gyrCode": GYR_CODE, "axis": axis, "lead": LEAD_S, "clips": clips,
        "person": {"id": subject, "patients": summary["stroke"], "affected": info["affected_side"], "leg": info["fma_le"], "days": info["days_from_symptom_onset_to_recording"],
                   "detected": d["detected"]["per_person"][at], "alarms": d["false_per_min"]["per_person"][at], "design": design},
        "doi": DATA_DOI,
    }
    page = (Path(__file__).with_name("demo.html")).read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))
    where = Path(out) if out else folder / "demo.html"
    where.write_text(page, encoding="utf-8", newline="\n")
    print(f"  {where} ({where.stat().st_size / 1e6:.1f} MB): {subject}, median of {summary['stroke'] or summary['people']} test people", flush=True)
    return where


def subject_is_development(subject: str) -> bool:
    from .constants import DEV_SUBJECTS

    return subject in DEV_SUBJECTS


@torch.no_grad()
def reference_run(step: StreamingStep, motion: np.ndarray) -> np.ndarray:
    """Movement probabilities for a clip, starting from an empty memory: outputs x 5."""
    state, worn, out = torch.zeros(1, step.state_size), torch.ones(1, motion.shape[1]), []
    for j in range(len(motion) // 2):
        prob, _, state = step(torch.from_numpy(motion[2 * j : 2 * j + 2].transpose(1, 2, 0)[None]), worn, state)
        out.append(prob[0].numpy())
    return np.array(out)
