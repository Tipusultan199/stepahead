"""Command line: ``stepahead run`` does the whole study; every stage is also a command of its own."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from .machine import cpus, memory_gb

DATA = "data/locomotion-bids-v1.0.3.zip"
TRAINING_CODE = ("constants", "data", "eeg", "experiment", "model", "prepare", "signals", "stream", "train", "variants")


def _code_id(names: tuple[str, ...] = TRAINING_CODE) -> str:
    """Short fingerprint of the code that makes the predictions, so that results can be traced to it."""
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode() + (Path(__file__).parent / f"{name}.py").read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:10]


def _machine(hours: float | None) -> dict:
    import numpy
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU run)"
    d = {"GPU": gpu, "CPU cores used": cpus(), "Python": platform.python_version(), "PyTorch": torch.__version__,
         "NumPy": numpy.__version__, "Code fingerprint": _code_id()}
    if hours is not None:
        d["Training time"] = f"{hours:.1f} h"
    return d


def _settle(out: Path, cfg) -> None:
    """Results made with other settings or other training code are never mixed: the older folder is renamed, not overwritten."""
    mine, path = json.loads(json.dumps({**cfg.dump(), "code": _code_id()})), out / "config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != mine:
        old = out.with_name(f"{out.name}.before-{time.strftime('%m%d-%H%M%S')}")
        out.rename(old)
        print(f"  the settings or the training code changed: earlier results are now in {old}")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mine, indent=1), encoding="utf-8")


def _stage(name: str) -> None:
    print(f"\n== {name}  ({time.strftime('%H:%M:%S')})", flush=True)


def _train(a, cfg, out: Path) -> None:
    from .experiment import run_all

    clock, t0 = out / "seconds.json", time.time()
    before = json.loads(clock.read_text()) if clock.exists() else 0.0

    def save_time() -> None:  # after every unit, so that the total is right even if the run is stopped and started again
        total = before + time.time() - t0
        clock.write_text(json.dumps(total))
        (out / "machine.json").write_text(json.dumps(_machine(total / 3600), indent=1), encoding="utf-8")

    device = a.device or None
    workers = a.workers or _train_workers(device)
    run_all(a.cache, str(out), cfg, device, workers, max(1, cpus() // max(workers, 1)), save_time)


def _train_workers(device: str | None) -> int:
    """The networks are small, so several training processes share one GPU: about one per two CPU cores."""
    import torch

    if device == "cpu" or not torch.cuda.is_available():
        return max(1, cpus() // 4)
    memory = torch.cuda.mem_get_info()[0] / 1e9  # free memory in GB; one process needs about 4
    return int(max(1, min(4, cpus() // 2, memory // 4.5)))


def run(a) -> None:
    from .audit import run_audit
    from .baselines import run_baselines
    from .experiment import Config
    from .prepare import prepare_all

    cfg = Config.load(a.config)
    out = Path(a.out or f"results/{cfg.name}")
    todo = set(a.stages or ("prepare", "audit", "baselines", "train", "score"))
    cpu = max(1, min(cpus() - 1, int(memory_gb() // 3)))  # one recording needs up to 3 GB while it is prepared
    if "prepare" in todo:
        _stage("1/5 preparing the recordings")
        prepare_all(a.data, a.cache, a.eeg, min(cpu, a.prepare_workers or cpu))
    _settle(out, cfg)
    if "audit" in todo and not (out / "audit.json").exists():
        _stage("2/5 looking for shortcuts in the data")
        run_audit(a.cache, str(out), cpu)
    if "baselines" in todo and not (out / "baselines.npz").exists():
        _stage("3/5 the dataset authors' method")
        run_baselines(a.cache, str(out), cfg.folds, cfg.evaluate, cfg.baseline_windows, cpu)
    if "train" in todo:
        _stage("4/5 training")
        _train(a, cfg, out)
    if "score" in todo:
        _stage("5/5 scoring, figures, export and demo")
        score(a.cache, out)
        pack(out, a.zip)


def score(cache: str, out: Path) -> None:
    from .demo import build
    from .deploy import export
    from .evaluate import evaluate
    from .report import report

    evaluate(str(out), cache)
    if (out / "raw" / "stream_shin").exists():
        export(str(out), cache)
    report(str(out), cache)
    if (out / "raw" / "stream_shin").exists():
        build(str(out), cache)


def pack(out: Path, name: str | None = None) -> Path:
    """One ZIP to take home: tables, figures, the demo page and the ONNX file. No recordings, no predictions per movement."""
    where = Path(name or f"results_{out.name}.zip")
    files = [p for p in sorted(out.rglob("*")) if p.is_file() and "raw" not in p.relative_to(out).parts and p.suffix != ".npz"]
    with zipfile.ZipFile(where, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, f"{out.name}/{p.relative_to(out).as_posix()}")
    print(f"  {where.resolve()} ({where.stat().st_size / 1e6:.1f} MB, {len(files)} files)", flush=True)
    return where


def _gpu_in_session() -> bool:
    """Does this session have a GPU at all, whether or not PyTorch can use it?"""
    try:
        return "GPU" in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return False


def check(a) -> None:
    """Is everything ready? Prints one line per item and never downloads or changes anything."""
    import importlib.util
    import shutil

    import torch

    from .constants import DATA_BYTES
    from .eeg import ica_available

    ok = True

    def line(good: bool | None, text: str) -> None:
        nonlocal ok
        ok &= good is not False
        print(f"  {'ok ' if good else 'NO ' if good is False else '-- '} {text}")

    line(sys.version_info >= (3, 10), f"Python {platform.python_version()}")
    if torch.cuda.is_available():
        free, total = (v / 1e9 for v in torch.cuda.mem_get_info())
        x = torch.randn(512, 512, device="cuda")
        line(bool(torch.isfinite(x @ x).all()), f"GPU {torch.cuda.get_device_name(0)}, {free:.0f} of {total:.0f} GB free, PyTorch {torch.__version__}")
    elif _gpu_in_session():
        line(False, f"PyTorch {torch.__version__} cannot use this machine's GPU. Install another build, for example:  "
                    "TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash hpc/setup_env.sh")
    elif shutil.which("nvidia-smi"):
        line(False, "this session has no GPU. Start a session with 1 GPU")
    else:
        line(None, "no GPU: training would run on the CPU, which is too slow for the main study")
    line(None if not ica_available() else True, "EEG cleaning with ICA" + ("" if ica_available() else ": mne or mne-icalabel is missing, a simpler cleaning would be used"))
    onnx = all(importlib.util.find_spec(m) for m in ("onnx", "onnxruntime"))
    line(True if onnx else None, "ONNX export" + ("" if onnx else ": onnx or onnxruntime is missing, the export step would be skipped"))
    data, here = Path(a.data), 0
    if data.is_file():
        here = data.stat().st_size
        line(here == DATA_BYTES, f"dataset ZIP, {here / 1e9:.2f} of {DATA_BYTES / 1e9:.2f} GB")
    else:
        line(data.is_dir(), f"dataset {data}" + ("" if data.is_dir() else " is not there yet: bash hpc/download.sh"))
    free, need = shutil.disk_usage(".").free / 1e9, 5 + (0 if data.is_dir() else max(DATA_BYTES - here, 0) / 1e9)
    line(free > need, f"free disk space {free:.0f} GB ({need:.0f} needed)")
    line(True, f"{cpus()} CPU cores and {memory_gb():.0f} GB memory for this session, {_train_workers(None)} training processes")
    print("ready" if ok else "not ready yet")
    raise SystemExit(0 if ok else 1)


def main() -> None:
    p = argparse.ArgumentParser(prog="stepahead", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name: str, text: str, out: bool = True):
        c = sub.add_parser(name, help=text, description=text)
        c.add_argument("--cache", default="cache", help="folder of the prepared recordings")
        if out:
            c.add_argument("--out", help="results folder")
        return c

    c = command("run", "the whole study, or some of its stages; finished work is never repeated")
    c.add_argument("-c", "--config", default="configs/main.yaml")
    c.add_argument("--data", default=DATA, help="the dataset ZIP as downloaded, or an unpacked folder")
    c.add_argument("--eeg", choices=("auto", "ica", "simple"), default="auto", help="EEG cleaning for the teacher networks")
    c.add_argument("--stages", nargs="+", choices=("prepare", "audit", "baselines", "train", "score"))
    c.add_argument("--workers", type=int, help="training processes that share the GPU")
    c.add_argument("--prepare-workers", type=int)
    c.add_argument("--device", help="cuda or cpu")
    c.add_argument("--zip", help="name of the results ZIP")
    c = command("score", "scoring, figures, export and demo for a results folder")
    c = command("pack", "make the results ZIP again")
    c = command("check", "is this computer ready for the study?", out=False)
    c.add_argument("--data", default=DATA)
    c = sub.add_parser("synth", help="write a small made-up dataset for trying the pipeline")
    c.add_argument("where")
    a = p.parse_args()
    if a.command == "run":
        run(a)
    elif a.command == "check":
        check(a)
    elif a.command == "synth":
        from .synth import make_dataset

        print(make_dataset(a.where, zipped=a.where.endswith(".zip")))
    else:
        out = Path(a.out or "results/main")
        score(a.cache, out) if a.command == "score" else pack(out)


if __name__ == "__main__":
    main()
