"""The whole study from raw files to the results ZIP, very small and on made-up data."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from stepahead.experiment import Config, run_all
from stepahead.train import Recipe

ROOT = Path(__file__).resolve().parents[1]


def test_configs_are_valid():
    for path in sorted((ROOT / "configs").glob("*.yaml")):
        cfg = Config.load(path)
        assert cfg.name == path.stem
        assert 500 in cfg.baseline_windows  # the primary comparison needs it
    assert Config.load(ROOT / "configs/main.yaml").evaluate == "held_out"


def test_unknown_settings_are_refused(tmp_path):
    (tmp_path / "x.yaml").write_text("foldz: 3\n")
    with pytest.raises(SystemExit, match="foldz"):
        Config.load(tmp_path / "x.yaml")


def test_a_failed_unit_is_reported_and_the_others_finish(cache, tmp_path, capfd):
    cfg = Config(folds=2, seeds=1, variants=["all_imu", "no such network"], recipe=Recipe(steps=1, batch=8, width=8))
    finished = []
    with pytest.raises(SystemExit, match="2 of 2 units failed"):
        run_all(str(cache), str(tmp_path), cfg, "cpu", 2, 1, lambda: finished.append(1))
    assert len(list((tmp_path / "raw/all_imu").glob("*.npz"))) == 2 and not finished  # what was finished is kept
    assert "no such network" in capfd.readouterr().err  # the reason is in the log


def test_whole_study(dataset, cache, tmp_path):
    def stepahead(*args):
        env_path = str(ROOT / "src")
        code = f"import sys; sys.path.insert(0, {env_path!r}); from stepahead.cli import main; main()"
        done = subprocess.run([sys.executable, "-W", "ignore", "-c", code, *args], cwd=tmp_path, capture_output=True, text=True,
                              env={**__import__("os").environ, "PYTHONPATH": env_path, "PYTHONUTF8": "1"})
        assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-3000:]
        return done.stdout

    command = ("run", "-c", str(ROOT / "configs/smoke.yaml"), "--data", str(dataset), "--cache", str(cache), "--eeg", "simple", "--workers", "2")  # on the GPU if there is one
    stepahead(*command)
    out = tmp_path / "results/smoke"
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["people"] == 4 and "sub-hc01" not in s["subjects"]  # the development person is not scored
    assert [h["name"] for h in s["hypotheses"]] == ["H1", "H2", "H3", "H4"]
    assert 0 <= s["clock"]["turns"]["all"][0] <= 1  # the trained networks were tried on turns
    assert sum(s["each_seed"]) / s["seeds"] == pytest.approx(s["movement"]["shin_imu"]["500"]["all"][0])
    text = (out / "RESULTS.md").read_text(encoding="utf-8")
    assert "nan" not in text.lower().split("## run")[0].replace("finance", "")
    assert len(list((out / "figures").glob("*.png"))) == 11
    page = (out / "demo.html").read_text(encoding="utf-8")
    assert "/*DATA*/null" not in page and len(page) > 200_000
    names = zipfile.ZipFile(tmp_path / "results_smoke.zip").namelist()
    assert "smoke/RESULTS.md" in names and not [n for n in names if "raw" in n or n.endswith((".npz", ".pt", ".bdf"))]
    # a second start finds everything done
    again = stepahead(*command, "--stages", "train")
    assert "shin_imu" not in again
