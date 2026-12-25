"""The numbers in README.md are typed by hand, so they are compared with the results they come from."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from stepahead.demo import THRESHOLD, median_patient

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/results"
pytestmark = pytest.mark.skipif(not (RESULTS / "summary.json").exists(), reason="the results of the main run are not in this copy")


@pytest.fixture(scope="module")
def summary():
    return json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8").replace("*", "").replace("\u2212", "-")


def _line(text: str, start: str) -> str:
    found = [row for row in text.splitlines() if start in row]
    assert len(found) == 1, (start, len(found))
    return found[0]


def _points(v: list[float]) -> str:
    return f"{100 * v[0]:+.1f} points ({100 * v[1]:+.1f} to {100 * v[2]:+.1f})"


def test_accuracy_table(summary, readme):
    rows = {"| StepAhead, 2 shin motion sensors |": summary["movement"]["shin_imu"], "| The dataset authors' method, re-created": summary["recipe"]["shin imu"],
            "| StepAhead, 8 motion sensors |": summary["movement"]["all_imu"], "| StepAhead, 8 muscle sensors only |": summary["movement"]["all_emg"],
            "| StepAhead, 59 EEG electrodes only |": summary["movement"]["eeg"]}
    for title, d in rows.items():
        cells = [f"{100 * m:.1f}% ({100 * low:.1f} to {100 * high:.1f})" for m, low, high in (d["500"]["all"], d["500"]["stroke"])]
        assert [c.strip() for c in _line(readme, title).split("|")[2:4]] == cells


def test_the_four_answers(summary, readme):
    h1, h2, h3, h4 = summary["hypotheses"]
    row = _line(readme, "| Is it better than the dataset authors' method")
    assert "Yes." in row and h1["p_holm"] < 0.05 and f"better for {h1['better']} of {h1['n']} people" in row
    assert f"{100 * h1['difference'][0]:+.1f} points ({100 * h1['difference'][1]:.1f} to {100 * h1['difference'][2]:.1f})" in row
    for h, start in ((h2, "| Does learning from muscle signals help"), (h3, "| Does EEG in a teacher network help")):
        row = _line(readme, start)
        assert "No clear difference." in row and h["p_holm"] >= 0.05 and _points(h["difference"]) in row
    row, muscle = _line(readme, "| Can two motion sensors estimate"), summary["muscle"]["muscle_shin"]
    assert "Yes." in row and h4["p_holm"] < 0.05 and h4["better"] == h4["n"] == summary["people"] and f"better for all {h4['n']} people" in row
    assert f"Correlation {muscle['model']['all'][0]:.2f}, against {muscle['template']['all'][0]:.2f}" in row


def test_the_other_numbers(summary, readme):
    assert _points(summary["comparisons"]["shin_imu - all_imu"]["difference"]) in _line(readme, "Two sensors are as good as eight")
    assert summary["comparisons"]["shin_imu - all_imu"]["difference"][1] > -0.03  # the limit in the analysis plan
    assert _points(summary["comparisons"]["full - full_shuffled"]["difference"]) in _line(readme, "EEG did not help anywhere")
    sure = next(p for p in summary["commit"]["points"] if p["threshold"] == 0.8)
    row = _line(readme, "as soon as it is 80% sure")
    assert f"{sure['median_ms']['all'][0] / 1000:.2f} s after foot lift" in row and f"right {100 * sure['accuracy']['all'][0]:.1f}% of the time" in row
    device = json.loads((RESULTS / "export.json").read_text(encoding="utf-8"))
    assert f"{device['runs']['ONNX Runtime']['ms_median']:.2f} ms" in _line(readme, "One decision takes")
    stream, row = summary["stream"]["0.8"], _line(readme, "Continuous use.")
    assert re.findall(r"[\d.]+(?=%| false)", row) == [f"{100 * stream['detected']['all'][0]:.0f}", f"{100 * stream['wrong']['all'][0]:.0f}", f"{stream['false_per_min']['all'][0]:.1f}"]
    score, row = np.array(summary["movement"]["shin_imu"]["500"]["per_person"]), _line(readme, "Some people.")
    assert f"{(score < 0.8).sum()} of the {len(score)} are below 80%" in row and f"one patient is at {100 * score.min():.0f}%" in row and (score < 0.6).sum() == 1
    assert f"reaches {100 * summary['straps']['one_strap']['either']['all'][0]:.0f}%" in _line(readme, "One sensor.")


def test_the_moving_picture(summary, readme):
    d, patient = summary["stream"][str(THRESHOLD)], summary["subjects"].index(median_patient(summary))
    assert f"also {d['false_per_min']['per_person'][patient]:.1f} false alarms per minute" in _line(readme, "median detection rate")
    assert (ROOT / "docs/demo.gif").exists()


def test_the_example_runs(monkeypatch):
    pytest.importorskip("onnxruntime")
    code = re.search(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S).group(1)
    monkeypatch.chdir(ROOT)
    found = {}
    exec(code, found)
    assert found["movement"].shape == (1, 5) and np.isclose(found["movement"].sum(), 1) and found["muscles"].shape == (1, 8)
    assert np.abs(found["state"]).max() > 0  # it remembers something


def test_the_shortcut_note(summary, readme):
    turn = np.mean(json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))["turns"]["imu"]["per_person"])
    row = _line(readme, "did the tasks in the same order")
    assert f"in {100 * turn:.0f}% of cases" in row and f"about {75 * turn:.0f}%" in row
    lean, low, high = summary["clock"]["turns"]["all"]
    assert low < 0.5 and f"{100 * lean:.1f}% of the time ({100 * low:.1f} to {100 * high:.1f})" in row
    assert f"{100 * summary['clock']['movements']['all'][0]:.1f}% for real movements" in row
