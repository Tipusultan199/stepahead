"""The check for networks that use the clock must catch one that does and leave alone one that does not."""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from stepahead import clock, report


def test_lean_by_hand():
    block = np.array([0, 0, 1, 1, 2, 2])
    assert clock.lean(np.eye(3)[block], block) == 1
    assert clock.lean(-np.eye(3)[block], block) == 0
    assert clock.lean(np.zeros((6, 3)), block) == 0.5  # no opinion
    one_wrong = np.array([[3.0, 0], [1, 0], [2, 1], [0, 2]])  # of the four pairs, block 0 wins three; block 1 wins all
    assert clock.lean(one_wrong, np.array([0, 0, 1, 1])) == pytest.approx((3 / 4 + 1) / 2)
    assert np.isnan(clock.lean(np.zeros((3, 3)), np.zeros(3, int)))


def test_step_up_and_step_down_share_a_block():
    score = np.exp(clock.block_scores(np.log([[0.1, 0.2, 0.3, 0.4]])))
    assert score[0].tolist() == pytest.approx([0.1, 0.2, 0.7])


def _turns(tmp_path, monkeypatch, network):
    """Six turns whose first shin signal is the number of their block, and 9 everywhere else."""
    start, block = np.arange(6) * 1000 + 500, np.array([0, 0, 1, 1, 2, 2])
    wear = np.full((700, 8, 12), 9.0, dtype=np.float32)
    for s, b in zip(start // 10, block, strict=True):
        wear[s : s + 50, 4] = b
    (tmp_path / "raw/shin_imu").mkdir(parents=True)
    for f in ("f00_s0", "f01_s0"):
        (tmp_path / f"raw/shin_imu/{f}.pt").touch()
    network.modules_used = (0, 4)
    seen = {"f00_s0": ["a"], "f01_s0": ["someone else"]}  # the second network knows person a from training: never used here
    monkeypatch.setattr(clock, "load_model", lambda f: (network, seen[f.stem]) if f.stem == "f00_s0" else (None, seen[f.stem]))
    monkeypatch.setattr(clock, "load_person", lambda f: {"wear": wear, "ev_turn_start": start, "ev_turn_block": block})
    return clock.on_turns(SimpleNamespace(run=tmp_path, people=[0], subjects=["a"]), tmp_path, 500)


def test_a_network_that_reads_the_clock_is_caught(tmp_path, monkeypatch):
    def cheat(x):
        return torch.nn.functional.one_hot(x[:, 1, 0].long(), 4).float().transpose(1, 2)[:, :, 1::2]

    assert _turns(tmp_path, monkeypatch, cheat).tolist() == [1.0]


def test_a_network_that_ignores_the_clock_is_not(tmp_path, monkeypatch):
    def honest(x):
        return torch.ones(len(x), 4, x.shape[-1] // 2)

    assert _turns(tmp_path, monkeypatch, honest).tolist() == [0.5]


def _answers(guess, label):
    x = np.zeros((len(guess), 62, 4))
    x[np.arange(len(guess)), 24, guess] = 1  # output 24 is the one at 500 ms
    d = {"x": x, "label": np.array(label), "person": np.zeros(len(guess), int), "event": np.arange(len(guess))}
    return SimpleNamespace(people=[0], by_seed=lambda name: {0: d})


def test_mix_ups_that_follow_the_clock():
    label = [1] * 4 + [2] * 4
    assert clock.mix_ups(_answers([1, 1, 2, 2, 1, 1, 2, 2], label), 500).tolist() == [1.0]  # last obstacles, first step ups
    assert clock.mix_ups(_answers([2, 2, 1, 1, 2, 2, 1, 1], label), 500).tolist() == [-1.0]
    assert clock.mix_ups(_answers([1, 2, 2, 1, 2, 1, 1, 2], label), 500).tolist() == [0.0]
    assert clock.on_movements(_answers(label, label), 500).tolist() == [1.0]


def test_the_report_says_what_was_found():
    def found(turns, mixed):
        return report.clock_verdict({"turns": {"all": [turns, turns - 0.02, turns + 0.02]}, "mix_ups": {"all": [mixed, mixed - 0.01, mixed + 0.01]}})

    assert "no clear sign" in found(0.51, 0.005) and "no clear sign" in found(0.45, -0.05)
    assert "turns" in found(0.6, 0.0) and "mix-ups" not in found(0.6, 0.0)
    assert "mix-ups" in found(0.5, 0.05) and "turns" in found(0.6, 0.05)
    s = {"movement": {"shin_imu": {"500": {"all": [0.9, 0.8, 1.0]}}}}
    hidden, visible = ({"turns": {"imu": {"per_person": [v, v + 0.01] * 20}}} for v in (0.32, 0.40))
    assert report.clock_note(s, hidden) == [] and "about 30%" in report.clock_note(s, visible)[0]


def test_axis_labels_do_not_hide_a_rounding():
    _, ax = plt.subplots()
    report._percent(ax)
    assert [ax.yaxis.get_major_formatter()(v) for v in (0.025, 0.07, 1.0)] == ["2.5%", "7%", "100%"]
    plt.close()
