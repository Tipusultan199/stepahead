"""Statistics and the scoring of continuous recordings, on cases with known answers."""

import numpy as np
import pytest

from stepahead.audit import balanced_accuracy
from stepahead.evaluate import boot, holm, paired
from stepahead.stream import activations, movement_loss, output_labels, score_stream


def test_balanced_accuracy():
    label = np.array([0] * 90 + [1] * 10)
    assert balanced_accuracy(label, np.zeros(100, int)) == 0.5  # always saying "walk" is worth nothing
    assert balanced_accuracy(label, label) == 1


def test_holm_by_hand():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_bootstrap_interval_contains_the_mean_and_is_repeatable():
    x = np.random.default_rng(0).normal(0.8, 0.1, 58)
    mean, low, high = boot(x)
    assert low < mean < high and mean == pytest.approx(x.mean())
    assert high - low == pytest.approx(2 * 1.96 * x.std() / np.sqrt(58), rel=0.1)
    assert boot(x) == [mean, low, high]


def test_paired_difference():
    a = np.linspace(0.5, 0.9, 20)
    d = paired(a + 0.05, a)
    assert d["difference"][0] == pytest.approx(0.05) and d["better"] == 20 and d["p"] < 0.001
    assert paired(a, a)["p"] == 1.0
    a[3] = np.nan  # a person without a value is left out of the pair, not counted as a loss
    assert paired(a + 0.05, np.linspace(0.5, 0.9, 20))["n"] == 19


def _raw(rows, turns=(), rest=()):
    rows = np.array(rows, dtype=np.int64).reshape(-1, 3)
    turns = np.array(turns, dtype=np.int64).reshape(-1, 2)
    return {"start": rows[:, 0], "end": rows[:, 1], "label": rows[:, 2], "turn_start": turns[:, 0], "turn_end": turns[:, 1],
            "rest": np.array(rest, dtype=np.int64).reshape(-1, 2)}


def test_labels_of_a_continuous_recording():
    y = output_labels(_raw([(1000, 1600, 0), (3000, 3900, 1)], turns=[(2000, 2500)], rest=[(0, 500)]), 250)
    assert y[:25].tolist() == [0] * 25  # rest
    assert y[25:50].tolist() == [-1] * 25  # nothing marked
    assert set(y[50:80]) == {1} and set(y[100:125]) == {0} and set(y[150:195]) == {2} and set(y[195:]) == {-1}


def test_unmarked_time_allows_walking_but_no_obstacle():
    torch = pytest.importorskip("torch")
    unmarked = torch.full((1, 1), -1)

    def loss(c):
        return float(movement_loss(torch.nn.functional.one_hot(torch.tensor([[c]]), 5).float().transpose(1, 2) * 20, unmarked, 0.0))

    assert loss(0) < 1e-3 and loss(1) < 1e-3 and loss(2) > 5


def _probabilities(n, *spans):
    p = np.tile([0.96, 0.01, 0.01, 0.01, 0.01], (n, 1))
    for a, b, c in spans:
        p[a:b] = 0.01
        p[a:b, c] = 0.96
    return p


def test_perfect_and_imperfect_detection():
    raw = _raw([(2000, 2800, 1), (5000, 5800, 2), (8000, 8800, 3)])
    good = score_stream(_probabilities(500, (102, 140, 2), (252, 290, 3), (402, 440, 4)), raw, 0.8)
    assert good["detected"] == 1 and good["wrong"] == 0 and good["false_per_min"] == 0
    assert good["delay_ms"] == 100  # sure from output 102 on, averaged over three outputs: decided at output 104 = 2,100 ms
    bad = score_stream(_probabilities(500, (102, 140, 3), (30, 60, 2)), raw, 0.8)
    assert bad["detected"] == 0 and bad["wrong"] == pytest.approx(1 / 3)
    assert bad["false_per_min"] == pytest.approx(2 / (500 * 0.02 / 60))


def test_when_a_decision_starts_and_ends():
    p = _probabilities(100, (20, 40, 2), (40, 60, 3))
    # by hand, with the average over three outputs: sure (>= 0.8) at 22, below half of that at 41; the next one likewise
    assert activations(p, 0.8) == [(2, 22, 41), (3, 42, 61)]
    assert activations(p[:, [0, 1, 2, 4, 3]], 0.8) == [(2, 22, 41), (4, 42, 61)]
    assert activations(_probabilities(50), 0.8) == []
