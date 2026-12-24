"""The claims the study rests on: nothing from the future, and nothing from the people it is tested on."""

import numpy as np
import torch

from stepahead.constants import DEV_SUBJECTS, FS_RAW
from stepahead.data import POST, frame_of, make_folds
from stepahead.experiment import Config, Unit
from stepahead.model import StepNet
from stepahead.signals import band_sos, causal_filter, causal_log_power, to_frames
from stepahead.train import Recipe

TINY = Recipe(steps=2, batch=16, width=8)


def test_preparation_never_uses_later_samples():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 4000))
    y = x.copy()
    y[:, 2005:] += 100  # changes only samples from 2005 on: frame 200 (samples 2000 to 2009) is the first that may differ
    for f in (lambda v: to_frames(causal_filter(v, band_sos(None, 30.0, FS_RAW)), 10),
              lambda v: causal_log_power(causal_filter(v, band_sos(20.0, 60.0, FS_RAW)), 10, 50)):
        a, b = f(x), f(y)
        assert np.array_equal(a[:, :200], b[:, :200])
        assert not np.allclose(a[:, 200:], b[:, 200:])


def test_network_never_uses_later_frames():
    net = StepNet((0, 4), ("imu", "emg", "eeg"), width=8).eval()
    x, z = torch.randn(2, 2, 12, POST), torch.randn(2, 59, POST)
    x2, z2 = x.clone(), z.clone()
    x2[..., 60:] += 5
    z2[..., 60:] += 5
    a, b = net(x, z), net(x2, z2)
    assert torch.equal(a[..., :30], b[..., :30])  # output 29 has seen frames 0 to 59
    assert not torch.allclose(a[..., 30], b[..., 30])


def test_reported_time_is_when_the_decision_exists():
    assert frame_of(20) == 0  # the first output needs frames 0 and 1, complete 20 ms after foot lift
    assert frame_of(500) == 24
    assert frame_of(259) == frame_of(240) == 11
    assert frame_of(1240) == POST // 2 - 1


def _everyone():
    return [f"sub-hc{i:02d}" for i in range(1, 31)] + [f"sub-st{i:02d}" for i in range(1, 41)]


def test_each_person_is_tested_once_and_never_trained_on():
    people = _everyone()
    f = make_folds(people, 10)
    tested = np.concatenate(f.test)
    assert len(tested) == len(set(tested)) == 58
    dev = {i for i, s in enumerate(people) if s in DEV_SUBJECTS}
    assert not dev & set(tested)  # people used while designing the method are never scored
    for train, test in zip(f.train, f.test, strict=True):
        assert not set(train) & set(test)
        assert dev <= set(train) and len(train) + len(test) == 70
        assert 3 <= sum(people[i].startswith("sub-st") for i in test) <= 4


def test_dev_runs_touch_only_development_people():
    people = _everyone()
    f = make_folds(people, 4, evaluate="dev")
    used = {people[i] for i in np.concatenate(f.train + f.test)}
    assert used == set(DEV_SUBJECTS)


def test_teacher_never_saw_the_person_it_labels(store, tmp_path, monkeypatch):
    unit = Unit(store, Config(folds=2, inner_folds=2, recipe=TINY), 0, 0, tmp_path)
    fitted = []
    original = Unit._fit
    monkeypatch.setattr(Unit, "_fit", lambda self, v, people, seed, **k: fitted.append(set(people)) or original(self, v, people, seed, **k))
    labeled = []
    predict = Unit._predict
    monkeypatch.setattr(Unit, "_predict", lambda self, v, net, events, seed, **k: labeled.append(set(store.person[events])) or predict(self, v, net, events, seed, **k))
    table = unit.soft_labels("all_imu_emg")
    assert set().union(*labeled) == set(unit.train_people)
    for trained, answered in zip(fitted, labeled, strict=True):
        assert not trained & answered  # out of fold
        assert not (trained | answered) & set(unit.test_people)  # and never a test person
    mine = store.events_of(unit.train_people)
    assert torch.allclose(table[mine].sum(-1), torch.ones(len(mine), POST // 2), atol=1e-3)
    assert table[store.events_of(unit.test_people)].abs().sum() == 0


def test_first_walking_pass_is_never_scored(store):
    everyone = np.arange(len(store.subjects))
    assert not store.calibration[store.events_of(everyone, scored_only=True)].any()
    assert store.calibration.sum() == 6 * len(store.subjects)
