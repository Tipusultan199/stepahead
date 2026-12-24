"""Pieces of the training code whose mistakes would be silent."""

import numpy as np
import pytest
import torch

from stepahead.constants import MIRROR_ORDER
from stepahead.data import POST, mirror_modules, smoothed_activity
from stepahead.model import StepNet, count_parameters
from stepahead.train import (
    Recipe,
    augment,
    class_balanced_batches,
    fit,
    muscle_loss,
    predict,
    shuffle_within_person,
    smooth_activity,
)

QUIET = Recipe(rotate_deg=0, gain=0, emg_shift=0, noise=0)


def test_mirroring_twice_changes_nothing():
    modules, gen = tuple(range(8)), torch.Generator().manual_seed(0)
    x, yes = torch.randn(4, 8, 12, 30), torch.ones(4, dtype=torch.bool)
    once = augment(x, modules, QUIET, gen, yes)
    assert torch.allclose(once, x[:, list(MIRROR_ORDER)])
    assert torch.allclose(augment(once, modules, QUIET, gen, yes), x)
    assert mirror_modules((0, 4)) == [1, 0]
    assert mirror_modules((0,)) == [0]  # one leg only: nothing to swap with


def test_small_rotation_keeps_the_length_of_vectors():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(16, 2, 12, 20)
    y = augment(x, (0, 4), Recipe(rotate_deg=20, gain=0, emg_shift=0, noise=0), gen, torch.zeros(16, dtype=torch.bool))
    assert torch.allclose(x[:, :, :3].norm(dim=2), y[:, :, :3].norm(dim=2), atol=1e-4)
    assert not torch.allclose(x[:, :, :3], y[:, :, :3])


def test_a_missing_sensor_has_no_influence():
    net = StepNet((0, 4), ("imu",), width=8).eval()
    x, on = torch.randn(3, 2, 12, POST), torch.tensor([[1, 0]] * 3)
    y = x.clone()
    y[:, 1] = 1000 * torch.randn_like(y[:, 1])
    assert torch.allclose(net(x, None, on), net(y, None, on))


def test_motion_only_network_ignores_the_muscle_signals():
    net = StepNet((0, 4), ("imu",), width=8).eval()
    x = torch.randn(3, 2, 12, POST)
    y = x.clone()
    y[:, :, 8:] += 7
    assert torch.equal(net(x), net(y))


def test_batches_hold_every_class_equally():
    labels = np.array([0] * 50 + [1] * 5 + [2] * 3 + [3] * 20)
    for rows in class_balanced_batches(labels, np.arange(len(labels)), 32, 5, seed=1):
        assert np.bincount(labels[rows]).tolist() == [8, 8, 8, 8]


def test_shuffled_eeg_stays_within_the_person(store):
    events = np.flatnonzero(np.isin(store.person, (1, 2)))
    other = shuffle_within_person(store, events, 0)
    assert np.array_equal(store.person[other], store.person)
    assert sorted(other[events]) == sorted(events) and not np.array_equal(other[events], events)
    outside = np.setdiff1d(np.arange(len(store.label)), events)
    assert np.array_equal(other[outside], outside)


def test_broken_electrodes_do_not_count():
    guess, goal = torch.zeros(2, 8, 10), torch.zeros(2, 8, 10)
    goal[:, 1] = 100
    usable, flip = torch.ones(2, 8, dtype=torch.bool), torch.tensor([False, True])
    assert muscle_loss(guess, goal, usable, flip) > 1
    usable[:, 1] = False
    assert muscle_loss(guess, goal, usable, flip) == 0


def test_two_ways_to_smooth_muscle_activity_agree(store):
    wear = store.wear[: store.lengths[0]].float()
    a = smoothed_activity(wear.numpy())
    b = smooth_activity(wear[: len(a) * 2].permute(1, 2, 0)[None])[0].T.numpy()
    assert np.allclose(a, b, atol=1e-4)


def test_network_size_is_what_the_readme_says():
    assert count_parameters(StepNet((0, 4), ("imu",))) == 100_228


def test_training_is_repeatable_and_learns(store):
    recipe = Recipe(steps=60, batch=64, width=12, dropout=0.0)
    train, test = store.events_of([0, 1, 3]), store.events_of([2, 4], scored_only=True)
    nets = [fit(store, train, (0, 4), ("imu",), recipe, seed=5) for _ in range(2)]
    a, b = (predict(n, store, test) for n in nets)
    assert torch.allclose(a, b, atol=1e-4)
    accuracy = (a[:, 40].argmax(-1).numpy() == store.label[test]).mean()
    assert accuracy > 0.8, accuracy  # the made-up movements are easy


@pytest.mark.parametrize("signals", [("emg",), ("eeg",), ("imu", "emg", "eeg")])
def test_every_kind_of_input_trains(store, signals):
    net = fit(store, store.events_of([0, 1]), tuple(range(8)), signals, Recipe(steps=2, batch=16, width=8), seed=0)
    assert torch.isfinite(predict(net, store, store.events_of([2]))).all()


def test_spatial_filters_find_the_electrode_that_differs():
    from stepahead.baselines import _full, spatial_filters

    rng, n = np.random.default_rng(0), 6
    label = np.repeat([0, 1, 2], 40)
    x = rng.normal(size=(120, n, 200))
    x[label == 1, 4] *= 3  # class 1 has more power at electrode 4
    cov = np.einsum("nct,ndt->ncd", x, x) / 200
    i, j = np.triu_indices(n)
    assert np.allclose(_full(cov[:, i, j]), cov)
    w = spatial_filters(cov, label)
    assert w.shape == (3, n) and np.abs(w[1]).argmax() == 4
