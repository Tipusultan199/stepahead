"""Shared test data: a small made-up dataset, prepared once per test session."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # also works without installing the package

PEOPLE = ("sub-hc01", "sub-hc02", "sub-hc03", "sub-st02", "sub-st03")  # sub-hc01 belongs to the development set


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    from stepahead.synth import make_dataset

    return make_dataset(tmp_path_factory.mktemp("bids"), PEOPLE)


@pytest.fixture(scope="session")
def cache(dataset, tmp_path_factory):
    from stepahead.prepare import prepare_all

    where = tmp_path_factory.mktemp("cache")
    prepare_all(str(dataset), str(where), "simple", workers=min(4, len(PEOPLE)))
    return where


@pytest.fixture(scope="session")
def store(cache):
    from stepahead.data import Store

    return Store(cache)
