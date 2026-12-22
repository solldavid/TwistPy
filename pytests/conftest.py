# Copyright (C) 2022 The TwistPy Developers
"""Fixtures that are shared by all tests."""

from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
from obspy.core import Trace, UTCDateTime

from twistpy.polarization import SupportVectorMachine, machinelearning

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

mpl.use("Agg")

START = UTCDateTime(2020, 1, 1)
DELTA = 0.5


@pytest.fixture(autouse=True)
def _clean_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Write files to a temporary directory and close all figures."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plt, "show", lambda: None)
    yield
    plt.close("all")


@pytest.fixture
def traces() -> list[Trace]:
    """Six components (traN, traE, traZ, rotN, rotE, rotZ) of noise."""
    rng = np.random.default_rng(0)
    return [
        Trace(rng.normal(size=40), {"delta": DELTA, "starttime": START})
        for _ in range(6)
    ]


@pytest.fixture(scope="session")
def _model_directory(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Keep trained models out of the package directory."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            machinelearning,
            "MODEL_DIRECTORY",
            tmp_path_factory.mktemp("models"),
        )
        yield


@pytest.fixture(scope="session")
def svm(_model_directory: None) -> SupportVectorMachine:
    """Train a small wave type classifier."""
    model = SupportVectorMachine(name="test")
    model.train(N=100, plot_confusion_matrix=False)
    return model
