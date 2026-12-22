# Copyright (C) 2022 The TwistPy Developers
"""Tests of the S-transform."""

import numpy as np
import pytest
from scipy.signal.windows import tukey

from twistpy.utils import istransform, stransform

dt = 0.01  # Sampling interval (s)
tmin = 0  # Start time of the signal (s)
tmax = 1  # End time of the signal (s)

t = np.arange(tmin, tmax, dt)  # Time axis

frequency = 10  # Frequency of first sinusoid

u = np.sin(2 * np.pi * frequency * t)

taper = tukey(len(t))  # Taper the signal to avoid edge artifacts
u *= taper
u_stran_1, f1 = stransform(u, k=1)
u_stran_2, f2 = stransform(u, k=3)
u_stran_3, _ = stransform(u, dsfacf=2, k=1)
u_stran_4, _ = stransform(u, dsfacf=3, k=1)
u_istran_1 = istransform(u_stran_1, f1, k=1)
u_istran_2 = istransform(u_stran_2, f2, k=3)


def test_stransform() -> None:
    """The S-transform has the expected size."""
    assert f1[10] == f2[10]
    assert u_stran_1.dtype == np.complex128
    assert u_stran_1.shape[0] == u_stran_1.shape[1] / 2 + 1
    assert len(f1) == u_stran_1.shape[0]
    assert len(t) == u_stran_1.shape[1]


def test_downsampling() -> None:
    """Downsampling skips frequencies."""
    assert u_stran_3.shape[0] == np.floor(u_stran_1.shape[0] / 2) + 1
    assert u_stran_3[0, 10] == u_stran_1[0, 10]
    assert u_stran_3[1, 10] == u_stran_1[2, 10]
    assert u_stran_4[1, 10] == u_stran_1[3, 10]


def test_i_stransform() -> None:
    """The inverse transform recovers the signal."""
    assert np.allclose(u_istran_1, u_istran_2, atol=5e-2)
    assert np.allclose(u_istran_1, u, atol=5e-2)
    assert np.allclose(u_istran_2, u, atol=5e-2)


@pytest.mark.parametrize("npts", [40, 41])
def test_round_trip(npts: int) -> None:
    """The inverse transform keeps odd and even numbers of samples."""
    signal = np.sin(2 * np.pi * 0.2 * np.arange(npts)) * tukey(npts)
    result = istransform(*stransform(signal))
    assert result.shape == signal.shape
    assert np.corrcoef(result, signal)[0, 1] > 0.99
