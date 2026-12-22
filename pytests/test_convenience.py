# Copyright (C) 2022 The TwistPy Developers
"""Tests of the synthetic seismograms."""

import numpy as np
import pytest

from twistpy.array_processing import BeamformingArray
from twistpy.convenience import (
    generate_multicomponent_synthetics,
    generate_synthetics,
    ricker,
)

COORDINATES = np.array([[60.0, 0.0, 0.0], [0.0, 120.0, 0.0]])


@pytest.mark.parametrize("npts", [400, 401])
def test_travel_times(npts: int) -> None:
    """The synthetics are delayed Ricker wavelets of the full length."""
    dt, frequency, velocity = 2.5e-4, 100.0, 6000.0
    t = np.arange(npts) * dt
    data = generate_synthetics(
        np.zeros(3),
        BeamformingArray(coordinates=COORDINATES),
        t,
        velocity,
        frequency,
    )
    assert data.shape == (2, npts)
    for trace, travel_time in zip(data, (0.01, 0.02), strict=True):
        argument = (np.pi * frequency * (t - travel_time)) ** 2
        expected = (1 - 2 * argument) * np.exp(-argument)
        np.testing.assert_allclose(trace, expected, atol=1e-6)


@pytest.mark.parametrize("npts", [400, 401])
def test_polarization_of_synthetics(npts: int) -> None:
    """P-waves are polarized along the propagation direction."""
    x, y, z = generate_multicomponent_synthetics(
        np.zeros(3), COORDINATES, np.arange(npts) * 2.5e-4, wave_type="P"
    )
    assert x.shape == (2, npts)
    assert np.abs(x[0]).max() == pytest.approx(1.0, abs=0.01)
    np.testing.assert_allclose([x[1], y[0]], 0.0, atol=1e-12)
    np.testing.assert_allclose(z, 0.0, atol=1e-12)


def test_ricker_is_symmetric() -> None:
    """The wavelet is symmetric around its center."""
    wavelet, t, center = ricker(np.arange(10) * 0.01)
    assert t[center] == 0
    np.testing.assert_allclose(wavelet, wavelet[::-1])
