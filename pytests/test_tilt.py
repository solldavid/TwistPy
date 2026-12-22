# Copyright (C) 2022 The TwistPy Developers
"""Tests of the tilt correction."""

import numpy as np
import pytest
from obspy.core import Stream, Trace, UTCDateTime

from twistpy.tilt.correction import remove_tilt, transfer_function
from twistpy.tilt.util import calc_residual_disp

G = 9.81


@pytest.fixture
def tilt() -> np.ndarray:
    """Random tilt signal, tapered to avoid wrap-around effects."""
    signal = np.random.default_rng(0).normal(size=1024)
    return 1e-3 * signal * np.hanning(signal.size)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("lag", [0, 15])
def test_empirical_transfer_function(
    tilt: np.ndarray, sign: int, lag: int
) -> None:
    """The method 'freq' removes lagged and antiparallel tilt noise."""
    response = sign * G * np.roll(tilt, lag)
    corrected = remove_tilt(
        response, tilt, 1.0, parallel=sign > 0, smooth=0.0, method="freq"
    )
    assert np.std(corrected) < 1e-10 * np.std(response)


@pytest.mark.parametrize("method", ["direct", "coh"])
@pytest.mark.parametrize("sign", [1, -1])
def test_theoretical_transfer_function(
    tilt: np.ndarray, sign: int, method: str
) -> None:
    """The theoretical correction takes the sign into account."""
    response = sign * G * tilt
    corrected = remove_tilt(
        response, tilt, 1.0, parallel=sign > 0, method=method, smooth=0.01
    )
    assert np.std(corrected) < 1e-3 * np.std(response)


@pytest.mark.parametrize("method", ["freq", "coh"])
def test_frequency_band(tilt: np.ndarray, method: str) -> None:
    """The correction is only applied within the frequency band."""
    response = G * tilt
    corrected = remove_tilt(
        response, tilt, 1.0, fmin=0.1, fmax=0.2, smooth=0.01, method=method
    )
    # The number of samples is a power of 2: no spectral leakage from padding
    ratio = np.abs(np.fft.rfft(corrected, 2048) / np.fft.rfft(response, 2048))
    freq = np.fft.rfftfreq(2048, 1.0)
    assert np.median(ratio[(freq > 0.11) & (freq < 0.19)]) < 0.2
    assert np.median(ratio[(freq < 0.09) | (freq > 0.21)]) > 0.8


@pytest.mark.parametrize("samples", [1, 2, 3, 10])
def test_coherence_of_identical_signals(
    tilt: np.ndarray, samples: int
) -> None:
    """The coherence is 1 for each length of the smoothing window."""
    coherence = transfer_function(2 * tilt, tilt, 1.0, samples / 2048)[-1]
    np.testing.assert_allclose(coherence, 1.0, atol=1e-6)


def test_different_sizes(tilt: np.ndarray) -> None:
    """Signals with a different number of samples are not supported."""
    with pytest.raises(ValueError, match="same number of samples"):
        remove_tilt(tilt, tilt[1:], 1.0)


def test_residual_displacement_keeps_start_time() -> None:
    """The input is not changed when computing the displacement."""
    start = UTCDateTime(2020, 1, 1)
    data = np.random.default_rng(0).normal(size=1000)
    stream = Stream([Trace(data.copy(), {"delta": 0.1, "starttime": start})])
    calc_residual_disp(stream, [10.0, 30.0], [20.0, 40.0], np.zeros(1000))
    assert stream[0].stats.starttime == start
    np.testing.assert_array_equal(stream[0].data, data)
