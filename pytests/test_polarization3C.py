# Copyright (C) 2022 The TwistPy Developers
"""Tests of the three-component polarization analysis."""

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pytest
from obspy.core import Stream, Trace

from twistpy.polarization.time import TimeDomainAnalysis3C
from twistpy.polarization.timefrequency import TimeFrequencyAnalysis3C
from twistpy.utils import load_analysis

if TYPE_CHECKING:
    from pathlib import Path

TIME = {"window_length_seconds": 5.0, "overlap": 1.0}
FREQUENCY = {"number_of_periods": 1.0, "frequency_extent": 0.1}

rng = np.random.default_rng(1)

data = rng.random((20, 3))

N = Trace(data=data[:, 0], header={"starttime": 0, "delta": 1})
E = Trace(data=data[:, 1], header={"starttime": 0, "delta": 1})
Z = Trace(data=data[:, 2], header={"starttime": 0, "delta": 1})


def test_td3cpa() -> None:
    """Analyse, filter and plot data in the time domain."""
    window = {"window_length_seconds": 5.0, "overlap": 1.0}
    tda = TimeDomainAnalysis3C(N=N, E=E, Z=Z, window=window, verbose=False)
    tda.polarization_analysis()
    data_filtered = tda.filter(
        plot_filtered_attributes=True,
        dop=[0, 1],
        elli=[0.1, 0.5],
        inc1=[0, 85],
        inc2=[0, 85],
        azi1=[0, 170],
        azi2=[0, 170],
    )
    assert isinstance(data_filtered, Stream)
    assert tda.plot(show=False) is None
    assert tda.dop.shape == (15,)


def test_tfd3cpa() -> None:
    """Analyse, filter and plot data in the time-frequency domain."""
    window = {"number_of_periods": 1, "frequency_extent": 0.01}

    tfa = TimeFrequencyAnalysis3C(N=N, E=E, Z=Z, window=window, verbose=False)
    tfa.polarization_analysis()
    data_filtered = tfa.filter(
        plot_filtered_attributes=True,
        dop=[0, 1],
        elli=[0.1, 0.5],
        inc1=[0, 85],
        inc2=[0, 85],
        azi1=[0, 170],
        azi2=[0, 170],
    )
    assert isinstance(data_filtered, Stream)
    assert tfa.plot(show=False) is None
    assert tfa.dop.shape == (11, 20)


def test_dop_filter_has_upper_bound(traces: list[Trace]) -> None:
    """Both limits of the degree of polarization are applied."""
    analysis = TimeDomainAnalysis3C(*traces[:3], window=TIME, verbose=False)
    analysis.polarization_analysis()
    assert np.any(analysis.filter(dop=[0, 1])[0].data)
    assert not np.any(analysis.filter(dop=[0, 1e-9])[0].data)


def test_filter_integer_data(traces: list[Trace]) -> None:
    """Filtered integer data is not truncated."""
    integers = [
        Trace((50 * trace.data).astype(int), trace.stats)
        for trace in traces[:3]
    ]
    floats = [Trace(1.0 * trace.data, trace.stats) for trace in integers]
    filtered = [
        TimeDomainAnalysis3C(*data, window=TIME, verbose=False).filter(
            elli=[0, 0.9]
        )
        for data in (integers, floats)
    ]
    for trace, expected in zip(*filtered, strict=True):
        np.testing.assert_allclose(trace.data, expected.data)


@pytest.mark.parametrize("npts", [40, 41])
def test_frequency_range(npts: int) -> None:
    """The analysis can be restricted to a frequency range."""
    noise = np.random.default_rng(0).normal(size=(3, npts))
    traces = [Trace(data, {"delta": 0.5}) for data in noise]
    analysis = TimeFrequencyAnalysis3C(
        *traces, window=FREQUENCY, frange=(0.1, 0.5), verbose=False
    )
    analysis.polarization_analysis()
    spacing = 1 / (npts * 0.5)
    assert analysis.f_pol[0] == pytest.approx(0.1, abs=spacing / 2)
    assert 0.5 - 2 * spacing < analysis.f_pol[-1] <= 0.5
    assert analysis.dop.shape == (len(analysis.f_pol), len(analysis.t_pol))


def test_relative_time_range(traces: list[Trace]) -> None:
    """The time range is supported for a relative time axis."""
    start = traces[0].stats.starttime
    for timeaxis, trange in (
        ("rel", (5.0, 10.0)),
        ("utc", (start + 5, start + 10)),
    ):
        analysis = TimeFrequencyAnalysis3C(
            *traces[:3],
            window=FREQUENCY,
            timeaxis=timeaxis,
            trange=trange,
            verbose=False,
        )
        analysis.polarization_analysis()
        assert len(analysis.t_pol) == 10
        assert analysis.dop.shape[1] == 10
        with pytest.raises(ValueError, match="Filtering is only supported"):
            analysis.filter(elli=[0, 0.5])


def test_window_is_independent_of_time_axis(traces: list[Trace]) -> None:
    """The full length of the data is used at zero frequency."""
    windows = [
        TimeFrequencyAnalysis3C(
            *traces[:3], window=FREQUENCY, timeaxis=timeaxis, verbose=False
        ).window_t_samples
        for timeaxis in ("utc", "rel")
    ]
    np.testing.assert_array_equal(*windows)
    assert windows[0][0] == len(traces[0]) - 1


def test_plot_keeps_style(traces: list[Trace]) -> None:
    """Plotting does not change the global Matplotlib configuration."""
    before = dict(plt.rcParams)
    for analysis in (
        TimeDomainAnalysis3C(*traces[:3], window=TIME, verbose=False),
        TimeFrequencyAnalysis3C(*traces[:3], window=FREQUENCY, verbose=False),
    ):
        analysis.polarization_analysis()
        analysis.plot(show=False)
    assert dict(plt.rcParams) == before


def test_save(traces: list[Trace], tmp_path: Path) -> None:
    """An analysis can be written to the disk and loaded again."""
    analysis = TimeDomainAnalysis3C(*traces[:3], window=TIME, verbose=False)
    analysis.polarization_analysis()
    analysis.save(str(tmp_path / "analysis.pkl"))
    loaded = load_analysis(str(tmp_path / "analysis.pkl"))
    np.testing.assert_array_equal(loaded.dop, analysis.dop)
