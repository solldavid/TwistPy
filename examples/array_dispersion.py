# Copyright (C) 2022 The TwistPy Developers
r"""
Dispersion analysis with 3-C, 6-C and hybrid arrays
===================================================
In this tutorial, you will learn how to extract the dispersion curves of Love
and Rayleigh waves from ambient noise that is recorded by a small array, and
how to quantify the uncertainty of the result.

The analysis of a single 6-C station is explained in another tutorial
(:ref:`sphx_glr_examples_dispersion.py`). With an array, the time delays
between the stations are used in addition to the polarization of the waves.
The stations can be 3-C stations, 6-C stations, or a combination of both. Here,
we use a hybrid array of a single 6-C station and five 3-C stations. The same
analysis is applied to field data in
:ref:`sphx_glr_examples_graefenberg_noise.py`.
"""

import matplotlib.pyplot as plt
import numpy as np
from obspy.core import Stream, Trace

from twistpy.array_dispersion import ArrayDispersionAnalysis
from twistpy.array_processing import MultiComponentBeamformingArray
from twistpy.polarization import PolarizationModel6C

rng = np.random.default_rng(1)

###############################################################################
# We generate synthetic data, such that we can compare the result with the true
# dispersion curves. The velocities of both waves decrease with frequency, and
# the ellipticity angle of the Rayleigh wave changes as well:


def love_velocity(f: np.ndarray) -> np.ndarray:
    """Phase velocity of the Love wave in m/s."""
    return 350 + 650 * np.exp(-f / 5)


def rayleigh_velocity(f: np.ndarray) -> np.ndarray:
    """Phase velocity of the Rayleigh wave in m/s."""
    return 300 + 500 * np.exp(-f / 5)


def ellipticity(f: np.ndarray) -> np.ndarray:
    """Ellipticity angle of the Rayleigh wave in degrees."""
    return -20 - 3 * f


###############################################################################
# The 6-C station is located at the center of the array and is surrounded by
# the 3-C stations at a distance of 25 m. The coordinates are specified as
# North, East, Up:

angles = np.radians(np.arange(0, 360, 72))
ring = 25 * np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=1)
coordinates = np.vstack([np.zeros((1, 3)), ring])
channels_3c = ["HHN", "HHE", "HHZ"]
channels_6c = [*channels_3c, "HJN", "HJE", "HJZ"]
channels = [channels_6c] + 5 * [channels_3c]

###############################################################################
# The ambient noise consists of many Love and Rayleigh waves with a duration of
# 20 s, which arrive from random directions, at random times, and with random
# amplitudes. Several waves therefore often arrive at the same time. The
# translational components are divided by a scaling velocity (see
# :ref:`conventions`):

scaling_velocity = 500.0  # Scaling velocity (m/s)
dt = 0.02  # Sampling interval (s)
npts = int(600 / dt)  # Number of samples
length = int(20 / dt)  # Duration of each wave in samples
padded = 4 * length
frequency = np.fft.rfftfreq(padded, dt)
frequency[0] = frequency[1]

data = np.zeros((len(coordinates), 6, npts))
for _ in range(120):
    azimuth = rng.uniform(0, 360)
    direction = [np.cos(np.radians(azimuth)), np.sin(np.radians(azimuth)), 0.0]
    if rng.random() < 0.5:
        velocity = love_velocity(frequency)
        model = PolarizationModel6C(
            "L", vl=velocity, phi=azimuth, scaling_velocity=scaling_velocity
        )
    else:
        velocity = rayleigh_velocity(frequency)
        model = PolarizationModel6C(
            "R",
            vr=velocity,
            phi=azimuth,
            xi=ellipticity(frequency),
            scaling_velocity=scaling_velocity,
        )
    signal = np.zeros(padded)
    signal[length : 2 * length] = np.hanning(length) * rng.normal(size=length)
    signal *= rng.lognormal(sigma=0.7)
    delays = (coordinates @ direction)[:, np.newaxis] / velocity
    # The models are defined with the opposite sign of the phase
    spectrum = (
        np.fft.rfft(signal)
        * model.polarization.conj()
        * np.exp(-2j * np.pi * frequency * delays)[:, np.newaxis]
    )
    start = rng.integers(0, npts - padded)
    data[:, :, start : start + padded] += np.fft.irfft(spectrum, padded)

data += 0.2 * data.std() * rng.normal(size=data.shape)

###############################################################################
# The data is added to the array as one ObsPy Stream for each station:

streams = [
    Stream(
        [
            Trace(station[i], {"channel": channel, "delta": dt})
            for i, channel in enumerate(station_channels)
        ]
    )
    for station, station_channels in zip(data, channels, strict=True)
]
array = MultiComponentBeamformingArray(
    name="Hybrid array",
    coordinates=coordinates,
    scaling_velocity=scaling_velocity,
)
array.add_data(streams)

###############################################################################
# Now we can run the analysis. In each time window and frequency band, it finds
# the Love or Rayleigh wave that explains the largest fraction of the recorded
# power. In contrast to the analysis of a single 6-C station, no machine
# learning model is needed to distinguish between the wave types. The time
# windows extend over 10 periods and overlap by 50%:

analysis = ArrayDispersionAnalysis(
    array,
    velocity=(150, 1500, 25),
    azimuth=(0, 360, 5),
    fmin=2.0,
    fmax=12.0,
    octaves=0.5,
    window={"number_of_periods": 10, "overlap": 0.5},
)

###############################################################################
# The plot shows the distribution of the estimates, their median with its 95%
# confidence interval (error bars), and the spread of the estimates between the
# time windows (dotted lines). The green lines mark the range of wavelengths
# that can be resolved by the time delays between the stations. We only use
# time windows in which a single wave explains more than half of the recorded
# power:

analysis.plot(velocity_range=(0, 1500), dop_min=0.5)

###############################################################################
# We can access the numbers with the statistics() method and compare them with
# the true dispersion curves:

fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
f = np.linspace(analysis.f[-1], analysis.f[0], 100)
for ax, (name, title, truth) in zip(
    axes,
    (
        ("c_l", "Love wave velocity (m/s)", love_velocity),
        ("c_r", "Rayleigh wave velocity (m/s)", rayleigh_velocity),
        ("xi", "Ellipticity angle (degrees)", ellipticity),
    ),
    strict=True,
):
    statistics = analysis.statistics(name, dop_min=0.5, confidence=0.95)
    ax.fill_between(
        statistics.f,
        statistics.spread_lower,
        statistics.spread_upper,
        color="tab:blue",
        alpha=0.2,
        label="Spread (16-84%)",
    )
    ax.errorbar(
        statistics.f,
        statistics.median,
        yerr=[
            statistics.median - statistics.ci_lower,
            statistics.ci_upper - statistics.median,
        ],
        fmt="o",
        capsize=3,
        label="Median (95% confidence)",
    )
    ax.plot(f, truth(f), "k--", label="True value")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_title(title)
axes[0].legend()

###############################################################################
# Both measures of uncertainty have a different meaning. The spread describes
# how much the estimates vary between time windows. The confidence interval
# describes how well the median is known, and becomes smaller for longer
# recordings.
#
# The confidence interval only includes random errors. At the lowest
# frequencies, the wavelengths are much longer than the array. Waves that
# arrive at the same time cannot be separated, and the velocities are slightly
# overestimated. This systematic error is not included in the confidence
# interval, so always check if the wavelengths can be resolved.
#
# The directions of the waves can be plotted as well. Here, the waves arrive
# from random directions, which leads to a low concentration:

analysis.plot_baz(freq=6.0)
