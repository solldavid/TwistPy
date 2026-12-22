# Copyright (C) 2022 The TwistPy Developers
r"""
Multicomponent Beamforming: 3-C, 6-C and hybrid arrays
======================================================
In this tutorial, you will learn how to use all components of an array for
beamforming. In the beamforming tutorial
(:ref:`sphx_glr_examples_beamforming.py`), we only used the time delays between
the stations. If the stations record several components, the polarization of
the waves provides additional information. This allows us to distinguish
between different wave types, even if they arrive at the same time.

The stations do not need to have the same components. Here, we use a hybrid
array of three 3-C stations and a single 6-C station, which additionally
records rotations.
"""

import matplotlib.pyplot as plt
import numpy as np
from obspy.core import Stream, Trace, UTCDateTime

from twistpy.array_processing import MultiComponentBeamformingArray
from twistpy.polarization import PolarizationModel6C

rng = np.random.default_rng(1)

# sphinx_gallery_thumbnail_number = 2

###############################################################################
# We start by defining the station coordinates as North, East, Up (in meters).
# The first station is the 6-C station:

coordinates = np.array(
    [
        [0.0, 0.0, 0.0],
        [30.0, 0.0, 0.0],
        [-15.0, 26.0, 0.0],
        [-15.0, -26.0, 0.0],
    ]
)
channels_3c = ["HHN", "HHE", "HHZ"]
channels_6c = [*channels_3c, "HJN", "HJE", "HJZ"]
channels = [channels_6c, channels_3c, channels_3c, channels_3c]

###############################################################################
# Now we generate synthetic data. A Rayleigh wave and a Love wave with a
# similar propagation direction arrive at the same time. The translational
# components are ground accelerations that are divided by a scaling velocity,
# and the rotational components are rotation rates (see :ref:`conventions`).
# The first 20 seconds only contain noise.
#
# Note that we use the same polarization models to generate the data and to
# analyze it. The results are therefore better than the ones that can be
# expected for real data.

scaling_velocity = 800.0  # Scaling velocity (m/s)
dt = 0.02  # Sampling interval (s)
t = np.arange(0, 60, dt)  # Time axis
onset = 20.0  # Arrival time of the waves (s)


def generate_wave(
    model: PolarizationModel6C, azimuth: float, velocity: float
) -> np.ndarray:
    """Generate a surface wave of shape (stations, components, samples)."""
    source_signal = np.where(t > onset, rng.normal(size=t.size), 0.0)
    frequency = np.fft.rfftfreq(t.size, dt)
    direction = np.array(
        [np.cos(np.radians(azimuth)), np.sin(np.radians(azimuth)), 0.0]
    )
    delays = coordinates @ direction / velocity
    spectrum = np.fft.rfft(source_signal) * np.exp(
        -2j * np.pi * frequency * delays[:, np.newaxis, np.newaxis]
    )
    # The models are defined with the opposite sign of the phase
    polarization = model.polarization.conj().reshape(1, 6, 1)
    return np.fft.irfft(polarization * spectrum, t.size)


rayleigh_wave = PolarizationModel6C(
    "R", vr=600.0, phi=60.0, xi=-35.0, scaling_velocity=scaling_velocity
)
love_wave = PolarizationModel6C(
    "L", vl=700.0, phi=100.0, scaling_velocity=scaling_velocity
)
data = generate_wave(rayleigh_wave, azimuth=60.0, velocity=600.0)
data += generate_wave(love_wave, azimuth=100.0, velocity=700.0)

###############################################################################
# We add some noise. In practice, the noise level of rotational sensors is
# often higher than the one of seismometers:

data[:, :3] += rng.normal(scale=0.1, size=data[:, :3].shape)
data[:, 3:] += rng.normal(scale=0.3, size=data[:, 3:].shape)

###############################################################################
# The data is provided as one ObsPy Stream for each station. TwistPy detects
# the components from the channel codes, where the code J stands for a
# rotational sensor. For other codes, use the argument 'components' of
# add_data():

start_time = UTCDateTime(2022, 2, 1)
streams = [
    Stream(
        [
            Trace(
                data[station, channels_6c.index(channel)],
                {"channel": channel, "delta": dt, "starttime": start_time},
            )
            for channel in station_channels
        ]
    )
    for station, station_channels in enumerate(channels)
]

array = MultiComponentBeamformingArray(
    name="Hybrid array",
    coordinates=coordinates,
    scaling_velocity=scaling_velocity,
)
array.add_data(streams)

# Plot the data of the 6-C station
fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
for i, trace in enumerate(streams[0]):
    ax.plot(t, trace.data / np.abs(trace.data).max() - 2 * i, "k", lw=0.5)
ax.set_yticks(-2 * np.arange(6), channels_6c)
ax.set_xlabel("Time (s)")
ax.set_title("6-C station")

###############################################################################
# Next, we specify the search space for each wave type of interest. Parameters
# are searched within a range (min_value, max_value, increment), or they can be
# specified as a single value if they are known. For Rayleigh waves, we
# additionally search for the ellipticity angle:

velocity = (300, 1200, 20)
azimuth = (0, 360, 3)

array.set_search_space("L", velocity=velocity, azimuth=azimuth)
array.set_search_space(
    "R", velocity=velocity, azimuth=azimuth, ellipticity=(-85, 85, 5)
)

###############################################################################
# Now we can run the beamforming. The number of sources includes all wave
# types. We also specify a time window that only contains noise. TwistPy uses
# it to assign a smaller weight to noisy channels, which is important if
# translations and rotations are combined:

beams = array.beamforming(
    method="MUSIC",
    event_time=start_time + onset + 5,
    frequency_band=(4.5, 5.5),
    window=100,
    number_of_sources=2,
    noise_window=(start_time + 1, start_time + 19),
)

###############################################################################
# The result contains the beam power for each wave type. We can directly get
# the wave parameters with the largest beam power, which agree with the ones
# that we used to generate the data:

for wave_type, beam in beams.items():
    print(wave_type, beam.best())

###############################################################################
# To visualize the beam power as a function of the azimuth and the velocity, we
# use the maximum over all other parameters, i.e. the ellipticity angle:

fig, axes = plt.subplots(
    1, 2, figsize=(11, 5), subplot_kw={"polar": True}, layout="constrained"
)
truth = {"L": (100.0, 700.0), "R": (60.0, 600.0)}
titles = {"L": "Love waves", "R": "Rayleigh waves"}
for ax, (wave_type, beam) in zip(axes, beams.items(), strict=True):
    power = beam.maximum("velocity", "azimuth")
    image = ax.pcolormesh(
        np.radians(beam.axes["azimuth"]),
        beam.axes["velocity"],
        10 * np.log10(power / power.max()),
        vmin=-20,
        vmax=0,
        cmap="magma",
    )
    ax.plot(
        np.radians(truth[wave_type][0]),
        truth[wave_type][1],
        "o",
        markersize=14,
        markerfacecolor="none",
        markeredgecolor="cyan",
        label="True value",
    )
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, velocity[1])
    ax.grid(visible=False)
    ax.tick_params(axis="y", labelcolor="white")
    ax.set_title(titles[wave_type])
fig.colorbar(image, ax=axes, label="Beam power (dB)")
axes[0].legend(loc="lower left")
fig.suptitle("Propagation azimuth and phase velocity (m/s)")

plt.show()

###############################################################################
# Finally, a few practical hints:
#
# - All sensors need to have the same response, or it needs to be removed.
#   Otherwise, the relative amplitudes and phases of the components are wrong.
# - The amplitude of each station is normalized, such that different site
#   amplifications do not matter.
# - Arrays of only 3-C or only 6-C stations are used in exactly the same way.
