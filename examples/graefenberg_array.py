# Copyright (C) 2022 The TwistPy Developers
r"""
Multicomponent Beamforming: Surface and body waves at the Gräfenberg array
==========================================================================
In this tutorial, you will learn how to download the data of a real 3-C array
from web services with ObsPy and how to analyze it with TwistPy.

We use recordings of the 2018 Mw 7.9 Gulf of Alaska earthquake at the
Gräfenberg array in Germany, which consists of 13 broadband stations within an
area of about 50 x 100 km. The same earthquake is analyzed with a single 6-C
station in another tutorial
(:ref:`sphx_glr_examples_alaska_wave_parameter_estimation.py`). The method is
explained in :ref:`sphx_glr_examples_multicomponent_beamforming.py`.

The data is provided by the Federal Institute for Geosciences and Natural
Resources (BGR) as part of the German Regional Seismic Network
(https://doi.org/10.25928/mbx6-hr74).

.. note::
    You need an internet connection to run this tutorial.
"""

import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.signal.util import util_geo_km
from obspy.taup import TauPyModel

from twistpy.array_processing import MultiComponentBeamformingArray

# sphinx_gallery_thumbnail_number = 4

###############################################################################
# We start by downloading the station metadata and the waveforms from the
# European Integrated Data Archive (EIDA). The waves of interest have long
# periods, so we use the channels with a sampling rate of 1 Hz (LHN, LHE, and
# LHZ). The metadata includes the instrument response:

origin_time = UTCDateTime("2018-01-23T09:31:42")
event_latitude, event_longitude = 56.0, -149.2
event_depth = 14.0  # Depth in km
request = {
    "network": "GR",
    "station": "GRA*,GRB*,GRC*",
    "location": "*",
    "channel": "LH?",
    "starttime": origin_time,
    "endtime": origin_time + 4800,
}

client = Client("EIDA", timeout=60)
inventory = client.get_stations(**request, level="response")
data = client.get_waveforms(**request)

###############################################################################
# The instrument response is removed, such that all channels are in the same
# units. This is important, because we want to make use of the relative
# amplitudes and phases of the components:

data.detrend("linear")
data.taper(0.05)
data.remove_response(inventory, output="ACC", pre_filt=(0.005, 0.01, 0.2, 0.4))

###############################################################################
# The stations do not record at exactly the same times. The differences are
# smaller than a sample, but they would change the time delays between the
# stations. We therefore interpolate all traces to the same sampling times:

data.interpolate(
    sampling_rate=1.0,
    method="lanczos",
    a=20,
    starttime=origin_time + 10,
    npts=4700,
)

###############################################################################
# Now we collect the data of each station. Stations without a complete set of
# components are skipped. The coordinates need to be specified in meters as
# North, East, Up. The differences in elevation are very small compared to the
# wavelengths, so we neglect them:

streams = []
names = []
coordinates = []
longitude_0, latitude_0 = 11.6, 49.4  # Origin of the coordinate system
for station in inventory[0]:
    stream = data.select(station=station.code)
    if len(stream) != 3:
        print(f"Skipping station {station.code}")
        continue
    east, north = util_geo_km(
        longitude_0, latitude_0, station.longitude, station.latitude
    )
    streams.append(stream)
    names.append(station.code)
    coordinates.append([north * 1e3, east * 1e3, 0.0])
coordinates = np.array(coordinates)

###############################################################################
# For comparison, we compute the propagation azimuth that is expected if the
# waves travel along the great circle from the earthquake to the array:

distance, _, back_azimuth = gps2dist_azimuth(
    event_latitude, event_longitude, latitude_0, longitude_0
)
expected_azimuth = (back_azimuth + 180) % 360
print(f"Distance: {distance / 1e3:.0f} km")
print(f"Expected propagation azimuth: {expected_azimuth:.0f} degrees")

###############################################################################
# Plot the array and the expected propagation direction:

fig, ax = plt.subplots(layout="constrained")
ax.plot(coordinates[:, 1] / 1e3, coordinates[:, 0] / 1e3, "v", ms=10)
for name, (north, east, _) in zip(names, coordinates / 1e3, strict=True):
    ax.annotate(name, (east, north), (8, 0), textcoords="offset points")
direction = np.radians(expected_azimuth)
ax.quiver(
    -45, 35, np.sin(direction), np.cos(direction), scale=5, color="tab:red"
)
ax.set_aspect("equal")
ax.margins(0.15)
ax.set_xlabel("E (km)")
ax.set_ylabel("N (km)")
ax.set_title("Gräfenberg array (arrow: propagation direction)")

###############################################################################
# Plot the three components of the first station. The Love waves mainly arrive
# on the East component, since the waves propagate almost towards the South:

fig, axes = plt.subplots(
    3, 1, sharex=True, sharey=True, figsize=(10, 6), layout="constrained"
)
for ax, component in zip(axes, "NEZ", strict=True):
    trace = streams[0].select(component=component)[0].copy()
    trace.filter("bandpass", freqmin=0.02, freqmax=0.04, zerophase=True)
    ax.plot(trace.times(reftime=origin_time), trace.data * 1e6, "k", lw=0.8)
    ax.set_title(trace.id)
    ax.set_ylabel(r"Acc. ($\mu$m/s$^2$)")
axes[-1].set_xlim(1200, 3600)
axes[-1].set_xlabel("Time after the earthquake (s)")

###############################################################################
# Surface waves
# -------------
# We set up the array and define the search space for Love and Rayleigh waves.
# TwistPy obtains the components from the channel codes:

array = MultiComponentBeamformingArray(
    name="Gräfenberg", coordinates=coordinates
)
array.add_data(streams)

velocity = (2500, 6000, 50)
azimuth = (0, 360, 2)
array.set_search_space("L", velocity=velocity, azimuth=azimuth)
array.set_search_space(
    "R", velocity=velocity, azimuth=azimuth, ellipticity=(-90, 90, 5)
)

###############################################################################
# First, we would like to know when the different waves arrive. For this, we
# apply conventional beamforming in a sliding time window. Since the power of
# each station is normalized to 1, the beam power divided by the number of
# stations is the fraction of the recorded power that is explained by a single
# plane wave:

frequency_band = (0.02, 0.03)
window = 8  # Number of dominant periods
length = window / np.mean(frequency_band)  # Window length in seconds
times = np.arange(1300, 3000, 50)
explained = {"L": [], "R": []}
for time in times:
    beams = array.beamforming(
        method="BARTLETT",
        event_time=origin_time + time,
        frequency_band=frequency_band,
        window=window,
    )
    for wave_type, beam in beams.items():
        explained[wave_type].append(beam.best()["power"] / array.N)

fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
ax.plot(times + length / 2, explained["L"], label="Love wave")
ax.plot(times + length / 2, explained["R"], label="Rayleigh wave")
ax.set_ylim(0, 1)
ax.set_xlabel("Center of the time window after the earthquake (s)")
ax.set_ylabel("Explained fraction of power")
ax.legend()

###############################################################################
# As expected, the Love waves arrive before the Rayleigh waves. The first peak
# of the curve for Rayleigh waves (at about 1600 s) is caused by body waves,
# which we have not included in the search yet. They also move the ground in
# the vertical-radial plane, but their apparent velocity is much higher. We
# should therefore always check if the estimated velocity is reasonable.
#
# We now use the time windows in which the Love and the Rayleigh wave dominate
# and estimate the wave parameters with the MUSIC algorithm:

titles = {"L": "Love wave", "R": "Rayleigh wave"}
fig, axes = plt.subplots(
    1, 2, figsize=(11, 5), subplot_kw={"polar": True}, layout="constrained"
)
for ax, (wave_type, title) in zip(axes, titles.items(), strict=True):
    start = times[np.argmax(explained[wave_type])]
    beam = array.beamforming(
        method="MUSIC",
        event_time=origin_time + start,
        frequency_band=frequency_band,
        window=window,
        number_of_sources=1,
    )[wave_type]
    print(f"{title}, {start} s after the earthquake: {beam.best()}")
    power = beam.maximum("velocity", "azimuth")
    image = ax.pcolormesh(
        np.radians(beam.axes["azimuth"]),
        beam.axes["velocity"] / 1e3,
        10 * np.log10(power / power.max()),
        vmin=-15,
        vmax=0,
        cmap="magma",
    )
    ax.axvline(direction, color="cyan", ls="--", label="Great circle")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlim(0, velocity[1] / 1e3)
    ax.tick_params(axis="y", labelcolor="white")
    ax.grid(visible=False)
    ax.set_title(title)
fig.colorbar(image, ax=axes, label="Beam power (dB)")
axes[0].legend(loc="lower left")
fig.suptitle("Propagation azimuth and phase velocity (km/s)")

###############################################################################
# Both waves propagate approximately along the great circle. The Love wave is
# faster than the Rayleigh wave. The ellipticity angle of the Rayleigh wave is
# negative, i.e. the particle motion is retrograde, which is typical for the
# fundamental mode.
#
# The azimuth of the Love wave agrees with the great circle within a few
# degrees, while the one of the Rayleigh wave deviates by about 15 degrees.
# Possible reasons are lateral variations of the velocity along the path, which
# bend the waves, and the limited resolution, since the array is smaller than
# the wavelength.

###############################################################################
# Body waves
# ----------
# The direct P- and S-waves travel through the deep mantle and arrive long
# before the surface waves. The iasp91 Earth model predicts their arrival times
# and the inclination angles at the array:

phases = {"P": "P", "SV": "S"}  # Phase name for each wave type
arrivals = {
    wave_type: TauPyModel("iasp91").get_travel_times(
        source_depth_in_km=event_depth,
        distance_in_degree=kilometers2degrees(distance / 1e3),
        phase_list=[phase],
    )[0]
    for wave_type, phase in phases.items()
}
for wave_type, arrival in arrivals.items():
    print(
        f"{wave_type}: {arrival.time:.0f} s after the earthquake, "
        f"inclination {arrival.incident_angle:.0f} degrees"
    )

###############################################################################
# For body waves, the time delays between the stations only depend on the
# apparent velocity, i.e. the wave velocity divided by the sine of the
# inclination. Many combinations of both therefore explain the delays equally
# well. We assume that the wave velocities below the array are known (here, the
# ones at the top of iasp91) and only search for the direction:

vp, vs = 5800.0, 3360.0  # Velocities in m/s
inclination = (0, 60, 2)

body_wave_array = MultiComponentBeamformingArray(
    name="Gräfenberg", coordinates=coordinates
)
body_wave_array.add_data(streams)
for wave_type, wave_velocity in {"P": vp, "SV": vs}.items():
    body_wave_array.set_search_space(
        wave_type,
        velocity=wave_velocity,
        vp_to_vs=vp / vs,
        azimuth=azimuth,
        inclination=inclination,
    )

###############################################################################
# The body waves have shorter periods than the surface waves, so we use a
# higher frequency band. The time windows start shortly before the predicted
# arrivals:

fig, axes = plt.subplots(
    1, 2, figsize=(11, 5), subplot_kw={"polar": True}, layout="constrained"
)
for ax, (wave_type, arrival) in zip(axes, arrivals.items(), strict=True):
    parameters = {
        "event_time": origin_time + arrival.time - 10,
        "frequency_band": (0.1, 0.2),
        "window": 6,
    }
    # Fraction of the power that is explained by the wave, see above
    beam = body_wave_array.beamforming("BARTLETT", **parameters)[wave_type]
    fraction = beam.best()["power"] / array.N
    beam = body_wave_array.beamforming("MUSIC", **parameters)[wave_type]
    print(f"{wave_type}: {beam.best()}, explained fraction: {fraction:.2f}")
    power = beam.maximum("inclination", "azimuth")
    image = ax.pcolormesh(
        np.radians(beam.axes["azimuth"]),
        beam.axes["inclination"],
        10 * np.log10(power / np.nanmax(power)),
        vmin=-15,
        vmax=0,
        cmap="magma",
    )
    ax.plot(
        direction,
        arrival.incident_angle,
        "o",
        markersize=14,
        markerfacecolor="none",
        markeredgecolor="cyan",
        label="Prediction",
    )
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.tick_params(axis="y", labelcolor="white")
    ax.grid(visible=False)
    ax.set_title(f"{wave_type}-wave")
fig.colorbar(image, ax=axes, label="Beam power (dB)")
axes[0].legend(loc="lower left")
fig.suptitle("Propagation azimuth and inclination (degrees)")

plt.show()

###############################################################################
# Both directions agree well with the prediction. While the P-wave explains
# most of the recorded power, the SV-wave only explains a part of it. S-waves
# are usually a combination of SV- and SH-waves, and other phases (SKS and ScS)
# arrive less than a minute after the direct S-wave.
