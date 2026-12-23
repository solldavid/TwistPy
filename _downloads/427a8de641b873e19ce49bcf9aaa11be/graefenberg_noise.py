# Copyright (C) 2022 The TwistPy Developers
r"""
Dispersion analysis of ambient noise at the Gräfenberg array
============================================================
In this tutorial, you will learn how to extract the dispersion curves of Love
and Rayleigh waves from ambient noise that was recorded by a real 3-C array.

Ocean waves continuously generate seismic waves, which are called microseisms
and can be observed all over the world. We use one day of data from the
Gräfenberg array in Germany, which consists of 13 broadband stations within an
area of about 50 x 100 km. An earthquake that was recorded by the same array is
analyzed in another tutorial
(:ref:`sphx_glr_examples_graefenberg_array.py`). The method is explained with
synthetic data in :ref:`sphx_glr_examples_array_dispersion.py`.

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
from obspy.signal.util import util_geo_km
from scipy.signal import welch

from twistpy.array_dispersion import ArrayDispersionAnalysis
from twistpy.array_processing import MultiComponentBeamformingArray

# sphinx_gallery_thumbnail_number = 3

###############################################################################
# We start by downloading the station metadata and the waveforms from the
# European Integrated Data Archive (EIDA). We choose a day in winter, when the
# microseisms are strong. The channels with a sampling rate of 1 Hz (LHN, LHE,
# and LHZ) are sufficient for the frequencies of interest:

start_time = UTCDateTime("2018-01-15")
request = {
    "network": "GR",
    "station": "GRA*,GRB*,GRC*",
    "location": "*",
    "channel": "LH?",
    "starttime": start_time,
    "endtime": start_time + 24 * 3600,
}

client = Client("EIDA", timeout=60)
inventory = client.get_stations(**request, level="response")
data = client.get_waveforms(**request)

###############################################################################
# The instrument response is removed, and all traces are interpolated to the
# same sampling times. This is explained in more detail in the tutorial on the
# earthquake:

data.merge()
data.detrend("linear")
data.taper(0.01)
data.remove_response(
    inventory, output="ACC", pre_filt=(0.01, 0.02, 0.42, 0.48)
)
data.interpolate(
    sampling_rate=1.0,
    method="lanczos",
    a=20,
    starttime=start_time + 60,
    npts=24 * 3600 - 120,
)

###############################################################################
# Now we collect the data of each station and convert the coordinates to meters
# (North, East, Up). Stations without a complete set of components are skipped:

streams = []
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
    coordinates.append([north * 1e3, east * 1e3, 0.0])

array = MultiComponentBeamformingArray(
    name="Gräfenberg", coordinates=np.array(coordinates)
)
array.add_data(streams)

###############################################################################
# Most of the energy of the microseisms is concentrated in two frequency bands:
# the primary microseism at about 0.07 Hz, and the much stronger secondary
# microseism at about 0.15 Hz:

fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for stream in streams:
    trace = stream.select(component="Z")[0]
    f, power = welch(trace.data, trace.stats.sampling_rate, nperseg=512)
    ax.semilogy(f, np.sqrt(power) * 1e9, "k", lw=0.5)
ax.set_xlim(0.03, 0.4)
ax.set_ylim(1, 1e4)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"Vertical acceleration (nm/s$^2$/$\sqrt{\mathrm{Hz}}$)")
ax.set_title("Average spectrum of all stations")

###############################################################################
# Strong spectral peaks are a problem for short time windows: their energy
# leaks into other frequency bands, which leads to incorrect velocities.
# TwistPy therefore flattens the average spectrum before the analysis (this can
# be disabled with whiten=False). In addition, we use time windows that extend
# over 20 periods, which improves the frequency resolution:

analysis = ArrayDispersionAnalysis(
    array,
    velocity=(2000, 6000, 100),
    azimuth=(0, 360, 5),
    fmin=0.04,
    fmax=0.2,
    octaves=1 / 3,
    window={"number_of_periods": 20, "overlap": 0.5},
    verbose=False,
)
shortest, longest = analysis.wavelength_limits
print(f"Resolved wavelengths: {shortest / 1e3:.0f} to {longest / 1e3:.0f} km")

###############################################################################
# Ambient noise usually consists of waves that arrive from several directions
# at the same time. A single wave therefore only explains a part of the
# recorded power. We use all time windows in which it explains more than 35%.
#
# The green lines mark the wavelengths that can be resolved by the time delays
# between the stations. The shortest one is twice the smallest distance between
# two stations, and the longest one is three times the largest distance (it is
# outside of the plot here). The velocities are reliable if they are located
# between both lines:

dop_min = 0.35
analysis.plot(velocity_range=(2000, 6000), dop_min=dop_min)

###############################################################################
# The velocities of both waves decrease with frequency up to about 0.1 Hz.
# Waves with a low frequency reach larger depths, where the velocities are
# higher. Love waves are faster than Rayleigh waves. They are only detected at
# low frequencies, while Rayleigh waves dominate the secondary microseism. The
# ellipticity angle is negative, i.e. the particle motion of the Rayleigh waves
# is retrograde, as expected for the fundamental mode.
#
# The statistics() method provides the numbers with their confidence interval.
# Remember that it only includes random errors:

for name, title in (("c_l", "Love waves"), ("c_r", "Rayleigh waves")):
    print(title)
    statistics = analysis.statistics(name, dop_min=dop_min)
    for i, f in enumerate(statistics.f):
        if np.isnan(statistics.ci_lower[i]):
            continue  # Not enough time windows
        print(
            f"  {f:.3f} Hz: {statistics.median[i]:.0f} m/s "
            f"(95% confidence: {statistics.ci_lower[i]:.0f} to "
            f"{statistics.ci_upper[i]:.0f} m/s, "
            f"{statistics.number[i]} time windows)"
        )

###############################################################################
# The plot above only contains the strongest wave in each time window. The
# stacked beam power also includes weaker waves, for example Love waves at
# higher frequencies. The strongest wave of each type is marked. Close to the
# shortest wavelength, the maxima become wide or ambiguous and should not be
# interpreted:

analysis.plot_beam_power(number_of_modes=1)

###############################################################################
# Finally, we can check where the waves come from. The back-azimuth points
# towards the source of the waves. First, we look at the primary microseism:

analysis.plot_baz(freq=0.05)

###############################################################################
# The Rayleigh waves mainly arrive from the Northwest, i.e. from the direction
# of the North Atlantic, while most of the Love waves arrive from the North. At
# the frequencies of the secondary microseism, most Rayleigh waves arrive from
# the North, and a smaller part from the Northwest. The primary and the
# secondary microseism are therefore generated in different regions on this
# day:

analysis.plot_baz(freq=0.125)
