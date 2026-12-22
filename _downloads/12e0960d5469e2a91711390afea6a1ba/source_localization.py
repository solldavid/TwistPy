# Copyright (C) 2022 The TwistPy Developers
r"""
Array Processing: Source localization
=====================================
In this tutorial, you will learn how to locate a seismic source with a single
array of receivers. In the beamforming tutorial
(:ref:`sphx_glr_examples_beamforming.py`), we assumed that the source is
far away, so that plane waves arrive at the array and only the direction of the
source can be resolved. If the source is close to the array, the wavefronts are
curved. We can make use of this curvature to estimate the source location by
beamforming with spherical waves.
"""

import matplotlib.pyplot as plt
import numpy as np
from obspy.core import UTCDateTime

from twistpy.array_processing import BeamformingArray
from twistpy.convenience import generate_synthetics, to_obspy_stream

rng = np.random.default_rng(1)

# sphinx_gallery_thumbnail_number = 3

###############################################################################
# We start by setting up an array of 12 receivers that are randomly distributed
# at the surface. The coordinates are defined as North, East, Up (in meters).
# The source is located 60 m below the surface:

coordinates = np.zeros((12, 3))
coordinates[:, :2] = rng.uniform(-50, 50, size=(12, 2))
array = BeamformingArray(name="My Array", coordinates=coordinates)

source_coordinates = np.array([20.0, -15.0, -60.0])

###############################################################################
# Plot the source-receiver configuration:

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.scatter(coordinates[:, 1], coordinates[:, 0], coordinates[:, 2], marker="v")
ax.scatter(
    source_coordinates[1],
    source_coordinates[0],
    source_coordinates[2],
    marker="*",
)
ax.legend(["Receiver", "Source"])
ax.set_xlabel("E (m)")
ax.set_ylabel("N (m)")
ax.set_zlabel("Z (m)")

###############################################################################
# Now we generate synthetic data for a homogeneous medium with a velocity of
# 2000 m/s using a Ricker wavelet with a center frequency of 50 Hz. We
# normalize each trace and add some random noise:

velocity = 2000.0  # Medium velocity (m/s)
dt = 1e-3  # Sampling interval (s)
t = np.arange(0, 0.3, dt)  # Time axis

data = generate_synthetics(
    source_coordinates, array, t, velocity=velocity, center_frequency=50.0
)
data /= np.max(np.abs(data), axis=1, keepdims=True)
data += rng.normal(scale=0.05, size=data.shape)

# Plot the data
plt.figure()
plt.plot(t, data.T + 2 * np.arange(len(data)), "k")
plt.xlabel("Time (s)")
plt.yticks(2 * np.arange(len(data)), np.arange(len(data)))
plt.ylabel("Receiver")

###############################################################################
# As in the beamforming tutorial, the data is converted to an ObsPy Stream and
# added to the array:

start_time = UTCDateTime(2022, 2, 1, 10, 00, 00, 0)
array.add_data(to_obspy_stream(data, start_time, dt))

###############################################################################
# Instead of propagation directions, we now test a grid of potential source
# locations. For each coordinate, we specify the search space as (min_value,
# max_value, increment). Coordinates that are already known can be specified as
# a single value. The same applies to the velocity, which we assume to be known
# here:

north = (-50, 50, 2)
east = (-50, 50, 2)
up = (-100, 0, 2)

array.compute_spherical_steering_vectors(
    x=north, y=east, z=up, intra_array_velocity=velocity
)

###############################################################################
# Beamforming works in exactly the same way as for plane waves. Make sure that
# the time window is long enough to contain the arrivals at all receivers. The
# beam power has the dimensions (north, east, up, velocity):

P = array.beamforming(
    method="MUSIC",
    event_time=start_time,
    frequency_band=(40.0, 60.0),
    window=8,
    number_of_sources=1,
)
P = P[..., 0]  # We only use a single velocity

###############################################################################
# The estimated source location is where the beam power has its maximum:

n_max, e_max, z_max = np.unravel_index(np.argmax(P), P.shape)
location = np.array(
    [
        north[0] + n_max * north[2],
        east[0] + e_max * east[2],
        up[0] + z_max * up[2],
    ]
)
print(f"True source location (N, E, Z): {source_coordinates} m")
print(f"Estimated source location (N, E, Z): {location} m")

###############################################################################
# To visualize the result, we plot a horizontal and a vertical slice of the
# beam power through the estimated source location:

n_axis = north[0] + np.arange(P.shape[0]) * north[2]
e_axis = east[0] + np.arange(P.shape[1]) * east[2]
z_axis = up[0] + np.arange(P.shape[2]) * up[2]
P /= P.max()

fig_loc, ax_loc = plt.subplots(
    1, 2, sharex=True, figsize=(11, 5), layout="constrained"
)
ax_loc[0].pcolormesh(e_axis, n_axis, P[:, :, z_max], vmin=0, vmax=1)
ax_loc[0].plot(coordinates[:, 1], coordinates[:, 0], "wv", label="Receiver")
ax_loc[0].plot(
    source_coordinates[1], source_coordinates[0], "r*", label="True source"
)
ax_loc[0].plot(location[1], location[0], "k+", label="Estimated source")
ax_loc[0].set_ylabel("N (m)")
ax_loc[0].set_title(f"Horizontal slice at Z = {location[2]} m")

image = ax_loc[1].pcolormesh(e_axis, z_axis, P[n_max].T, vmin=0, vmax=1)
ax_loc[1].plot(source_coordinates[1], source_coordinates[2], "r*")
ax_loc[1].plot(location[1], location[2], "k+")
ax_loc[1].set_ylabel("Z (m)")
ax_loc[1].set_title(f"Vertical slice at N = {location[0]} m")

for ax_slice in ax_loc:
    ax_slice.set_xlabel("E (m)")
    ax_slice.set_aspect("equal")
fig_loc.colorbar(image, ax=ax_loc, label="Normalized beam power")
fig_loc.legend(
    *ax_loc[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncols=3,
    facecolor="lightgray",
)

plt.show()

###############################################################################
# Note that the horizontal position is resolved better than the depth, since
# all receivers are located at the surface. The further away the source is from
# the array, the less curved are the wavefronts, and the less accurate is the
# estimated distance.
