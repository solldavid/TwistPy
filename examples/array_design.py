# Copyright (C) 2022 The TwistPy Developers
r"""
Designing arrays for surface wave measurements
==============================================
Before you install an array, you need to decide how many stations to use, where
to place them, and whether it is worth including a 6-C station. In this
tutorial, you will learn how to compare different arrays without any data. We
use a small array of three 3-C stations, and find out what we gain by adding a
single 6-C station at its center.
"""

import matplotlib.pyplot as plt
import numpy as np

from twistpy.array_design import ArrayDesign

# sphinx_gallery_thumbnail_number = 3

###############################################################################
# We need a rough idea of the phase velocities at the site, for example from
# earlier measurements or from the known geology. Here, we use the velocities
# of the Love ('L') and Rayleigh waves ('R') in
# :ref:`sphx_glr_examples_array_dispersion.py`:

frequency = np.geomspace(0.5, 20, 30)
velocity = {
    "L": 350 + 650 * np.exp(-frequency / 5),
    "R": 300 + 500 * np.exp(-frequency / 5),
}

###############################################################################
# The coordinates are specified as North, East, Up. The three 3-C stations have
# a distance of 25 m from the center. We compare the array with and without the
# 6-C station. Adding a station also adds time delays, so we include a third
# array with a 3-C station at the center. This shows which part of the
# improvement is due to the rotational components.
#
# The scaling velocity defines the noise level of the rotational components. It
# is the noise level of the translational components divided by the one of the
# rotational components. We first assume a value of 500 m/s:

angles = np.radians([0, 120, 240])
ring = 25 * np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=1)
coordinates = np.vstack([np.zeros((1, 3)), ring])
hybrid_components = ["6C", "3C", "3C", "3C"]

designs = {
    "Without 6-C station": ArrayDesign(ring, "3C"),
    "3-C station at the center": ArrayDesign(coordinates, "3C"),
    "With 6-C station": ArrayDesign(
        coordinates, hybrid_components, scaling_velocity=500.0
    ),
}
designs["With 6-C station"].plot_layout()

###############################################################################
# Array response
# --------------
# The response shows the beam power of a single wave for all tested velocities
# and directions. Ideally, there is one narrow peak at the position of the
# wave (cross). The slowness is the inverse of the velocity, so slow waves are
# far away from the center:


def plot_responses(wave_type: str) -> None:
    """Plot the response of all arrays at three frequencies."""
    _, axes = plt.subplots(
        3, 3, figsize=(13, 12), sharex=True, sharey=True, layout="constrained"
    )
    for row, (name, design) in zip(axes, designs.items(), strict=True):
        for ax, f in zip(row, (2.0, 6.0, 16.0), strict=True):
            response = design.response(
                wave_type,
                frequency=f,
                velocity=np.interp(f, frequency, velocity[wave_type]),
                azimuth=30.0,
                minimum_velocity=200.0,
            )
            response.plot(ax, show=False)
            ax.label_outer()
            ax.set_title(
                f"{name}, {f:g} Hz\n"
                f"Largest side lobe: {response.sidelobe_level():.2f}"
            )
    plt.show()


###############################################################################
# We start with Love waves:

plot_responses("L")

###############################################################################
# At 2 Hz, the wavelength is much longer than the array. The peak is very wide,
# and waves that arrive at the same time cannot be separated. The second peak
# belongs to a wave that propagates in the opposite direction. Its horizontal
# motion is the same, and only the short time delays and the rotation differ.
#
# At 6 Hz, the array without the 6-C station already shows strong side lobes
# due to spatial aliasing. A station at the center reduces the distance between
# the stations, and most of them become weaker. The strongest one now belongs
# to a wave from the opposite direction. The 6-C station reduces it, since the
# sign of the rotation depends on the propagation direction.
#
# At 16 Hz, the wavelength is shorter than the distance between the stations.
# With 3-C stations, some side lobes are as large as the peak of the wave, and
# the velocity is ambiguous. With the 6-C station, they are smaller, but still
# large enough to be mistaken for the wave if there is noise.
#
# Now we do the same for Rayleigh waves. Their ellipticity angle is usually
# unknown, so the response uses the value that fits best for each velocity and
# direction. The true ellipticity angle is -40 degrees by default:

plot_responses("R")

###############################################################################
# The wavelengths are slightly shorter than the ones of the Love waves, and the
# side lobes have a similar pattern. The 6-C station helps even more: at 6 Hz,
# the largest side lobe is much smaller than without it.
#
# This is again due to the opposite direction. A retrograde Rayleigh wave has
# the same translational motion as a prograde wave from the opposite direction.
# If the ellipticity angle is unknown, a 3-C station cannot distinguish between
# them. The 6-C station can, since the rotations of both waves have opposite
# signs.
#
# Precision
# ---------
# The width of the peak does not tell us directly how precise the velocity will
# be, since this also depends on the noise and the length of the recording.
# The precision() method computes the smallest possible error (the Cramér-Rao
# bound). Here, the amplitude of the wave is 5 times larger than the noise. We
# assume time windows of 10 periods and frequency bands with a width of half an
# octave (about 35% of the frequency), which corresponds to 10 * 0.35 = 3.5
# independent measurements:

measurement = {"frequency": frequency, "snr": 5.0, "snapshots": 3.5}

###############################################################################
# The noise level of the rotational components is important. We therefore also
# test a rotational sensor that is 10 times noisier:

noisy = ArrayDesign(coordinates, hybrid_components, scaling_velocity=50.0)
errors = {
    wave_type: {
        name: design.precision(wave_type, velocity=v, **measurement)
        for name, design in (
            *designs.items(),
            ("With 6-C station, noisy rotations", noisy),
        )
    }
    for wave_type, v in velocity.items()
}

###############################################################################
# The largest side lobe shows where the velocity becomes ambiguous. Since it
# depends on the direction of the wave, we use the largest value of several
# directions:

sidelobes = {
    wave_type: {
        name: [
            max(
                design.response(
                    wave_type,
                    frequency=f,
                    velocity=v,
                    azimuth=azimuth,
                    minimum_velocity=200.0,
                ).sidelobe_level()
                for azimuth in (0, 15, 30, 45, 60)
            )
            for f, v in zip(frequency, velocities, strict=True)
        ]
        for name, design in designs.items()
    }
    for wave_type, velocities in velocity.items()
}

fig, axes = plt.subplots(
    2, 2, figsize=(12, 8), sharex=True, sharey="row", layout="constrained"
)
styles = dict(zip(designs, ("--", "-.", "-"), strict=True))
# Range of wavelengths that can be resolved by the array with four stations
shortest, longest = designs["With 6-C station"].wavelength_limits
for column, wave_type, title in zip(
    axes.T, ("L", "R"), ("Love wave", "Rayleigh wave"), strict=True
):
    v = velocity[wave_type]
    for name, error in errors[wave_type].items():
        column[0].loglog(
            frequency,
            100 * error["velocity"] / v,
            styles.get(name, ":"),
            label=name,
        )
    for name, level in sidelobes[wave_type].items():
        column[1].semilogx(frequency, level, styles[name], label=name)
    for ax in column:
        ax.axvspan(
            np.interp(-longest, -v / frequency, frequency),
            np.interp(-shortest, -v / frequency, frequency),
            color="tab:green",
            alpha=0.1,
            label="Wavelength limits",
        )
        ax.grid(alpha=0.3)
    column[0].set_title(title)
    column[1].set_xlabel("Frequency (Hz)")
axes[0, 0].set_ylabel("Smallest error of the velocity (%)")
axes[1, 0].set_ylabel("Largest side lobe")
axes[1, 0].set_ylim(0, 1)
axes[0, 0].legend()
plt.show()

###############################################################################
# The figure helps us to choose an array:
#
# - At low frequencies, the 6-C station makes the velocity more precise. At
#   0.5 Hz, the smallest error decreases from 74% to 27% for Love waves, and
#   from 59% to 15% for Rayleigh waves. This is entirely due to the rotational
#   components: a 3-C station at the center does not improve the precision of
#   the velocity at all, since it does not make the array larger. If the
#   rotational sensor is 10 times noisier, the advantage almost disappears.
# - Above about 5 Hz, the time delays between the stations determine the
#   precision, and all arrays perform almost equally well.
# - The side lobes limit the highest frequency. Without the 6-C station, the
#   velocity of both waves is ambiguous above about 4 Hz for some directions,
#   and with a 3-C station at the center above about 6 to 7 Hz. With the 6-C
#   station, the side lobes stay smaller than the peak of the wave, but they
#   increase with frequency as well. More stations would reduce them further.
#
# The errors are only valid for a single wave and for noise that is independent
# between all channels. Expect larger errors in practice, especially if several
# waves arrive at the same time. Use the results to compare arrays with each
# other, and not as a guarantee for the final precision.
#
# To adapt this example to your own site, change the coordinates, the expected
# velocities, and the noise levels. For Rayleigh waves, precision() also
# returns the error of the ellipticity angle.
