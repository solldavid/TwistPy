# Copyright (C) 2022 The TwistPy Developers
r"""
Six-component dispersion analysis
=================================
In this tutorial, you will learn how to extract dispersion curves and
frequency-dependent Rayleigh wave ellipticity angles from single-station
six-component recordings of ambient noise.
"""

import numpy as np
from obspy.core import read

from twistpy.polarization import DispersionAnalysis
from twistpy.polarization.machinelearning import SupportVectorMachine

###############################################################################
# We start by reading in the data. The data corresponds to a recording of
# 2h40min of ambient noise recorded in the city of Munich with a BlueSeis
# rotational seismometer and a co-located seismometer. Both sensors were
# mounted on the same concrete base plate. With TwistPy, dispersion curves are
# estimated by 6C polarization analysis. First, Rayleigh waves and Love waves
# are detected using a machine learning algorithm. In time windows, where a
# Love or Rayleigh wave is detected, the phase velocity and ellipticity is
# estimated from the first eigenvector of the data covariance matrix. For
# polarization analysis, we convert our data to dimensionless units by scaling
# the translational components with a scaling velocity (see other examples on
# 6C polarization analysis). After scaling, the translational and rotational
# components should have comparable amplitudes. This makes the analysis more
# stable. TwistPy expects a vertical axis that points upwards and right-handed
# rotations (see :ref:`conventions`), such that we need to reverse the sign of
# three of the components in this data set.

data = read("../example_data/6C_urban_noise.mseed")
scaling_velocity = 800.0
for i, trace in enumerate(data):
    if i < 3:
        trace.differentiate()
        trace.data /= scaling_velocity
    else:
        trace.data -= np.median(
            trace.data
        )  # Ensure that the rotational components have a median of 0
    if trace.stats.channel in {"HHZ", "HJN", "HJE"}:
        trace.data = -trace.data
    trace.taper(0.05)

###############################################################################
# Now we train the machine learning model for the detection of Love and
# Rayleigh waves. We additionally train the model to be able to detect body
# waves because we want to avoid leakage of body waves into our Love and
# Rayleigh wave dispersion curves. We choose a velocity range that is typical
# for the near-surface in the frequency range we are interested in.
svm = SupportVectorMachine(name="dispersion_analysis2")
svm.train(
    wave_types=["R", "L", "P", "SV", "Noise"],
    scaling_velocity=scaling_velocity,
    phi=(0, 360),
    vp=(400, 3000),
    vp_to_vs=(1.7, 2.4),
    vr=(100, 3000),
    vl=(100, 3000),
    xi=(-90, 90),
    theta=(0, 80),
    C=100,
    plot_confusion_matrix=False,
)

###############################################################################
# We now have everything we need to extract dispersion curves from our ambient
# noise data. We specify that the time window for the analysis should stretch
# over 3 dominant periods at each frequency of interest. Additionally, we
# specify that neighbouring windows should overlap by half the window width in
# this case ('overlap': 0.5). We want to extract Love and Rayleigh wave
# dispersion curves in the frequency range between 1 and 20 Hz. The data is
# automatically filtered to various frequency bands in the interval 1 to 20 Hz,
# each frequency band extends over the number of octaves specified by the
# parameter 'octaves'. Here, we choose quarter octave frequency bands.
#
# The spectrum of the noise is not flat. Without any correction, energy leaks
# from strong frequencies into neighboring frequency bands, where it leads to
# incorrect velocities. We therefore flatten the average spectrum of the data
# before the analysis by setting whiten=True.

window = {"number_of_periods": 3, "overlap": 0.5}
da = DispersionAnalysis(
    traN=data[1],
    traE=data[0],
    traZ=data[2],
    rotN=data[4],
    rotE=data[5],
    rotZ=data[3],
    window=window,
    scaling_velocity=scaling_velocity,
    verbose=True,
    fmin=1.0,
    fmax=20.0,
    octaves=0.25,
    svm=svm,
    whiten=True,
)
###############################################################################
# After running the analysis, we can save it to disk (e.g.
# da.save('dispersion_analysis.pkl')) or simply plot it using the provided
# plot() method. The colors show the distribution of the estimates, normalized
# by its maximum at each frequency. The blue line is their median, and the
# error bars are its 95% confidence interval. The dotted lines are the spread
# of the estimates between the time windows (16th and 84th percentile).
da.plot()

###############################################################################
# The numbers behind the plot are provided by the statistics() method, for
# example to use them as input for an inversion. The confidence interval
# describes how well the median is known. It accounts for the overlap of the
# time windows, but it only includes random errors. Systematic errors, for
# example due to waves that arrive at the same time or due to an incorrect
# wave type classification, are not detected:
rayleigh = da.statistics("c_r", limits=(0, 2500))
for i, f in enumerate(rayleigh.f):
    print(
        f"{f:5.1f} Hz: {rayleigh.median[i]:5.0f} m/s "
        f"(95% confidence: {rayleigh.ci_lower[i]:.0f} to "
        f"{rayleigh.ci_upper[i]:.0f} m/s, {rayleigh.number[i]} estimates)"
    )

###############################################################################
# Below about 2.5 Hz, the Rayleigh wave velocity is only about 100 m/s, which
# is not realistic, although the confidence interval is narrow. This is an
# example of a systematic error. A likely reason is the noise of the rotational
# sensor: the velocity is estimated from the ratio of translations to
# rotations, so noise on the rotational components leads to low velocities.
# The velocities above about 15 Hz should not be interpreted either, since the
# data contains very little signal at these frequencies.

###############################################################################
# To plot the back-azimuth at a specific frequency, use the plot_baz() method.
# If there is a preferred direction, it is shown in red together with its 95%
# confidence interval:
da.plot_baz(freq=14.0)
