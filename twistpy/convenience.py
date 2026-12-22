# Copyright (C) 2022 The TwistPy Developers
"""TwistPy convenience functions.

The functions provided herein are merely meant for illustration purposes and
help to keep the Tutorials more readable by limiting the amount of code that
needs to be included.
"""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from obspy.core import Stream, Trace, UTCDateTime
from scipy import fft

if TYPE_CHECKING:
    from twistpy.array_processing import BeamformingArray


def _propagate(
    offsets: np.ndarray,
    t: np.ndarray,
    velocity: float,
    center_frequency: float,
) -> np.ndarray:
    """Delay a Ricker wavelet by the travel time to each receiver.

    Parameters
    ----------
    offsets : :obj:`~numpy.ndarray`
        Position of each receiver relative to the source, of shape (N, 3)
    t : :obj:`numpy.ndarray`
        Time vector for the seismogram
    velocity : :obj:`float`
        Medium velocity in m/s
    center_frequency : :obj:`float`
        Center frequency of Ricker wavelet

    Returns
    -------
    data : :obj:`numpy.ndarray`
        Seismograms of shape (N, Nt)
    """
    travel_times = np.linalg.norm(offsets, axis=1) / velocity
    wavelet, _, wcenter = ricker(t, f0=center_frequency)
    shifted = fft_roll(wavelet, travel_times, t[1] - t[0])[:, wcenter:]
    # The wavelet is one sample shorter if the number of samples is even
    data = np.zeros((len(offsets), len(t)))
    data[:, : shifted.shape[1]] = shifted
    return data


def generate_synthetics(
    source_coordinates: np.ndarray,
    array: BeamformingArray,
    t: np.ndarray,
    velocity: float = 6000,
    center_frequency: float = 10,
) -> np.ndarray:
    """Generate synthetics for an array in a homogeneous velocity model.

    Parameters
    ----------
    source_coordinates : :obj:`~numpy.ndarray`
        Source coordinates
    array : :obj:`~twistpy.array.BeamformingArray`
        Array for which to compute synthetics
    t : :obj:`numpy.ndarray`
        Time vector for the seismogram
    velocity : :obj:`float`
        Medium velocity in m/s
    center_frequency : :obj:`float`
        Center frequency of Ricker wavelet

    Returns
    -------
    data : :obj:`numpy.ndarray`
        Synthetic data as an array of shape (N, Nt), with N being the number of
        stations in the array and Nt the number of time samples
    """
    return _propagate(
        array.coordinates - source_coordinates, t, velocity, center_frequency
    )


def generate_multicomponent_synthetics(  # noqa: PLR0913, PLR0917
    source_coordinates: np.ndarray,
    receiver_coordinates: np.ndarray,
    t: np.ndarray,
    velocity: float = 6000,
    center_frequency: float = 10,
    wave_type: str = "P",
) -> list:
    r"""Generate multicomponent synthetics for a given wave type.

    The velocity model is assumed to be homogeneous.

    Parameters
    ----------
    source_coordinates : :obj:`~numpy.ndarray`
        Source coordinates  of shape (3,)
    receiver_coordinates : :obj:`~numpy.ndarray`
        Receiver coordinates of shape (N, 3)
    t : :obj:`numpy.ndarray`
        Time vector for the seismogram
    velocity : :obj:`float`
        Medium velocity in m/s
    center_frequency : :obj:`float`
        Center frequency of Ricker wavelet
    wave_type : :obj:`str`
        Wave type, either 'P', 'SV' or 'SH'

    Returns
    -------
    data : :obj:`numpy.ndarray`
        Synthetic data as a list of arrays  of shape (N, Nt), with N being the
        number of stations in the array and Nt the number of time samples. The
        list has 3 elements, one for each component (X, Y, Z).
    """
    if wave_type not in {"P", "SV", "SH"}:
        msg = "wave_type must be either 'P', 'SV' or 'SH'"
        raise ValueError(msg)

    propagation_direction = receiver_coordinates - source_coordinates
    data = _propagate(propagation_direction, t, velocity, center_frequency)
    _, theta, phi = to_spherical(propagation_direction).T
    if wave_type == "P":
        polarization = (
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        )
    elif wave_type == "SV":
        polarization = (
            -np.cos(theta) * np.cos(phi),
            -np.cos(theta) * np.sin(phi),
            np.sin(theta),
        )
    else:
        polarization = (-np.sin(phi), np.cos(phi), np.zeros_like(phi))
    return [component[:, np.newaxis] * data for component in polarization]


def ricker(
    t: np.ndarray, f0: float = 10
) -> tuple[np.ndarray, np.ndarray, int]:
    r"""Create a Ricker wavelet.

    Create a Ricker wavelet given time axis ``t`` and central frequency ``f_0``

    .. seealso:: This function is taken from Pylops:
    https://pylops.readthedocs.io/en/stable/

    Parameters
    ----------
    t : :obj:`numpy.ndarray`
        Time axis (positive part including zero sample)
    f0 : :obj:`float`, optional
        Central frequency

    Returns
    -------
    w : :obj:`numpy.ndarray`
        Wavelet
    t : :obj:`numpy.ndarray`
        Symmetric time axis
    wcenter : :obj:`int`
        Index of center of wavelet

    """
    if len(t) % 2 == 0:
        t = t[:-1]
    w = (1 - 2 * (np.pi * f0 * t) ** 2) * np.exp(-((np.pi * f0 * t) ** 2))

    w = np.concatenate((np.flipud(w[1:]), w), axis=0)
    t = np.concatenate((np.flipud(-t[1:]), t), axis=0)
    wcenter = np.argmax(np.abs(w))

    return w, t, wcenter


def fft_roll(signal: np.ndarray, dt: np.ndarray, samp: float) -> np.ndarray:
    """Shift a signal according to moveouts `dt`.

    Parameters
    ----------
    signal : :obj:`numpy.ndarray`
        Signal to be shifted
    dt : :obj:`numpy.ndarray`
        Time shifts
    samp : :obj:`float`
        Sampling interval of input signal (in s)

    Returns
    -------
    signal_shifted : :obj:`numpy.ndarray`
        Shifted signals
    """
    npts = len(signal)
    frequencies = fft.rfftfreq(npts, d=samp)
    shifts = np.exp(-2j * np.pi * frequencies * np.asarray(dt)[:, np.newaxis])
    return fft.irfft(fft.rfft(signal) * shifts, n=npts, axis=1)


def to_obspy_stream(
    data: np.ndarray, starttime: UTCDateTime, dt: float
) -> Stream:
    """Convert synthetic, dummy data from numpy array to Obspy Stream object.

    This function is only used for illustration purposes in the tutorials.

    Parameters
    ----------
    data : :obj:`numpy.ndarray`
        Data as a numpy array
    starttime : :obj:`~obspy.core.datetime.UTCDateTime`
        Time of the first sample
    dt : :obj:`float`
        Sampling interval in seconds

    Returns
    -------
    st : :obj:`~obspy.core.stream.Stream`
        Data as an Obspy Stream object
    """
    nrec = data.shape[0]
    npts = data.shape[1]
    st = Stream()
    for n in range(nrec):
        header = {
            "delta": dt,
            "npts": int(npts),
            "sampling_rate": float(1 / dt),
            "starttime": starttime,
            "station": f"X{n:02d}",
            "network": "XX",
            "channel": "XXX",
        }  # Assign dummy Id
        tr = Trace(data=data[n, :], header=header)
        st += tr
    return st


def to_spherical(xyz: np.ndarray) -> np.ndarray:
    """Convert Cartesian to Spherical coordinates.

    Parameters
    ----------
    xyz : :obj:`numpy.ndarray`
        Array of shape (N, 3) containing Cartesian coordinates

    Returns
    -------
    polar : :obj:`numpy.ndarray`
        Array of shape (N, 3) containing Spherical coordinates
    """
    polar = np.zeros(xyz.shape)
    xy = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
    polar[:, 0] = np.sqrt(xy + xyz[:, 2] ** 2)
    polar[:, 1] = np.arctan2(
        np.sqrt(xy), xyz[:, 2]
    )  # for elevation angle defined from Z-axis down
    polar[:, 2] = np.arctan2(xyz[:, 1], xyz[:, 0])
    return polar


def get_project_root() -> Path:
    """Get the directory that contains the package."""
    return Path(__file__).parent.parent


def _centered(arr: np.ndarray, newsize: tuple[int, ...]) -> np.ndarray:
    """Return the center newsize portion of the array."""
    newsize = np.asarray(newsize)
    currsize = np.array(arr.shape)
    startind = (currsize - newsize) // 2
    endind = startind + newsize
    myslice = [slice(startind[k], endind[k]) for k in range(len(endind))]
    return arr[tuple(myslice)]
