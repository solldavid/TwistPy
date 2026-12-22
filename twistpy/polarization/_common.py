# Copyright (C) 2022 The TwistPy Developers
"""Functionality shared by the time and time-frequency domain analyses."""

import pickle
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from obspy import Trace
from scipy.ndimage import uniform_filter1d

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from matplotlib.axes import Axes

    from twistpy.polarization.estimator import EstimatorConfiguration
    from twistpy.polarization.machinelearning import SupportVectorMachine

# Number of values that are evaluated at once in the grid search
CHUNK_SIZE = 2**20

# Names of the features that are used for the wave type classification.
FEATURES = tuple(
    f"{component}_{part}"
    for part in ("real", "imag")
    for component in ("t1", "t2", "t3", "r1", "r2", "r3")
)


class Analysis:
    """Base class of all polarization analyses."""

    def save(self, name: str) -> None:
        """Save the current object to a file on the disk.

        The file is saved in the current working directory. Include the
        absolute path if you want to save it in a different directory.

        Parameters
        ----------
        name : :obj:`str`
            File name
        """
        if not isinstance(name, str):
            msg = "Name must be a string!"
            raise TypeError(msg)
        with Path(name).open("wb") as file:
            pickle.dump(self, file, pickle.HIGHEST_PROTOCOL)


def check_traces(traces: Sequence[Trace]) -> None:
    """Check that the input data are ObsPy traces of identical length.

    Parameters
    ----------
    traces : :obj:`list` of :obj:`~obspy.core.trace.Trace`
        Input data

    Raises
    ------
    TypeError
        If the input data are not ObsPy traces.
    ValueError
        If the number of samples differs between the traces.
    """
    if not all(isinstance(trace, Trace) for trace in traces):
        msg = "Input data must be objects of class obspy.core.Trace()!"
        raise TypeError(msg)
    if len({trace.stats.npts for trace in traces}) != 1:
        msg = "All traces must have the same number of samples!"
        raise ValueError(msg)


def time_axis(trace: Trace, timeaxis: str) -> np.ndarray:
    """Get the time axis of a trace.

    Parameters
    ----------
    trace : :obj:`~obspy.core.trace.Trace`
        Trace for which to get the time axis
    timeaxis : :obj:`str`
        Either 'utc' (Matplotlib dates) or 'rel' (seconds)

    Returns
    -------
    time : :obj:`numpy.ndarray`
        Time axis
    """
    if timeaxis == "utc":
        return trace.times(type="matplotlib")
    return trace.times()


def plot_traces(
    ax: Axes, traces: Iterable[tuple[Trace, str, str]], timeaxis: str
) -> None:
    """Plot traces into the same axes.

    Parameters
    ----------
    ax : :obj:`~matplotlib.axes.Axes`
        Axes to plot into
    traces : iterable of :obj:`tuple`
        Trace, line format, and label of each line
    timeaxis : :obj:`str`
        Either 'utc' or 'rel'
    """
    for trace, line_format, label in traces:
        ax.plot(
            time_axis(trace, timeaxis), trace.data, line_format, label=label
        )
    if timeaxis == "utc":
        ax.xaxis_date()
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))


def label_time_axis(axes: Sequence[Axes], timeaxis: str) -> None:
    """Format the shared time axis of vertically stacked axes.

    Parameters
    ----------
    axes : :obj:`list` of :obj:`~matplotlib.axes.Axes`
        Axes from top to bottom
    timeaxis : :obj:`str`
        Either 'utc' or 'rel'
    """
    if timeaxis == "utc":
        for ax in axes:
            ax.xaxis_date()
        axes[-1].set_xlabel("Time (UTC)")
    else:
        axes[-1].set_xlabel("Time (s)")


def smooth(data: np.ndarray, size: int) -> np.ndarray:
    """Smooth complex data along the first axis with a moving average.

    Parameters
    ----------
    data : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Data to smooth
    size : :obj:`int`
        Window length in samples

    Returns
    -------
    smoothed : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Smoothed data
    """
    return uniform_filter1d(
        data.real, size=size, axis=0
    ) + 1j * uniform_filter1d(data.imag, size=size, axis=0)


def covariance(
    signal: np.ndarray, average: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Compute averaged covariance matrices.

    The elements of the matrices are averaged one after the other, since the
    matrices of all samples can require a lot of memory.

    Parameters
    ----------
    signal : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Complex signal with the components on the last axis
    average : :obj:`~collections.abc.Callable`
        Function that averages one element of the matrices over the samples and
        selects the samples to keep

    Returns
    -------
    covariance : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Covariance matrices on the last two axes
    """
    size = signal.shape[-1]
    elements = {}
    for i in range(size):
        for j in range(i, size):
            # Copy, such that the discarded samples are released
            elements[i, j] = average(
                np.conj(signal[..., i]) * signal[..., j]
            ).copy()
    matrices = np.empty((*elements[0, 0].shape, size, size), dtype="complex")
    for (i, j), element in elements.items():
        matrices[..., j, i] = element.conj()
        matrices[..., i, j] = element
    return matrices


def degree_of_polarization(eigenvalues: np.ndarray) -> np.ndarray:
    """Compute the degree of polarization.

    After Samson (1980): Some comments on the descriptions of the polarization
    states of waves, Geophysical Journal of the Royal Astronomical Society,
    Eq. (18)

    Parameters
    ----------
    eigenvalues : :obj:`numpy.ndarray`
        Eigenvalues of the covariance matrices of shape (N, N_components)

    Returns
    -------
    dop : :obj:`numpy.ndarray`
        Degree of polarization of shape (N,)
    """
    size = eigenvalues.shape[-1]
    j, k = np.triu_indices(size, 1)
    differences = (eigenvalues[:, j] - eigenvalues[:, k]) ** 2
    return np.sum(differences, axis=-1) / (
        (size - 1) * np.sum(eigenvalues, axis=-1) ** 2
    )


def orient_eigenvectors(
    eigenvectors: np.ndarray, eigenvector: int = 0
) -> np.ndarray:
    """Make the real and imaginary part of an eigenvector orthogonal.

    The eigenvectors are initially arbitrarily oriented in the complex plane.
    See Samson (1980): Some comments on the descriptions of the polarization
    states of waves, Geophysical Journal of the Royal Astronomical Society,
    Eqs. (3)-(5)

    Parameters
    ----------
    eigenvectors : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Eigenvectors in ascending order of their eigenvalue, of shape
        (N, N_components, N_components)
    eigenvector : :obj:`int`, default=0
        Eigenvector to orient, in descending order of the eigenvalues

    Returns
    -------
    eigenvectors : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Rotated eigenvectors
    """
    selected = eigenvectors[:, :, -(eigenvector + 1)]
    gamma = np.arctan2(
        2 * np.sum(selected.real * selected.imag, axis=1),
        np.sum(selected.real**2, axis=1) - np.sum(selected.imag**2, axis=1),
    )
    return np.exp(-0.5j * gamma)[:, np.newaxis, np.newaxis] * eigenvectors


def classify_eigenvectors(
    svm: SupportVectorMachine, eigenvectors: np.ndarray
) -> np.ndarray:
    """Classify the wave type of polarization vectors.

    Parameters
    ----------
    svm : :obj:`~twistpy.polarization.machinelearning.SupportVectorMachine`
        Trained support vector machine
    eigenvectors : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Polarization vectors of shape (N, 6)

    Returns
    -------
    wave_types : :obj:`numpy.ndarray` of :obj:`str`
        Wave type labels of shape (N,)
    """
    features = pd.DataFrame(
        np.concatenate((eigenvectors.real, eigenvectors.imag), axis=1),
        columns=list(FEATURES),
    )
    return svm.load_model().predict(features)


def polarization_ellipse(vectors: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the attributes of three-component polarization ellipses.

    Parameters
    ----------
    vectors : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Oriented polarization vectors (N, E, Z) of shape (N, 3)

    Returns
    -------
    attributes : :obj:`dict` of :obj:`numpy.ndarray`
        Ellipticity as well as azimuth and inclination (in degrees) of the
        major and minor semi-axis
    """
    attributes = {}
    for number, axis in ((1, vectors.real), (2, vectors.imag)):
        azimuth = np.degrees(np.pi / 2 - np.arctan2(axis[:, 0], axis[:, 1]))
        azimuth[azimuth < 0] += 180
        azimuth[azimuth > 180] -= 180  # noqa: PLR2004
        attributes[f"azi{number}"] = azimuth
        attributes[f"inc{number}"] = np.degrees(
            np.arctan2(np.linalg.norm(axis[:, :2], axis=1), np.abs(axis[:, 2]))
        )
    attributes["elli"] = np.linalg.norm(vectors.imag, axis=1) / np.linalg.norm(
        vectors.real, axis=1
    )
    return attributes


def project(
    data: np.ndarray, eigenvectors: np.ndarray, keep: slice
) -> np.ndarray:
    """Project data onto a subset of the eigenvectors.

    Parameters
    ----------
    data : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Data of shape (N, N_components)
    eigenvectors : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Eigenvectors of shape (N, N_components, N_components)
    keep : :obj:`slice`
        Eigenvectors that are kept, in ascending order of their eigenvalue

    Returns
    -------
    projected : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Projected data of shape (N, N_components)
    """
    subset = eigenvectors[:, :, keep]
    coefficients = np.einsum("...i,...ij->...j", data, subset)
    return np.einsum("...j,...ij->...i", coefficients, subset.conj())


def love_parameters(
    vectors: np.ndarray, scaling_velocity: float
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate Love wave parameters from polarization vectors.

    Parameters
    ----------
    vectors : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Oriented six-component polarization vectors of shape (N, 6)
    scaling_velocity : :obj:`float`
        Scaling velocity that was applied to the translational components

    Returns
    -------
    phi : :obj:`numpy.ndarray`
        Propagation azimuth in degrees
    velocity : :obj:`numpy.ndarray`
        Phase velocity in m/s
    """
    horizontal = vectors[:, 0:2]
    swap = np.linalg.norm(horizontal.real, axis=1) < np.linalg.norm(
        horizontal.imag, axis=1
    )
    vectors = np.where(swap[:, np.newaxis], vectors.conj() * 1j, vectors).real
    phi = np.arctan2(vectors[:, 1], vectors[:, 0])
    a_t = np.cos(phi) * vectors[:, 0] + np.sin(phi) * vectors[:, 1]
    phi += np.pi / 2

    # Resolve 180 degrees ambiguity by checking the sign of the vertical
    # rotation and the transverse acceleration
    phi[np.sign(a_t) == np.sign(vectors[:, 5])] += np.pi
    phi[phi > 2 * np.pi] -= 2 * np.pi
    phi[phi < 0] += 2 * np.pi
    # Love wave velocity: transverse acceleration divided by 2*vertical
    # rotation
    velocity = scaling_velocity * np.abs(a_t) / np.abs(vectors[:, 5]) / 2
    return np.degrees(phi), velocity


def rayleigh_parameters(
    vectors: np.ndarray, scaling_velocity: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate Rayleigh wave parameters from polarization vectors.

    Parameters
    ----------
    vectors : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Oriented six-component polarization vectors of shape (N, 6)
    scaling_velocity : :obj:`float`
        Scaling velocity that was applied to the translational components

    Returns
    -------
    phi : :obj:`numpy.ndarray`
        Propagation azimuth in degrees
    velocity : :obj:`numpy.ndarray`
        Phase velocity in m/s
    xi : :obj:`numpy.ndarray`
        Ellipticity angle in degrees
    """
    horizontal = vectors[:, 0:2]
    swap = np.linalg.norm(horizontal.real, axis=1) > np.linalg.norm(
        horizontal.imag, axis=1
    )
    # Rotate the phase, such that the horizontal translation is imaginary and
    # the vertical translation is real, as in the polarization model
    vectors = np.where(swap[:, np.newaxis], vectors * 1j, vectors)
    t_z = vectors[:, 2].real
    phi = np.arctan2(vectors[:, 1].imag, vectors[:, 0].imag)
    r_t = -np.sin(phi) * vectors[:, 3].real + np.cos(phi) * vectors[:, 4].real
    # Resolve the 180 degree ambiguity: the vertical translation and the
    # transverse rotation have opposite signs in the propagation direction
    phi[np.sign(t_z) == np.sign(r_t)] += np.pi
    phi %= 2 * np.pi

    # Compute Rayleigh wave ellipticity angle
    t_r = np.cos(phi) * vectors[:, 0].imag + np.sin(phi) * vectors[:, 1].imag
    xi = np.arctan(t_r / t_z)
    # Compute Rayleigh wave phase velocity
    velocity = scaling_velocity * np.abs(t_z) / np.abs(r_t)
    return np.degrees(phi), velocity, np.degrees(xi)


def surface_wave_parameters(
    wave_type: str,
    vectors: np.ndarray,
    selected: np.ndarray,
    scaling_velocity: float,
) -> dict[str, np.ndarray]:
    """Estimate surface wave parameters from classified polarization vectors.

    Parameters
    ----------
    wave_type : :obj:`str`
        Wave type. There are no parameters for wave types other than 'L' and
        'R'.
    vectors : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Oriented six-component polarization vectors of shape (N, 6)
    selected : :obj:`numpy.ndarray` of :obj:`bool`
        Vectors that were classified as the given wave type
    scaling_velocity : :obj:`float`
        Scaling velocity that was applied to the translational components

    Returns
    -------
    parameters : :obj:`dict` of :obj:`numpy.ndarray`
        Wave parameters of shape (N,), which are NaN where the wave type was
        not detected
    """
    if wave_type == "L":
        names = ("phi_l", "c_l")
        estimate = love_parameters
    elif wave_type == "R":
        names = ("phi_r", "c_r", "xi")
        estimate = rayleigh_parameters
    else:
        return {}
    values = estimate(vectors[selected], scaling_velocity)
    parameters = {}
    for name, value in zip(names, values, strict=True):
        parameters[name] = np.full(len(vectors), np.nan)
        parameters[name][selected] = value
    return parameters


def grid_search(
    configuration: EstimatorConfiguration,
    wave_type: str,
    covariances: np.ndarray,
    eigenvectors: np.ndarray,
) -> Iterator[tuple[slice, np.ndarray]]:
    """Evaluate the estimator for all models in the search space.

    The estimator is evaluated for a few covariance matrices at a time, since
    the power of all models can require a lot of memory.

    Parameters
    ----------
    configuration : :obj:`~twistpy.polarization.EstimatorConfiguration`
        Estimator configuration
    wave_type : :obj:`str`
        Wave type to test
    covariances : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Covariance matrices of shape (N, 6, 6)
    eigenvectors : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Eigenvectors of the covariance matrices

    Yields
    ------
    chunk : :obj:`slice`
        Indices of the covariance matrices
    power : :obj:`numpy.ndarray`
        Estimator power of shape (N_chunk, N_models)
    """
    steering_vectors = configuration.compute_steering_vectors(wave_type)
    size = max(1, CHUNK_SIZE // steering_vectors.shape[1])
    for start in range(0, len(covariances), size):
        chunk = slice(start, start + size)
        yield (
            chunk,
            _estimator_power(
                configuration,
                steering_vectors,
                covariances[chunk],
                eigenvectors[chunk],
            ),
        )


def _estimator_power(
    configuration: EstimatorConfiguration,
    steering_vectors: np.ndarray,
    covariances: np.ndarray,
    eigenvectors: np.ndarray,
) -> np.ndarray:
    """Evaluate the estimator, see :func:`grid_search`."""
    if configuration.method == "DOT":
        overlap = np.abs(
            eigenvectors[:, :, 5 - configuration.eigenvector]
            @ steering_vectors.conj()
        )
        return np.exp(-np.abs(np.arccos(np.around(overlap, 12))))

    if configuration.method == "MUSIC":
        noise = eigenvectors[
            :, :, : 6 - configuration.music_signal_space_dimension
        ]
        matrices = np.einsum("...ij,...kj->...ik", noise, noise.conj())
    elif configuration.method == "MVDR":
        matrices = np.linalg.pinv(covariances, rcond=1e-6, hermitian=True)
    else:
        matrices = covariances
    power = np.einsum(
        "ns,tnk,ks->ts",
        steering_vectors.conj(),
        matrices,
        steering_vectors,
        optimize=True,
    ).real
    return power if configuration.method == "BARTLETT" else 1 / power
