# Copyright (C) 2022 The TwistPy Developers
"""Surface wave dispersion analysis for multicomponent arrays."""

from functools import lru_cache
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import pinvh
from scipy.signal import find_peaks
from scipy.spatial.distance import pdist

from twistpy._grid import grid_axis
from twistpy._log import report
from twistpy.array_processing import (
    MAXIMUM_TIME_SHIFT,
    MultiComponentBeamformingArray,
    _multitaper_spectra,
)
from twistpy.polarization.dispersion import SurfaceWaveAnalysis
from twistpy.utils import apply_filter, whitening_filter

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.axes import Axes
    from obspy.core import UTCDateTime

# Components on which the waves are recorded. The components of Rayleigh waves
# are divided into the ones that are proportional to the cosine and to the sine
# of the ellipticity angle.
LOVE = ("traN", "traE", "rotZ")
RAYLEIGH_COSINE = ("traZ", "rotN", "rotE")
RAYLEIGH_SINE = ("traN", "traE")

# Number of wave parameters: azimuth, velocity, and ellipticity angle
NUMBER_OF_PARAMETERS = {"L": 2, "R": 3}

# Relative change of the frequency for which the models are computed again
FREQUENCY_STEP = 0.005

# Largest wavelength that can be resolved in multiples of the array aperture
MAXIMUM_WAVELENGTH = 3.0

# Number of time windows whose covariance matrices are averaged for the stacked
# beam power, and stabilization of the matrix as a fraction of its mean
# eigenvalue
STACKED_WINDOWS = 50
DIAGONAL_LOADING = 0.01

# Relative value that is assigned to components that are not recorded
NOT_RECORDED = 1e6

# Minimum number of grid points of the velocity, since estimates at the limits
# are rejected
MINIMUM_GRID_SIZE = 3


def _wavelength_limits(coordinates: np.ndarray) -> tuple[float, float] | None:
    """Get the wavelengths that can be resolved from the time delays."""
    distances = pdist(coordinates)
    if distances.size == 0:
        return None
    return (
        float(2 * distances.min()),
        float(MAXIMUM_WAVELENGTH * distances.max()),
    )


def _peak(power: np.ndarray, *, periodic: bool) -> tuple[int, int, np.ndarray]:
    """Find the maximum of the beam power between the grid points.

    Parameters
    ----------
    power : :obj:`numpy.ndarray`
        Beam power of shape (N_velocity, N_azimuth)
    periodic : :obj:`bool`
        Specify whether the azimuth covers the full circle

    Returns
    -------
    i, j : :obj:`int`
        Indices of the maximum
    shift : :obj:`numpy.ndarray`
        Distance of the interpolated maximum in grid points along both axes
    """
    i, j = np.unravel_index(np.argmax(power), power.shape)
    shift = np.zeros(2)
    for axis, (values, index, wrap) in enumerate(
        ((power[:, j], i, False), (power[i], j, periodic))
    ):
        size = len(values)
        if size < MINIMUM_GRID_SIZE or (not wrap and index in {0, size - 1}):
            continue
        left, center, right = (
            values[(index + step) % size] for step in (-1, 0, 1)
        )
        curvature = left - 2 * center + right
        if curvature < 0:
            shift[axis] = 0.5 * (left - right) / curvature
    return i, j, shift


class ArrayDispersionAnalysis(SurfaceWaveAnalysis):
    r"""Surface wave dispersion estimation with multicomponent arrays.

    Estimates the parameters of Love and Rayleigh waves in many time windows
    and at different frequencies. The array can consist of three-component (3C)
    stations, six-component (6C) stations, or both (hybrid arrays).

    In each time window, the plane Love wave and the plane Rayleigh wave that
    explain the largest fraction of the recorded power are determined with
    conventional (Bartlett) beamforming. The type of the wave is the one that
    fits the data better. Since Rayleigh waves have an additional parameter,
    the ellipticity angle, the fit is compared with the Bayesian information
    criterion. No training is needed.

    .. note::
        Only the strongest wave is estimated in each time window. If there are
        several modes, use :meth:`plot_beam_power` and :meth:`modes`, since the
        statistics do not distinguish between them. Body waves are not
        modelled. Estimates at the limits of the velocity range are
        rejected, since they are usually caused by other waves.

    Example usage::

        array = MultiComponentBeamformingArray(
            name="My Array", coordinates=coordinates
        )
        array.add_data([stream_1, stream_2, stream_3])

        analysis = ArrayDispersionAnalysis(
            array,
            velocity=(100, 1500, 20),
            fmin=1.0,
            fmax=20.0,
            window={"number_of_periods": 10, "overlap": 0.5},
        )
        analysis.plot()
        print(analysis.statistics("c_r").median)

    Parameters
    ----------
    array : :obj:`~twistpy.array_processing.MultiComponentBeamformingArray`
        Array with data. The search spaces of the array are not used.
    velocity : :obj:`tuple`
        Range of the phase velocity in m/s as (min_value, max_value, increment)
    azimuth : :obj:`tuple`, default=(0, 360, 5)
        Range of the propagation azimuth in degrees as (min_value, max_value,
        increment)
    fmin : :obj:`float`, default=1.
        Minimum frequency to be considered in the analysis (in Hz)
    fmax : :obj:`float`, default=20.
        Maximum frequency to be considered in the analysis (in Hz)
    octaves : :obj:`float`, default=0.25
        Width of the frequency bands in octaves
    window : :obj:`dict`, optional
        Window parameters defined as:

        |  window = {'number_of_periods': :obj:`float`, 'overlap':
           :obj:`float`}
        |  The window extends over number_of_periods times the period at the
           center of the frequency band. The overlap needs to be at least 0
           and smaller than 1. Default: 10 periods and an overlap of 0.5.
    noise_window : :obj:`tuple` of :obj:`~obspy.core.UTCDateTime`, optional
        Start and end time of a window that only contains noise. If specified,
        noisy channels get a smaller weight, see
        :meth:`~twistpy.array_processing.MultiComponentBeamformingArray.beamforming`
    whiten : :obj:`bool`, default=True
        Flatten the average spectrum of the data before the analysis. The same
        filter is applied to all channels, such that the relative amplitudes
        and phases do not change. If the spectrum has strong peaks, their
        energy leaks into other frequency bands, since the spectra of short
        time windows have a low resolution. This leads to incorrect velocities,
        which is reduced by whitening and by longer time windows.
    verbose : :obj:`bool`, default=True
        Run in verbose mode.

    Attributes
    ----------
    parameters : :obj:`list` of :obj:`dict`
        List containing the estimated surface wave parameters at each
        frequency. The parameters for each frequency are saved in a dictionary
        with the following keys, which contain one value for each time window:

        |  'xi': Rayleigh wave ellipticity angle (degrees)

        |  'phi_r': Rayleigh wave propagation azimuth (degrees)

        |  'c_r': Rayleigh wave phase-velocity (m/s)

        |  'phi_l': Love wave propagation azimuth (degrees)

        |  'c_l': Love wave phase velocity (m/s)

        |  'wave_types': 'L', 'R', or 'Noise' if the estimate is rejected

        |  'dop': Fraction of the power that is explained by the wave
    f : :obj:`list` of :obj:`float`
        Frequency vector for parameters.
    wavelength_limits : :obj:`tuple` of :obj:`float`
        Approximate range of wavelengths (in m) that can be resolved from the
        time delays between the stations: twice the smallest distance between
        two stations and three times the largest one. Outside of this range,
        which is marked in the plots, the results rely on the polarization.
        None for a single station.
    velocity : :obj:`numpy.ndarray`
        Phase velocities (in m/s) that belong to beam_power
    beam_power : :obj:`dict` of :obj:`numpy.ndarray`
        Beam power of Love ('L') and Rayleigh waves ('R') as a function of the
        frequency and the velocity, see :meth:`plot_beam_power`
    """

    _quality = "Explained fraction of power"
    _dop_min = 0.5

    def __init__(  # noqa: PLR0913
        self,
        array: MultiComponentBeamformingArray,
        *,
        velocity: tuple[float, float, float],
        azimuth: tuple[float, float, float] = (0, 360, 5),
        fmin: float = 1.0,
        fmax: float = 20.0,
        octaves: float = 0.25,
        window: dict | None = None,
        noise_window: tuple[UTCDateTime, UTCDateTime] | None = None,
        whiten: bool = True,
        verbose: bool = True,
    ) -> None:
        if window is None:
            window = {"number_of_periods": 10, "overlap": 0.5}
        self._overlap = window["overlap"]
        self._number_of_periods = window["number_of_periods"]
        self._velocity = grid_axis(velocity)
        self._azimuth = grid_axis(azimuth)
        full_circle = 360.0
        if np.isclose(self._azimuth[-1] - self._azimuth[0], full_circle):
            self._azimuth = self._azimuth[:-1]
        self._periodic = np.isclose(len(self._azimuth) * azimuth[2], 360.0)
        self._set_frequency_bands(fmin, fmax, octaves)
        self._check(array)
        self.wavelength_limits = _wavelength_limits(array.coordinates)

        rate = array.data[0].stats.sampling_rate
        start = max(trace.stats.starttime for trace in array.data)
        end = min(trace.stats.endtime for trace in array.data)
        # The tolerance accounts for small differences of the sampling times
        npts = int((end - start) * rate + MAXIMUM_TIME_SHIFT) + 1
        data = array._window(start, npts)  # noqa: SLF001
        noise = None
        if noise_window is not None:
            noise = array._window(  # noqa: SLF001
                noise_window[0],
                int((noise_window[1] - noise_window[0]) * rate),
            )

        # Data gaps can only be found before the filter is applied
        gaps = data
        if whiten:
            response = whitening_filter(
                data,
                rate,
                (self.f_lower[-1], self.f_higher[0]),
                int(self._number_of_periods * rate / self.f[-1]),
            )
            data = apply_filter(data, response, rate)
            if noise is not None:
                noise = apply_filter(noise, response, rate)

        self.velocity = self._velocity
        self.beam_power = {
            wave_type: np.full((len(self.f), len(self._velocity)), np.nan)
            for wave_type in NUMBER_OF_PARAMETERS
        }
        self.parameters = []
        for i, f in enumerate(self.f):
            report(
                "Estimating surface wave parameters at frequency "
                f"f = {f: 0.2f} Hz. "
                f"Frequency step {i + 1} out of {len(self.f)}.",
                verbose=verbose,
            )
            self.parameters.append(self._analyze(array, data, gaps, noise, i))

    def _check(self, array: MultiComponentBeamformingArray) -> None:
        """Check the input."""
        if not array.channels:
            msg = f"There is no data attached to the array '{array.name}' yet!"
            raise ValueError(msg)
        if array.N == 1 and not any(
            name.startswith("rot") for _, name in array.channels
        ):
            msg = (
                "The velocity can only be estimated with several stations or "
                "with rotational components!"
            )
            raise ValueError(msg)
        if not 0 <= self._overlap < 1:
            msg = "The overlap must be at least 0 and smaller than 1!"
            raise ValueError(msg)
        if len(self._velocity) < MINIMUM_GRID_SIZE:
            msg = "The velocity range must contain at least three values!"
            raise ValueError(msg)
        nyquist = array.data[0].stats.sampling_rate / 2
        if not self.f or self.f_higher[0] > nyquist:
            msg = (
                "The frequency bands must not be empty and not exceed the "
                f"Nyquist frequency ({nyquist} Hz)!"
            )
            raise ValueError(msg)

    def _analyze(
        self,
        array: MultiComponentBeamformingArray,
        data: np.ndarray,
        gaps: np.ndarray,
        noise: np.ndarray | None,
        index: int,
    ) -> dict[str, np.ndarray]:
        """Estimate the wave parameters in all windows of a frequency band."""
        rate = array.data[0].stats.sampling_rate
        npts, starts = self._time_windows(data, rate, self.f[index])
        # Number of independent values of the spectrum in the frequency band
        bandwidth = (self.f_higher[index] - self.f_lower[index]) * npts / rate
        estimates = {
            name: np.full(len(starts), np.nan)
            for name in ("xi", "phi_r", "c_r", "phi_l", "c_l")
        }
        estimates["wave_types"] = np.full(len(starts), "Noise", dtype=object)
        estimates["dop"] = np.zeros(len(starts))

        @lru_cache(maxsize=32)
        def models(step: int) -> dict[str, np.ndarray]:
            return self._models(array, np.exp(step * FREQUENCY_STEP))

        stack = []
        beams = []
        for i, covariance, frequency, weights in self._covariances(
            array, data, gaps, noise, index
        ):
            result = self._estimate(
                covariance,
                weights,
                models(round(np.log(frequency) / FREQUENCY_STEP)),
                max(1.0, bandwidth),
            )
            for name, value in result.items():
                estimates[name][i] = value
            stack.append(
                (
                    covariance
                    / np.outer(weights, weights)
                    / np.trace(covariance).real,
                    frequency,
                    weights,
                )
            )
            if len(stack) == STACKED_WINDOWS:
                beams.append(self._stacked_power(array, stack))
                stack = []
        # The remaining windows are only used if there are enough of them
        if len(stack) >= STACKED_WINDOWS / 2 or (stack and not beams):
            beams.append(self._stacked_power(array, stack))
        for wave_type, power in self.beam_power.items():
            if beams:
                power[index] = np.mean(
                    [beam[wave_type] for beam in beams], axis=0
                )
        return estimates

    def _time_windows(
        self, data: np.ndarray, rate: float, f: float
    ) -> tuple[int, np.ndarray]:
        """Get the length and the first samples of the time windows."""
        npts = int(self._number_of_periods * rate / f)
        step = max(1, int(npts * (1 - self._overlap)))
        starts = np.arange(0, data.shape[1] - npts + 1, step)
        if starts.size == 0:
            msg = f"The data is shorter than the time window at {f:.3g} Hz!"
            raise ValueError(msg)
        return npts, starts

    def _covariances(
        self,
        array: MultiComponentBeamformingArray,
        data: np.ndarray,
        gaps: np.ndarray,
        noise: np.ndarray | None,
        index: int,
    ) -> Iterator[tuple[int, np.ndarray, float, np.ndarray]]:
        """Compute the covariance matrices of all windows without gaps.

        Gaps are windows in which one of the traces in 'gaps', i.e. the data
        before whitening, is constant or not finite.
        Yields the index of the window, the covariance matrix, its mean
        frequency, and the weights of the channels.
        """
        rate = array.data[0].stats.sampling_rate
        band = (self.f_lower[index], self.f_higher[index])
        npts, starts = self._time_windows(data, rate, self.f[index])
        noise_level = None
        if noise is not None:
            noise_level = array._noise_level(noise, 2.0, band)  # noqa: SLF001
        for i, start in enumerate(starts):
            original = gaps[:, start : start + npts]
            if (
                np.isfinite(original).all()
                and (np.ptp(original, axis=1) > 0).all()
            ):
                yield (
                    i,
                    *array._covariance(  # noqa: SLF001
                        _multitaper_spectra(
                            data[:, start : start + npts], 2.0, band, rate
                        ),
                        noise_level,
                    ),
                )

    def _models(
        self, array: MultiComponentBeamformingArray, frequency: float
    ) -> dict[str, np.ndarray]:
        """Compute the steering vectors of all velocities and azimuths.

        The Rayleigh wave with an ellipticity angle xi is the sum of the two
        vectors 'R_cosine' and 'R_sine' multiplied by cos(xi) and sin(xi).
        """
        velocity, azimuth = (
            values.ravel()
            for values in np.meshgrid(
                self._velocity, self._azimuth, indexing="ij"
            )
        )
        parameters = {"velocity": velocity, "azimuth": azimuth}
        names = [name for _, name in array.channels]

        def vectors(
            components: tuple[str, ...],
            wave_type: str,
            **ellipticity: float,
        ) -> np.ndarray:
            channels = np.isin(names, components)
            return array.compute_steering_vectors(
                wave_type, frequency, **parameters, **ellipticity
            )[:, channels].astype(np.complex64)

        # Undo the normalization of the six-component polarization, such that
        # the vertical and the horizontal motion have the same amplitude
        amplitude = np.sqrt(1 + (array.scaling_velocity / velocity) ** 2)
        return {
            "L": vectors(LOVE, "L"),
            "R_cosine": vectors(RAYLEIGH_COSINE, "R", ellipticity=0.0)
            * amplitude[:, np.newaxis].astype(np.float32),
            "R_sine": vectors(RAYLEIGH_SINE, "R", ellipticity=90.0),
            "channels": {
                "L": np.isin(names, LOVE),
                "R_cosine": np.isin(names, RAYLEIGH_COSINE),
                "R_sine": np.isin(names, RAYLEIGH_SINE),
            },
        }

    def _estimate(
        self,
        covariance: np.ndarray,
        weights: np.ndarray,
        models: dict[str, np.ndarray],
        number_of_snapshots: float,
    ) -> dict[str, float | str]:
        """Find the surface wave that explains the data best."""
        matrix = covariance * np.outer(weights, weights)
        love, cosine, sine, mixed, norm = self._project(
            matrix, weights, models, missing=0.0
        )
        total = np.trace(covariance).real
        # The best ellipticity angle follows from the largest eigenvalue of the
        # real 2x2 matrix [[cosine, mixed], [mixed, sine]]
        fits = {
            "L": love,
            "R": (cosine + sine) / 2 + np.hypot((cosine - sine) / 2, mixed),
        }

        # Bayesian information criterion of the best wave of each type
        shape = (len(self._velocity), len(self._azimuth))
        size = 2 * number_of_snapshots * len(weights)
        criterion = {
            wave_type: size
            * np.log(max(1 - np.max(fit) / total, np.finfo(float).eps))
            + NUMBER_OF_PARAMETERS[wave_type] * np.log(size)
            for wave_type, fit in fits.items()
        }
        wave_type = min(criterion, key=criterion.get)
        i, j, shift = _peak(
            fits[wave_type].reshape(shape), periodic=self._periodic
        )
        explained = float(np.max(fits[wave_type]) / total)
        if i in {0, shape[0] - 1}:
            return {"dop": explained}
        velocity = self._velocity[i] + shift[0] * (
            self._velocity[1] - self._velocity[0]
        )
        azimuth = self._azimuth[j]
        if len(self._azimuth) > 1:
            azimuth += shift[1] * (self._azimuth[1] - self._azimuth[0])
        suffix = wave_type.lower()
        result = {
            "wave_types": wave_type,
            "dop": explained,
            "c_" + suffix: velocity,
            "phi_" + suffix: azimuth % 360,
        }
        if wave_type == "R" and models["channels"]["R_sine"].any():
            best = np.ravel_multi_index((i, j), shape)
            angle = 0.5 * np.arctan2(
                2 * mixed[best], cosine[best] - sine[best]
            )
            result["xi"] = np.degrees(
                np.arctan2(
                    np.sin(angle) / np.sqrt(norm["R_sine"][best]),
                    np.cos(angle) / np.sqrt(norm["R_cosine"][best]),
                )
            )
        return result

    @staticmethod
    def _project(
        matrix: np.ndarray,
        weights: np.ndarray,
        models: dict[str, np.ndarray],
        *,
        missing: float,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, np.ndarray],
    ]:
        """Compute the quadratic form of a matrix for all normalized models.

        The quadratic form of a Love wave is a single value. The one of a
        Rayleigh wave is described by the elements (cosine, sine, mixed) of a
        real 2x2 matrix, since it depends on the ellipticity angle. The squared
        norms of the weighted models are returned as well. Waves that do not
        lead to any motion on the components get the value 'missing'.
        """
        channels = models["channels"]
        matrix = matrix.astype(np.complex64)
        products, forms, norm = {}, {}, {}
        for name, selected in channels.items():
            vectors = models[name]
            products[name] = vectors.conj() @ matrix[selected]
            norm[name] = (np.abs(vectors) ** 2) @ weights[selected] ** 2
            form = np.einsum(
                "ij,ij->i", products[name][:, selected], vectors
            ).real
            forms[name] = np.divide(
                form,
                norm[name],
                out=np.full(len(form), missing),
                where=norm[name] > 0,
            )
        scale = np.sqrt(norm["R_cosine"] * norm["R_sine"])
        mixed = np.einsum(
            "ij,ij->i",
            products["R_cosine"][:, channels["R_sine"]],
            models["R_sine"],
        ).real
        mixed = np.divide(
            mixed, scale, out=np.zeros(len(mixed)), where=scale > 0
        )
        return forms["L"], forms["R_cosine"], forms["R_sine"], mixed, norm

    def _stacked_power(
        self,
        array: MultiComponentBeamformingArray,
        stack: list[tuple[np.ndarray, float, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        """Compute the high-resolution (MVDR) beam power of several windows.

        The largest beam power among all azimuths and ellipticity angles is
        returned for each velocity.
        """
        covariances, frequencies, all_weights = zip(*stack, strict=True)
        weights = np.mean(all_weights, axis=0)
        covariance = np.mean(covariances, axis=0) * np.outer(weights, weights)
        size = len(weights)
        inverse = pinvh(
            covariance
            + DIAGONAL_LOADING
            * np.trace(covariance).real
            / size
            * np.eye(size)
        )
        love, cosine, sine, mixed, _ = self._project(
            inverse * np.outer(weights, weights),
            weights,
            self._models(array, np.mean(frequencies)),
            missing=NOT_RECORDED * np.trace(inverse).real,
        )
        rayleigh = (cosine + sine) / 2 - np.hypot((cosine - sine) / 2, mixed)
        shape = (len(self._velocity), len(self._azimuth))
        return {
            "L": (1 / love).reshape(shape).max(axis=1),
            "R": (1 / rayleigh).reshape(shape).max(axis=1),
        }

    def modes(
        self,
        wave_type: str,
        *,
        number_of_modes: int = 2,
        prominence: float = 0.05,
    ) -> np.ndarray:
        r"""Pick the velocities of several modes from the stacked beam power.

        The modes are the most prominent maxima of the beam power at each
        frequency, see :meth:`plot_beam_power`. They are sorted by their
        velocity. If a mode is missing at some frequencies, the values in a
        column can belong to different modes.

        Parameters
        ----------
        wave_type : :obj:`str`
            Wave type, either 'L' (Love) or 'R' (Rayleigh)
        number_of_modes : :obj:`int`, default=2
            Maximum number of modes at each frequency
        prominence : :obj:`float`, default=0.05
            Minimum height of a maximum above its surroundings, as a fraction
            of the range of the beam power of both wave types at each
            frequency. Low values
            increase the risk of picking side lobes of the array.

        Returns
        -------
        velocities : :obj:`numpy.ndarray`
            Phase velocities in m/s of shape (N_frequencies, number_of_modes),
            NaN if there are fewer maxima
        """
        if wave_type not in self.beam_power:
            msg = f"Invalid wave type: {wave_type}! Must be 'L' or 'R'."
            raise ValueError(msg)
        velocities = np.full((len(self.f), number_of_modes), np.nan)
        for i, power in enumerate(self._normalized_power(wave_type)):
            if np.isnan(power).any():
                continue
            peaks, properties = find_peaks(power, prominence=prominence)
            strongest = np.argsort(properties["prominences"])[::-1]
            peaks = np.sort(peaks[strongest[:number_of_modes]])
            velocities[i, : len(peaks)] = self.velocity[peaks]
        return velocities

    def _normalized_power(self, wave_type: str) -> np.ndarray:
        """Scale the beam power at each frequency to values from 0 to 1.

        Love and Rayleigh waves are scaled together, such that a wave type that
        does not occur has low values.
        """
        both = np.hstack(list(self.beam_power.values()))
        lowest = both.min(axis=1, keepdims=True)
        with np.errstate(invalid="ignore"):
            return (self.beam_power[wave_type] - lowest) / np.ptp(
                both, axis=1, keepdims=True
            )

    def plot_beam_power(
        self,
        *,
        number_of_modes: int = 2,
        prominence: float = 0.05,
        show: bool = True,
    ) -> None:
        r"""Plot the stacked beam power against frequency and velocity.

        In contrast to :meth:`plot`, which only shows the strongest wave in
        each time window, weaker waves are visible as well, for example higher
        modes. The covariance matrices of 50 subsequent time windows are
        averaged, and high-resolution (MVDR) beamforming is applied to the
        result. The largest value among all azimuths and ellipticity angles is
        shown, averaged over the entire recording. At each frequency, it is
        scaled to the same range for both wave types together.

        The averaging is necessary to separate the modes, since waves from a
        single source are correlated with each other. Sources at different
        distances from the array are needed for this.

        Modes can only be separated if the array is large enough. The side
        lobes of an array can look like additional modes, especially for
        wavelengths below the shortest one that is marked in the plot.

        Parameters
        ----------
        number_of_modes : :obj:`int`, default=2
            Maximum number of modes that are marked, see :meth:`modes`
        prominence : :obj:`float`, default=0.05
            Minimum prominence of the modes, see :meth:`modes`
        show : :obj:`bool`, default=True
            If True, show the plot interactively after plotting.
        """
        fig, axes = plt.subplots(
            1, 2, sharey=True, figsize=(12, 5), layout="constrained"
        )
        for ax, wave_type, title in zip(
            axes, ("L", "R"), ("Love", "Rayleigh"), strict=True
        ):
            image = ax.pcolormesh(
                self.f,
                self.velocity,
                self._normalized_power(wave_type).T,
                cmap="magma",
                shading="nearest",
            )
            velocities = self.modes(
                wave_type,
                number_of_modes=number_of_modes,
                prominence=prominence,
            )
            ax.plot(self.f, velocities, "o", color="cyan", ms=4)
            self._plot_resolution(ax)
            ax.set_ylim(self.velocity[0], self.velocity[-1])
            ax.set_xlabel("Frequency (Hz)")
            ax.set_title(title)
        axes[0].set_ylabel("Phase velocity (m/s)")
        fig.colorbar(image, ax=axes, label="Normalized beam power")
        if show:
            plt.show()

    def _plot_resolution(self, ax: Axes) -> None:
        """Plot the velocities that belong to the wavelength limits."""
        if self.wavelength_limits is None:
            return
        limits = ax.get_xlim()
        f = np.linspace(self.f_lower[-1], self.f_higher[0], 200)
        for wavelength, label in zip(
            self.wavelength_limits,
            ("Shortest wavelength", "Longest wavelength"),
            strict=True,
        ):
            ax.plot(
                f,
                wavelength * f,
                "--" if label.startswith("Short") else "-.",
                color="lime",
                lw=1,
                label=label,
            )
        ax.set_xlim(limits)
