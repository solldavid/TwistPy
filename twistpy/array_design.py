# Copyright (C) 2022 The TwistPy Developers
"""Design of multicomponent arrays for surface waves."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label, maximum_filter

from twistpy.array_dispersion import _wavelength_limits
from twistpy.array_processing import (
    COMPONENTS,
    MINIMUM_AMPLITUDE,
    MultiComponentBeamformingArray,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes

# Components of the common station types
STATION_TYPES = {"3C": COMPONENTS[:3], "6C": COMPONENTS}

# Wave parameters of each wave type
PARAMETERS = {
    "L": ("velocity", "azimuth"),
    "R": ("velocity", "azimuth", "ellipticity"),
}

# Step (relative or in radians) for the derivatives of the wave parameters
STEP = 1e-5

# A parameter cannot be estimated if the information about it is below this
# value, or below this fraction after accounting for the other parameters
MINIMUM_INFORMATION = 1e-14
MINIMUM_FRACTION = 1e-8

# Two maxima belong to the same lobe if the response between them does not
# drop below this fraction of the smaller one
SAME_LOBE = 0.98

# Radius around a slowness of zero that is not used to find side lobes, as the
# number of grid points
CENTRAL_GAP = 4

COORDINATE_DIMENSIONS = 3
HALF_POWER = 0.5


@dataclass(frozen=True)
class ArrayResponse:
    """Response of an array to a plane surface wave.

    Attributes
    ----------
    wave_type : :obj:`str`
        Type of the wave, either 'L' (Love) or 'R' (Rayleigh)
    frequency : :obj:`float`
        Frequency in Hz
    velocity : :obj:`float`
        Phase velocity of the wave in m/s
    azimuth : :obj:`float`
        Propagation azimuth of the wave in degrees
    slowness : :obj:`~numpy.ndarray`
        Tested horizontal slownesses in s/m, which are the same for the North
        and the East component
    power : :obj:`~numpy.ndarray`
        Beam power with values from 0 to 1 and the shape (N_slowness,
        N_slowness). The North component of the slowness changes along the
        first axis and the East component along the second one. The values are
        NaN for velocities below the smallest one that is tested.
    """

    wave_type: str
    frequency: float
    velocity: float
    azimuth: float
    slowness: np.ndarray
    power: np.ndarray

    def _wave(self) -> tuple[float, float]:
        """Get the slowness of the wave (North, East)."""
        phi = np.radians(self.azimuth)
        return np.cos(phi) / self.velocity, np.sin(phi) / self.velocity

    def sidelobe_level(self) -> float:
        """Get the height of the largest side lobe.

        Returns
        -------
        level : :obj:`float`
            Beam power of the largest side lobe relative to the main lobe. For
            values close to 1, the velocity and the direction of the wave are
            ambiguous. The value is 0 if there are no side lobes within the
            range of tested slownesses.
        """
        true = tuple(
            int(np.argmin(np.abs(self.slowness - value)))
            for value in self._wave()
        )
        power = np.nan_to_num(self.power)
        # The direction is not defined at the center. Without this gap, waves
        # from opposite directions would belong to the same lobe.
        step = self.slowness[1] - self.slowness[0]
        gap = min(CENTRAL_GAP * step, 0.5 / self.velocity)
        power[np.hypot(*np.meshgrid(self.slowness, self.slowness)) < gap] = 0.0
        peaks = (power == maximum_filter(power, size=3)) & (power > 0)
        for level in np.sort(power[peaks])[::-1]:
            lobes, _ = label(
                power >= SAME_LOBE * min(level, power[true]),
                structure=np.ones((3, 3)),
            )
            if (lobes[peaks & (power == level)] != lobes[true]).any():
                return float(level)
        return 0.0

    def plot(self, ax: Axes | None = None, *, show: bool = True) -> Axes:
        """Plot the response against the horizontal slowness.

        The cross marks the true wave, and the white line the area in which the
        beam power is larger than one half.

        Parameters
        ----------
        ax : :obj:`~matplotlib.axes.Axes`, optional
            Axes for the plot. By default, a new figure is created.
        show : :obj:`bool`, default=True
            If True, show the plot interactively after plotting.

        Returns
        -------
        ax : :obj:`~matplotlib.axes.Axes`
            Axes that contain the plot
        """
        if ax is None:
            _, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        # Plot the slowness in s/km
        slowness = 1e3 * self.slowness
        image = ax.pcolormesh(
            slowness,
            slowness,
            self.power,
            cmap="magma",
            vmin=0,
            vmax=1,
            shading="nearest",
            rasterized=True,
        )
        ax.contour(
            slowness,
            slowness,
            self.power,
            levels=[HALF_POWER],
            colors="white",
            linewidths=1,
        )
        north, east = self._wave()
        ax.plot(1e3 * east, 1e3 * north, "x", color="cyan", ms=8, mew=2)
        ax.set_aspect("equal")
        ax.set_xlabel("Slowness East (s/km)")
        ax.set_ylabel("Slowness North (s/km)")
        wave = {"L": "Love", "R": "Rayleigh"}[self.wave_type]
        ax.set_title(f"{wave} wave at {self.frequency:g} Hz")
        ax.figure.colorbar(image, ax=ax, label="Beam power")
        if show:
            plt.show()
        return ax


class ArrayDesign:
    r"""Predict how well an array can measure Love and Rayleigh waves.

    Use this class to compare different array layouts before the stations are
    installed. No data is needed. The stations can be three-component (3C)
    stations, six-component (6C) stations, or both (hybrid arrays), and the
    predictions include the time delays between the stations as well as the
    polarization of the waves.

    Two effects limit the range of useful frequencies:

    - At low frequencies, the wavelength is much longer than the array, and
      the time delays become too small to be measured. :meth:`precision`
      yields the smallest possible errors of the wave parameters.
    - At high frequencies, the wavelength is shorter than the distance between
      the stations, and the velocity becomes ambiguous (spatial aliasing).
      This is visible as side lobes in the :meth:`response`.

    Side lobes can also occur at low frequencies: the horizontal motion of a
    wave is similar to the one of a wave that propagates in the opposite
    direction, and small time delays cannot distinguish between them.

    Example usage::

        design = ArrayDesign(
            coordinates,
            components=["6C", "3C", "3C", "3C"],
            scaling_velocity=500.0,
        )
        design.plot_layout()
        design.response("R", frequency=5.0, velocity=400.0).plot()
        errors = design.precision(
            "R", frequency=[1, 2, 5], velocity=[800, 600, 400], snr=10
        )
        print(errors["velocity"])

    Parameters
    ----------
    coordinates : :obj:`~numpy.ndarray`
        Coordinates (North, East, Up) of each station in meters as an array of
        dimensions (Nx3), with N being the number of stations
    components : :obj:`str` or :obj:`list`, default='3C'
        Type of the stations, either '3C' or '6C', or a list with one entry for
        each station. An entry can also be a list of components (traN, traE,
        traZ, rotN, rotE, or rotZ), for example ['traZ'] for a vertical
        sensor.
    scaling_velocity : :obj:`float`, default=1.
        Scaling velocity (in m/s) by which the translational components are
        divided. The noise of all channels is assumed to be equal afterwards.
        To predict the errors correctly, set it to the noise level of the
        translational components (e.g., in m/s²) divided by the one of the
        rotational components (e.g., in rad/s). Only relevant if there are
        rotational components.

    Attributes
    ----------
    N : :obj:`int`
        Number of stations in the array.
    channels : :obj:`list` of :obj:`tuple`
        Index of the station and name of the component of each channel
    wavelength_limits : :obj:`tuple` of :obj:`float`
        Approximate range of wavelengths (in m) that can be resolved from the
        time delays between the stations: twice the smallest distance between
        two stations and three times the largest one. None for a single
        station.
    """

    def __init__(
        self,
        coordinates: np.ndarray,
        components: str | Sequence[str | Sequence[str]] = "3C",
        scaling_velocity: float = 1.0,
    ) -> None:
        self.coordinates = np.atleast_2d(np.asarray(coordinates, dtype=float))
        if self.coordinates.shape[1:] != (COORDINATE_DIMENSIONS,):
            msg = "The coordinates must have the shape (N_stations, 3)!"
            raise ValueError(msg)
        if not scaling_velocity > 0:
            msg = "The scaling velocity must be positive!"
            raise ValueError(msg)
        self.N: int = len(self.coordinates)
        self.scaling_velocity = scaling_velocity
        if isinstance(components, str):
            components = [components] * self.N
        if len(components) != self.N:
            msg = (
                f"Number of entries in components ({len(components)}) does "
                f"not agree with number of stations ({self.N})!"
            )
            raise ValueError(msg)
        self.channels: list[tuple[int, str]] = []
        for station, entry in enumerate(components):
            names = (
                STATION_TYPES.get(entry, ())
                if isinstance(entry, str)
                else tuple(entry)
            )
            if (
                not names
                or len(set(names)) != len(names)
                or not set(names) <= set(COMPONENTS)
            ):
                msg = (
                    f"Invalid components {entry} of station {station}! Must "
                    f"be one of {list(STATION_TYPES)} or a list that contains "
                    f"each of {list(COMPONENTS)} at most once."
                )
                raise ValueError(msg)
            self.channels.extend((station, name) for name in names)
        self.wavelength_limits = _wavelength_limits(self.coordinates)
        self._array = self._model(self.coordinates, self.channels)
        self._station = self._model(
            self.coordinates[:1], [(0, name) for name in COMPONENTS]
        )

    def _model(
        self, coordinates: np.ndarray, channels: list[tuple[int, str]]
    ) -> MultiComponentBeamformingArray:
        """Create an array without data to compute the steering vectors."""
        array = MultiComponentBeamformingArray(
            coordinates=coordinates, scaling_velocity=self.scaling_velocity
        )
        array.channels = channels
        return array

    def _vectors(
        self, wave_type: str, frequency: float, **parameters: np.ndarray
    ) -> np.ndarray:
        """Compute steering vectors for a translational amplitude of one."""
        vectors = self._array.compute_steering_vectors(
            wave_type, frequency, **parameters
        )
        translation = self._station.compute_steering_vectors(
            wave_type, frequency, **parameters
        )[:, : len(STATION_TYPES["3C"])]
        return vectors / np.linalg.norm(translation, axis=1, keepdims=True)

    def response(  # noqa: PLR0913
        self,
        wave_type: str,
        *,
        frequency: float,
        velocity: float,
        azimuth: float = 0.0,
        ellipticity: float = -40.0,
        minimum_velocity: float | None = None,
        number_of_points: int = 150,
    ) -> ArrayResponse:
        """Compute the beam power for a wave with known parameters.

        The wave is compared with waves of the same type that have a different
        velocity and direction (conventional beamforming). For Rayleigh waves,
        the ellipticity angle that fits best is used for each of them, since it
        is usually unknown. The response contains the polarization. To only
        consider the time delays, use an array with components=[['traZ']] * N
        and a Rayleigh wave.

        Parameters
        ----------
        wave_type : :obj:`str`
            Wave type, either 'L' (Love) or 'R' (Rayleigh)
        frequency : :obj:`float`
            Frequency in Hz
        velocity : :obj:`float`
            Phase velocity of the wave in m/s
        azimuth : :obj:`float`, default=0.
            Propagation azimuth of the wave in degrees, clockwise from North
        ellipticity : :obj:`float`, default=-40.
            Ellipticity angle of the wave in degrees, only used for Rayleigh
            waves
        minimum_velocity : :obj:`float`, optional
            Smallest velocity that is tested. The number and the height of the
            side lobes depend on it, so use the smallest velocity that you
            would search for in the data. Default: half of the velocity.
        number_of_points : :obj:`int`, default=150
            Number of tested slownesses along both horizontal directions

        Returns
        -------
        response : :obj:`ArrayResponse`
            Response of the array
        """
        self._check(wave_type, frequency, velocity)
        if minimum_velocity is None:
            minimum_velocity = velocity / 2
        if not 0 < minimum_velocity < velocity:
            msg = "The minimum velocity must be between 0 and the velocity!"
            raise ValueError(msg)
        # An even number of points avoids an infinite velocity at the center
        slowness = np.linspace(-1, 1, 2 * (number_of_points // 2))
        slowness = slowness / minimum_velocity
        north, east = (
            values.ravel()
            for values in np.meshgrid(slowness, slowness, indexing="ij")
        )
        extra = {} if wave_type == "L" else {"ellipticity": ellipticity}
        true = self._vectors(
            wave_type, frequency, velocity=velocity, azimuth=azimuth, **extra
        )[0]
        tested = {
            "velocity": 1 / np.hypot(north, east),
            "azimuth": np.degrees(np.arctan2(east, north)),
        }
        if wave_type == "L":
            power = _fit(true, self._vectors("L", frequency, **tested))
        else:
            power = _fit(
                true,
                *(
                    self._vectors(
                        "R",
                        frequency,
                        ellipticity=np.full(north.size, angle),
                        **tested,
                    )
                    for angle in (0.0, 90.0)
                ),
            )
        # The corners of the grid belong to velocities that are too small
        power[np.hypot(north, east) > 1 / minimum_velocity] = np.nan
        return ArrayResponse(
            wave_type,
            frequency,
            velocity,
            azimuth,
            slowness,
            power.reshape(len(slowness), -1),
        )

    def precision(  # noqa: PLR0913
        self,
        wave_type: str,
        *,
        frequency: float | np.ndarray,
        velocity: float | np.ndarray,
        azimuth: float | np.ndarray | None = None,
        ellipticity: float | np.ndarray = -40.0,
        snr: float | np.ndarray = 10.0,
        snapshots: float | np.ndarray = 1.0,
    ) -> dict[str, np.ndarray]:
        r"""Compute the smallest possible errors of the wave parameters.

        The errors are standard deviations that are obtained from the
        Cramér-Rao bound. No unbiased method can be more precise. All
        parameters, including the amplitude and the phase of the wave, are
        assumed to be unknown.

        .. note::
            This is the best case: a single plane wave and noise that is
            independent between all channels. In field data, errors are larger
            if several waves arrive at the same time, or if the stations have
            different site effects. Ambiguities due to spatial aliasing are
            not included either, see :meth:`ArrayResponse.sidelobe_level`.

        The frequency, velocity, ellipticity, snr, and snapshots can be arrays
        that belong together, for example to evaluate a dispersion curve.

        Parameters
        ----------
        wave_type : :obj:`str`
            Wave type, either 'L' (Love) or 'R' (Rayleigh)
        frequency : :obj:`float` or :obj:`~numpy.ndarray`
            Frequency in Hz
        velocity : :obj:`float` or :obj:`~numpy.ndarray`
            Expected phase velocity in m/s
        azimuth : :obj:`float` or :obj:`~numpy.ndarray`, optional
            Propagation azimuths in degrees. The root-mean-square error of all
            azimuths is returned. By default, all directions are used in steps
            of 10 degrees.
        ellipticity : :obj:`float` or :obj:`~numpy.ndarray`, default=-40.
            Expected ellipticity angle in degrees, only used for Rayleigh waves
        snr : :obj:`float` or :obj:`~numpy.ndarray`, default=10.
            Amplitude of the translational motion at a station (vector sum of
            the three components) divided by the standard deviation of the
            noise at one translational channel, both at the given frequency
        snapshots : :obj:`float` or :obj:`~numpy.ndarray`, default=1.
            Number of independent measurements of the wave, which is about the
            length of the time window (in s) times the bandwidth (in Hz). The
            errors decrease with the square root of this number.

        Returns
        -------
        errors : :obj:`dict` of :obj:`~numpy.ndarray`
            Standard deviations with the keys 'velocity' (in m/s), 'azimuth'
            (in degrees), and, for Rayleigh waves, 'ellipticity' (in degrees).
            They are infinite if the parameter cannot be measured.
        """
        self._check(wave_type, frequency, velocity)
        if not (
            np.all(np.greater(snr, 0)) and np.all(np.greater(snapshots, 0))
        ):
            msg = "The SNR and the number of snapshots must be positive!"
            raise ValueError(msg)
        if azimuth is None:
            azimuth = np.arange(0, 360, 10)
        azimuth = np.atleast_1d(np.asarray(azimuth, dtype=float))
        values = np.broadcast_arrays(
            *(
                np.asarray(value, dtype=float)
                for value in (frequency, velocity, ellipticity, snr, snapshots)
            )
        )
        names = PARAMETERS[wave_type]
        errors = np.empty((len(names), values[0].size))
        for i, (f, v, xi, ratio, number) in enumerate(
            zip(*(value.ravel() for value in values), strict=True)
        ):
            information = self._information(wave_type, f, v, azimuth, xi)
            variance = np.mean(
                [_variance(matrix) for matrix in information], axis=0
            )
            # Convert the relative errors and radians
            units = [v, *[np.degrees(1.0)] * (len(names) - 1)]
            errors[:, i] = (
                np.sqrt(variance) * units / (ratio * np.sqrt(number))
            )
        return {
            name: error.reshape(values[0].shape)
            for name, error in zip(names, errors, strict=True)
        }

    def _information(
        self,
        wave_type: str,
        frequency: float,
        velocity: float,
        azimuth: np.ndarray,
        ellipticity: float,
    ) -> np.ndarray:
        """Compute the Fisher information matrix for each azimuth.

        It belongs to the logarithm of the velocity and to the angles in
        radians, with a signal-to-noise ratio of one.
        """
        names = PARAMETERS[wave_type]
        center = {
            "velocity": np.full(azimuth.size, velocity),
            "azimuth": azimuth,
            "ellipticity": np.full(azimuth.size, ellipticity),
        }
        steps = {
            "velocity": velocity * STEP,
            "azimuth": np.degrees(STEP),
            "ellipticity": np.degrees(STEP),
        }

        def vectors(shifted: str = "", sign: int = 0) -> np.ndarray:
            return self._vectors(
                wave_type,
                frequency,
                **{
                    name: center[name]
                    + (sign * steps[name] if name == shifted else 0.0)
                    for name in names
                },
            )

        wave = vectors()
        derivatives = np.stack(
            [
                (vectors(name, 1) - vectors(name, -1)) / (2 * STEP)
                for name in names
            ],
            axis=1,
        )
        # Changes that are proportional to the wave itself cannot be
        # distinguished from a different amplitude or phase
        power = np.sum(np.abs(wave) ** 2, axis=1)
        power[power < MINIMUM_AMPLITUDE**2] = np.inf
        projection = np.einsum("ac,apc->ap", wave.conj(), derivatives)
        derivatives = (
            derivatives
            - (projection / power[:, np.newaxis])[..., np.newaxis]
            * wave[:, np.newaxis]
        )
        return (
            2 * np.einsum("apc,aqc->apq", derivatives.conj(), derivatives).real
        )

    @staticmethod
    def _check(
        wave_type: str,
        frequency: float | np.ndarray,
        velocity: float | np.ndarray,
    ) -> None:
        """Check the parameters of the wave."""
        if wave_type not in PARAMETERS:
            msg = (
                f"Invalid wave type specified: {wave_type}! Must be one of "
                f"{list(PARAMETERS)}"
            )
            raise ValueError(msg)
        if not (
            np.all(np.greater(frequency, 0))
            and np.all(np.greater(velocity, 0))
        ):
            msg = "The frequency and the velocity must be positive!"
            raise ValueError(msg)

    def plot_layout(
        self, ax: Axes | None = None, *, show: bool = True
    ) -> Axes:
        """Plot a map of the stations.

        Parameters
        ----------
        ax : :obj:`~matplotlib.axes.Axes`, optional
            Axes for the plot. By default, a new figure is created.
        show : :obj:`bool`, default=True
            If True, show the plot interactively after plotting.

        Returns
        -------
        ax : :obj:`~matplotlib.axes.Axes`
            Axes that contain the plot
        """
        if ax is None:
            _, ax = plt.subplots(figsize=(5, 5), layout="constrained")
        rotational = np.isin(
            np.arange(self.N),
            [i for i, name in self.channels if name.startswith("rot")],
        )
        for selected, marker, color, name in (
            (~rotational, "^", "tab:blue", "Translations only"),
            (rotational, "*", "tab:red", "With rotations"),
        ):
            if selected.any():
                north, east, _ = self.coordinates[selected].T
                ax.scatter(
                    east, north, s=100, marker=marker, color=color, label=name
                )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.legend()
        if show:
            plt.show()
        return ax


def _fit(wave: np.ndarray, *models: np.ndarray) -> np.ndarray:
    """Get the largest fraction of the power that is explained by the models.

    If there are two models, all linear combinations with real coefficients are
    tested. They must not have any channels in common, like the vertical and
    the horizontal motion of Rayleigh waves. Each row belongs to one model.
    """
    projections = []
    for model in models:
        norm = np.linalg.norm(model, axis=1)
        # Waves without any motion on the components are not defined
        norm[norm < MINIMUM_AMPLITUDE] = np.inf
        projections.append(model.conj() @ wave / norm)
    first, second = projections if len(models) > 1 else (projections[0], 0.0)
    # Largest eigenvalue of the real part of the 2 x 2 covariance matrix
    total = np.abs(first) ** 2 + np.abs(second) ** 2
    difference = np.abs(first) ** 2 - np.abs(second) ** 2
    mixed = 2 * np.real(first * np.conj(second))
    power = (total + np.hypot(difference, mixed)) / 2
    return power / np.linalg.norm(wave) ** 2


def _variance(information: np.ndarray) -> np.ndarray:
    """Get the variance of each parameter if all of them are unknown.

    In contrast to the inverse of the information matrix, parameters that
    cannot be estimated only affect the ones that depend on them.
    """
    diagonal = np.diag(information)
    variance = np.full(len(information), np.inf)
    # Without this selection, rounding errors affect the other parameters
    observed = diagonal > MINIMUM_INFORMATION
    for i in np.flatnonzero(observed):
        others = observed & (np.arange(len(information)) != i)
        coupling = information[i, others]
        remaining = diagonal[i] - coupling @ (
            np.linalg.pinv(
                information[np.ix_(others, others)],
                rcond=MINIMUM_FRACTION,
                hermitian=True,
            )
            @ coupling
        )
        if remaining > MINIMUM_FRACTION * diagonal[i]:
            variance[i] = 1 / remaining
    return variance
