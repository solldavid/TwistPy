# Copyright (C) 2022 The TwistPy Developers
"""Beamforming for seismic arrays."""

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from obspy.core import Stream, Trace
from scipy.fft import rfft
from scipy.linalg import pinvh
from scipy.signal.windows import dpss

from twistpy._grid import grid_axis
from twistpy._log import report
from twistpy.polarization.model import PolarizationModel6C
from twistpy.utils import apply_filter, whitening_filter

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from obspy.core import UTCDateTime

# Number of grid points for which the beam power is computed at once
CHUNK_SIZE = 2**16

# Components of a station in the order of the polarization models
COMPONENTS = ("traN", "traE", "traZ", "rotN", "rotE", "rotZ")
CHANNEL_CODE_LENGTH = 3

# Parameters that span the search space of each wave type
SEARCH_PARAMETERS = {
    "P": ("velocity", "azimuth", "inclination", "vp_to_vs"),
    "SV": ("velocity", "azimuth", "inclination", "vp_to_vs"),
    "SH": ("velocity", "azimuth", "inclination"),
    "L": ("velocity", "azimuth"),
    "R": ("velocity", "azimuth", "ellipticity"),
}

# Largest difference of the sampling times between traces in samples
MAXIMUM_TIME_SHIFT = 0.1

# Waves are not observable if their relative amplitude is below this value
MINIMUM_AMPLITUDE = 1e-10


def _search_axis(limits: float | tuple) -> np.ndarray:
    """Get the values of a parameter that is either known or searched."""
    if isinstance(limits, tuple):
        return grid_axis(limits)
    return np.array([limits], dtype=float)


class BeamformingArray:
    r"""Beamforming for arbitrarily-shaped arrays.

    This class serves as an interface to apply various beamforming techniques
    to single-component data recorded on arbitrarily-shaped arrays. See
    :class:`MultiComponentBeamformingArray` for data with several components
    per station. It makes
    use of the multi-taper method for spectral estimation [1],[2]. Currently,
    the available beamforming methods are: BARTLETT beamforming, MVDR (Capon)
    beamforming, and the MUSIC algorithm.

    Example usage::

        # Instantiate an array object with a name and receiver coordinates
        array = BeamformingArray(name="My Array", coordinates=coordinates)

        # Provide waveform data to the array object:
        array.add_data(data=ObsPyStream)

        # Pre-compute the phase delays inside the array for a set of candidate
        # plane-waves (so-called steering vectors):
        array.compute_steering_vectors(
            intra_array_velocity=(2000, 3000, 100),
            inclination=(0, 90, 1),
            azimuth=(0, 360, 1),
        )

        # Alternatively, use sources close to the array as candidates to
        # locate a source:
        array.compute_spherical_steering_vectors(
            x=(-50, 50, 1),
            y=(-50, 50, 1),
            z=(-100, 0, 1),
            intra_array_velocity=2000,
        )

        # Perform beamforming, which yields the estimation function P:
        P = array.beamforming(
            method="MUSIC",
            event_time=UTCDateTime,
            frequency_band=(45, 55),
            window=5,
            number_of_sources=1,
        )

    .. hint::
            [1] Meng et al. (2011). A window into the complexity of the dynamic
            rupture of the 2011 Mw 9 Tohoku-Oki earthquake, GRL,
            https://doi.org/10.1029/2011GL048118

            [2] Meng et al. (2012). High-resoultion backprojection at regional
            distance. JGR:
            https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2011JB008702

    Parameters
    ----------
    name : :obj:`str`
        Array name
    coordinates : :obj:`~numpy.ndarray`
        Coordinates of each receiver. Array of dimensions (Nx3), with N being
        the number of receivers
    reference_receiver : :obj:`int`
        Index of receiver to use as a reference station (time delays are
        computed relative to this receiver). Defaults to 0 (the first receiver
        that is passed)

    Attributes
    ----------
    N : :obj:`int`
        Number of stations in the array.
    data : :obj:`~obspy.core.stream.Stream`
        Seismic data in ObsPy format. len(data) = N
    steering_vectors : :obj:`~numpy.ndarray`
        Steering vectors used for beamforming.
    has_data : :obj:`bool`
        True if waveform data was already added to this array object.

    """

    def __init__(
        self,
        name: str = "",
        coordinates: np.ndarray | None = None,
        reference_receiver: int = 0,
    ) -> None:
        self.name = name
        if coordinates is None:
            msg = (
                "Array coordinates need to be specified when instantiating "
                "an object of this class!"
            )
            raise ValueError(msg)
        self.coordinates = coordinates
        self.reference_receiver = reference_receiver
        self.N: int = coordinates.shape[0]
        self.data: Stream = Stream()
        self.has_data: bool = False
        self.steering_vectors: np.ndarray | None = None
        self._delays: np.ndarray | None = None
        self._grid_shape: tuple[int, ...] = ()
        self.has_steering_vectors: bool = False
        self.n_inc: int | None = None
        self.n_azi: int | None = None
        self.n_vel: int | None = None

    def beamforming(  # noqa: PLR0913, PLR0917
        self,
        method: str = "MUSIC",
        event_time: UTCDateTime | None = None,
        frequency_band: tuple = (90.0, 110.0),
        window: int = 5,
        number_of_sources: int = 1,
        diagonal_loading: float = 0.1,
        time_bandwidth_product: float = 2.0,
        *,
        whiten: bool = False,
    ) -> np.ndarray:
        r"""Compute the beam power at the specified time window location.

        Parameters
        ----------
        method : :obj:`str`, default='MUSIC'
             Beamforming method to use.

             .. hint:: 'BARTLETT': Conventional beamforming.

                'MVDR': Minimum Variance Distortionless Response beamformer or
                Capon beamformer. In seismology, often referred to as FK
                method.

                'MUSIC': Multiple Signal Classification.
        event_time : :obj:`~obspy.core.datetime.UTCDateTime`
            Start time of the analysis window
        frequency_band : :obj:`tuple`
            Frequency band over which beamforming is performed, specified as
            (minimum_frequency, maximum_frequency). (Covariance matrices are
            averaged within this frequency band)
        window : :obj:`float`
            Length of the time window defined as the number of dominant periods
            included in the window, where the dominant period is defined as
            1/mean(minimum_frequency, maximum_frequency))
        number_of_sources : :obj:`int`
             Number of sources that are estimated  (only relevant for MUSIC,
             defaults to 1)
        diagonal_loading : :obj:`float`, default=0.1
            Value that is added to the diagonal of the covariance matrix
            before it is inverted, as a fraction of its mean eigenvalue. This
            stabilizes the estimate for short and noisy time windows. Use 0 to
            disable it (only relevant for MVDR).
        time_bandwidth_product : :obj:`float`, default=2.0
            Time-half-bandwidth product of the tapers that are used to estimate
            the spectra (at least 1). Larger values use more tapers, which can
            help to separate several sources in short time windows. However,
            they also mix in more energy from outside of the frequency band,
            which makes velocity estimates less accurate.
        whiten : :obj:`bool`, default=False
            Flatten the average spectrum of the entire recording before the
            analysis. The same filter is applied to all channels, such that
            their relative amplitudes and phases do not change. This is
            recommended for short time windows if the spectrum is steep within
            or close to the frequency band, for example for ocean noise.
            Otherwise, energy from neighboring frequencies leaks into the
            frequency band, which leads to incorrect velocities. The recording
            should be several times longer than the time window.

        Returns
        -------
        P : :obj:`~numpy.ndarray`
            Beampower as an array of shape (N_inclination_grid,
            N_azimuth_grid, N_velocity_grid) for plane waves or (N_x_grid,
            N_y_grid, N_z_grid, N_velocity_grid) for spherical waves
        """
        if not self.has_data:
            msg = f"There is no data attached to the array '{self.name}' yet!"
            raise ValueError(msg)
        if not self.has_steering_vectors:
            msg = (
                "Steering vectors need to be precomputed for the array "
                f"'{self.name}'!"
            )
            raise ValueError(msg)
        if event_time is None:
            msg = "The start time of the analysis window must be specified!"
            raise ValueError(msg)
        stats = self.data[0].stats
        window_length_samples = int(
            window * stats.sampling_rate / np.mean(frequency_band)
        )
        end_time = event_time + (window_length_samples - 1) * stats.delta
        stream = self.data
        if whiten:
            stream = _whiten(
                stream, frequency_band, window_length_samples, event_time
            )
        data_windowed = stream.slice(starttime=event_time, endtime=end_time)
        data = np.asarray([tr.data for tr in data_windowed])
        covariance, frequency = _band_covariance(
            data, time_bandwidth_product, frequency_band, stats.sampling_rate
        )
        # The phase of the averaged covariance matrix corresponds to the mean
        # frequency. Any other frequency leads to a biased velocity.
        self._update_steering_vectors(frequency)
        return np.real(
            self._beamforming(
                covariance,
                method=method,
                number_of_sources=number_of_sources,
                diagonal_loading=diagonal_loading,
            )
        )

    def add_data(self, data: Stream) -> None:
        """Add data in ObsPy stream format to the array.

        Parameters
        ----------
        data : :obj:`~obspy.core.stream.Stream`
            ObsPy stream of len(N) containing the seismic data for each
            receiver in the array
        """
        if not isinstance(data, Stream):
            msg = "Data must be in Stream format!"
            raise TypeError(msg)
        if len(data) != self.N:
            msg = (
                f"Number of traces in data ({len(data)}) does not agree with "
                f"number of stations in array ({self.N})!"
            )
            raise ValueError(msg)

        self.data = data
        self.has_data = True
        report("Data successfully added to the BeamformingArray object!")

    def compute_steering_vectors(
        self,
        frequency: float | None = None,
        intra_array_velocity: float | tuple = 6000,
        inclination: tuple = (-90, 90, 1),
        azimuth: tuple = (0, 360, 1),
    ) -> None:
        r"""Set up the steering vectors of plane waves.

        Compute the steering vectors for the specified parameter range. For
        parameters that are specified as a tuple, the grid search is performed
        over the range: (min_value, max_value, increment)

        Parameters
        ----------
            frequency : :obj:`float`, optional
                Frequency at which the attribute steering_vectors is computed.
                It has no influence on :meth:`beamforming`, which always
                recomputes the steering vectors at the mean frequency of the
                analyzed frequency band.
            intra_array_velocity : :obj:`float` or :obj:`tuple`
                Specifies the velocity as a float (if known) or grid over which
                search is performed
            inclination : :obj:`tuple`
                Specifies inclination grid over which search is performed
            azimuth : :obj:`tuple`
                Specifies azimuth grid over which search is performed

        """
        velocity = _search_axis(intra_array_velocity)
        inclination = np.radians(grid_axis(inclination))
        azimuth = np.radians(grid_axis(azimuth))
        self.n_inc, self.n_azi = len(inclination), len(azimuth)
        self.n_vel = len(velocity)
        inclination, azimuth, velocity = (
            grid.ravel()
            for grid in np.meshgrid(
                inclination, azimuth, velocity, indexing="ij"
            )
        )
        coordinates = (
            self.coordinates - self.coordinates[self.reference_receiver, :]
        )
        directions = np.stack(
            [
                np.sin(inclination) * np.cos(azimuth),
                np.sin(inclination) * np.sin(azimuth),
                np.cos(inclination),
            ],
            axis=-1,
        )
        # Delay at each station relative to the reference receiver
        self._set_delays(
            directions @ coordinates.T / velocity[:, np.newaxis],
            (self.n_inc, self.n_azi, self.n_vel),
            frequency,
        )

    def compute_spherical_steering_vectors(
        self,
        x: float | tuple,
        y: float | tuple,
        z: float | tuple,
        intra_array_velocity: float | tuple = 6000,
        frequency: float | None = None,
    ) -> None:
        r"""Set up the steering vectors of spherical waves.

        In contrast to :meth:`compute_steering_vectors`, which assumes that
        plane waves arrive at the array, the candidates are point sources in a
        homogeneous medium. This makes it possible to locate a source that is
        close to the array. Far away from the array, the wavefronts become
        plane, so that only the direction of the source is resolved.

        For parameters that are specified as a tuple, the grid search is
        performed over the range: (min_value, max_value, increment)

        Parameters
        ----------
            x : :obj:`float` or :obj:`tuple`
                Source location along the first coordinate axis of the array
            y : :obj:`float` or :obj:`tuple`
                Source location along the second coordinate axis of the array
            z : :obj:`float` or :obj:`tuple`
                Source location along the third coordinate axis of the array
            intra_array_velocity : :obj:`float` or :obj:`tuple`
                Specifies the velocity as a float (if known) or grid over which
                search is performed
            frequency : :obj:`float`, optional
                Frequency at which the attribute steering_vectors is computed.
                It has no influence on :meth:`beamforming`.

        """
        axes = [_search_axis(limits) for limits in (x, y, z)]
        velocity = _search_axis(intra_array_velocity)
        sources = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        distances = np.linalg.norm(
            self.coordinates - sources.reshape(-1, 1, 3), axis=-1
        )
        # Path difference of each station to the reference receiver
        distances -= distances[:, [self.reference_receiver]]
        delays = distances[:, np.newaxis, :] / velocity[:, np.newaxis]
        self.n_inc = self.n_azi = None
        self.n_vel = len(velocity)
        self._set_delays(
            delays.reshape(-1, self.N),
            (*(len(axis) for axis in axes), self.n_vel),
            frequency,
        )

    def _set_delays(
        self,
        delays: np.ndarray,
        grid_shape: tuple[int, ...],
        frequency: float | None,
    ) -> None:
        """Set the delays at each station for all points of the search grid."""
        self._delays = delays
        self._grid_shape = grid_shape
        self.steering_vectors = None
        if frequency is not None:
            self._update_steering_vectors(frequency)
        self.has_steering_vectors = True
        report("Steering vectors computed!")

    def _update_steering_vectors(self, frequency: float) -> None:
        """Compute the steering vectors at the given frequency."""
        # Ensure that steering vectors are unit vectors
        self.steering_vectors = np.exp(
            -2j * np.pi * frequency * self._delays
        ) / np.sqrt(self.N)

    def _beamforming(
        self,
        covariance: np.ndarray,
        method: str = "MUSIC",
        number_of_sources: int = 1,
        diagonal_loading: float = 0.1,
    ) -> np.ndarray:
        """Compute beam power.

        Parameters
        ----------
        covariance : :obj:`~numpy.ndarray` of :obj:`numpy.complex128`
            Covariance matrix
        method : :obj:`str`
            Beamforming method to use, either 'MUSIC', 'MVDR', or 'BARTLETT'
        number_of_sources : :obj:`int`
            Number of sources that are estimated  (only relevant for MUSIC,
            defaults to 1)
        diagonal_loading : :obj:`float`
            Diagonal loading as a fraction of the mean eigenvalue of the
            covariance matrix (only relevant for MVDR)

        Returns
        -------
        P : :obj:`~numpy.ndarray`
            Beampower as an array of shape (N_inclination_grid,
            N_azimuth_grid, N_velocity_grid) for plane waves or (N_x_grid,
            N_y_grid, N_z_grid, N_velocity_grid) for spherical waves
        """
        matrix = _power_matrix(
            covariance, method, number_of_sources, diagonal_loading
        )
        # Limit the memory that is needed for large search grids
        power = np.concatenate(
            [
                _quadratic_form(chunk, matrix)
                for chunk in np.array_split(
                    self.steering_vectors,
                    len(self.steering_vectors) // CHUNK_SIZE + 1,
                )
            ]
        )
        if method != "BARTLETT":
            power = 1 / power
        return np.reshape(power, self._grid_shape)


@dataclass(frozen=True)
class BeamPower:
    """Beam power of one wave type on a grid of wave parameters.

    Attributes
    ----------
    wave_type : :obj:`str`
        Wave type, either 'P', 'SV', 'SH', 'L', or 'R'
    power : :obj:`~numpy.ndarray`
        Beam power with one dimension for each of the wave parameters. It is
        NaN where the polarization is not defined.
    axes : :obj:`dict` of :obj:`~numpy.ndarray`
        Name and values of the wave parameter along each dimension of power
    """

    wave_type: str
    power: np.ndarray
    axes: dict[str, np.ndarray]

    def best(self) -> dict[str, float]:
        """Get the wave parameters with the largest beam power.

        Returns
        -------
        parameters : :obj:`dict` of :obj:`float`
            Value of each wave parameter, and the beam power as 'power'
        """
        if np.isnan(self.power).all():
            msg = (
                f"Waves of type '{self.wave_type}' cannot be observed with "
                "the components of the array!"
            )
            raise ValueError(msg)
        index = np.unravel_index(np.nanargmax(self.power), self.power.shape)
        parameters = {
            name: float(values[i])
            for i, (name, values) in zip(index, self.axes.items(), strict=True)
        }
        return parameters | {"power": float(self.power[index])}

    def maximum(self, *names: str) -> np.ndarray:
        """Get the largest beam power as a function of some parameters.

        Parameters
        ----------
        *names : :obj:`str`
            Wave parameters to keep, for example 'azimuth' and 'velocity'. The
            maximum over all other parameters is computed.

        Returns
        -------
        power : :obj:`~numpy.ndarray`
            Beam power with the given parameters as dimensions
        """
        order = [list(self.axes).index(name) for name in names]
        others = tuple(set(range(self.power.ndim)) - set(order))
        # Undefined values are only returned if there are no other ones
        power = np.max(
            np.where(np.isnan(self.power), -np.inf, self.power), axis=others
        )
        power[np.isneginf(power)] = np.nan
        # The remaining dimensions are still in their original order
        return np.transpose(power, [sorted(order).index(i) for i in order])


class MultiComponentBeamformingArray:
    r"""Beamforming for arrays with several components per station.

    In contrast to :class:`BeamformingArray`, which only uses the time delays
    between the stations, the polarization of the waves is used as well. This
    makes it possible to distinguish between different wave types and to
    estimate parameters such as the ellipticity of Rayleigh waves.

    Each station can have any of the components traN, traE, traZ, rotN, rotE,
    and rotZ. Arrays of three-component (3C) stations, arrays of six-component
    (6C) stations, and hybrid arrays, for example of several 3C stations and a
    single 6C station, are therefore treated in the same way. See
    :ref:`conventions` for the units and signs of the components.

    Example usage::

        array = MultiComponentBeamformingArray(
            name="My Array", coordinates=coordinates, scaling_velocity=1000.0
        )

        # Provide one ObsPy stream for each station
        array.add_data([stream_1, stream_2, stream_3])

        # Define the search space of each wave type
        array.set_search_space(
            "L", velocity=(200, 1000, 20), azimuth=(0, 360, 2)
        )
        array.set_search_space(
            "R",
            velocity=(200, 1000, 20),
            azimuth=(0, 360, 2),
            ellipticity=(-90, 90, 10),
        )

        # Beamforming yields the beam power for each wave type
        beams = array.beamforming(
            method="MUSIC",
            event_time=UTCDateTime,
            frequency_band=(4, 6),
            window=20,
            number_of_sources=2,
        )
        print(beams["R"].best())

    Parameters
    ----------
    name : :obj:`str`
        Array name
    coordinates : :obj:`~numpy.ndarray`
        Coordinates (North, East, Up) of each station in meters as an array of
        dimensions (Nx3), with N being the number of stations
    scaling_velocity : :obj:`float`, default=1.
        Scaling velocity (in m/s) that was applied to the translational data.
        The input data is not modified, i.e. the translational components need
        to be divided by the scaling velocity beforehand. Only relevant if
        there are rotational components.
    free_surface : :obj:`bool`, default=True
        Specify whether the stations are located at the free surface in order
        to use the corresponding polarization models.

    Attributes
    ----------
    N : :obj:`int`
        Number of stations in the array.
    channels : :obj:`list` of :obj:`tuple`
        Index of the station and name of the component of each channel
    """

    def __init__(
        self,
        name: str = "",
        coordinates: np.ndarray | None = None,
        scaling_velocity: float = 1.0,
        *,
        free_surface: bool = True,
    ) -> None:
        if coordinates is None:
            msg = (
                "Array coordinates need to be specified when instantiating "
                "an object of this class!"
            )
            raise ValueError(msg)
        self.name = name
        self.coordinates = np.asarray(coordinates, dtype=float)
        self.scaling_velocity = scaling_velocity
        self.free_surface = free_surface
        self.N: int = len(self.coordinates)
        self.data = Stream()
        self.channels: list[tuple[int, str]] = []
        self._search_spaces: dict[str, dict[str, np.ndarray]] = {}

    def add_data(
        self,
        data: Sequence[Stream],
        components: Sequence[Sequence[str]] | None = None,
    ) -> None:
        """Add the data of all stations to the array.

        Parameters
        ----------
        data : :obj:`list` of :obj:`~obspy.core.stream.Stream`
            One stream for each station, in the order of the coordinates
        components : :obj:`list` of :obj:`list` of :obj:`str`, optional
            Names of the components (traN, traE, traZ, rotN, rotE, or rotZ) of
            each trace in data. By default, they are obtained from the channel
            codes, which need to end with N, E, or Z. The code J stands for
            rotational sensors (e.g., HHZ is traZ and HJZ is rotZ).
        """
        if isinstance(data, Stream) or not all(
            isinstance(stream, Stream) for stream in data
        ):
            msg = "Data must be a list with one Stream for each station!"
            raise TypeError(msg)
        if len(data) != self.N:
            msg = (
                f"Number of streams in data ({len(data)}) does not agree with "
                f"number of stations in array ({self.N})!"
            )
            raise ValueError(msg)
        if components is None:
            components = [
                [_component(trace) for trace in stream] for stream in data
            ]
        channels = []
        for station, (stream, names) in enumerate(
            zip(data, components, strict=True)
        ):
            if (
                len(names) != len(stream)
                or len(set(names)) != len(names)
                or not set(names) <= set(COMPONENTS)
            ):
                msg = (
                    f"Invalid components {list(names)} for the {len(stream)} "
                    f"traces of station {station}! Each component can only be "
                    f"used once and must be one of {list(COMPONENTS)}."
                )
                raise ValueError(msg)
            channels.extend((station, name) for name in names)
        if not self._common_translations(channels):
            msg = (
                "All stations need to have at least one translational "
                "component in common!"
            )
            raise ValueError(msg)
        self.channels = channels
        self.data = Stream([trace for stream in data for trace in stream])
        report("Data successfully added to the array!")

    def _common_translations(
        self, channels: list[tuple[int, str]]
    ) -> list[str]:
        """Get the translational components that exist at all stations."""
        return [
            name
            for name in COMPONENTS[:3]
            if all((station, name) in channels for station in range(self.N))
        ]

    def set_search_space(  # noqa: PLR0913
        self,
        wave_type: str,
        *,
        velocity: float | tuple,
        azimuth: float | tuple = (0, 359, 1),
        inclination: float | tuple = (0, 90, 5),
        vp_to_vs: float | tuple = 1.73,
        ellipticity: float | tuple = (-90, 90, 10),
    ) -> None:
        """Set the wave parameters that are tested for a wave type.

        Parameters are either known (:obj:`float`) or searched within a range
        that is specified as (min_value, max_value, increment). Call this
        method once for each wave type of interest.

        Parameters
        ----------
        wave_type : :obj:`str`
            Wave type, either 'P', 'SV', 'SH', 'L' (Love), or 'R' (Rayleigh)
        velocity : :obj:`float` or :obj:`tuple`
            Propagation velocity of the wave type in m/s, i.e. the P-wave
            velocity for 'P', the S-wave velocity for 'SV' and 'SH', and the
            phase velocity for surface waves
        azimuth : :obj:`float` or :obj:`tuple`
            Propagation azimuth in degrees, clockwise from North
        inclination : :obj:`float` or :obj:`tuple`
            Inclination of upgoing body waves in degrees, only used for 'P',
            'SV', and 'SH'
        vp_to_vs : :obj:`float` or :obj:`tuple`
            Ratio of the P-wave to the S-wave velocity, only used for 'P' and
            'SV' at the free surface
        ellipticity : :obj:`float` or :obj:`tuple`
            Ellipticity angle of Rayleigh waves in degrees, only used for 'R'
        """
        if wave_type not in SEARCH_PARAMETERS:
            msg = (
                f"Invalid wave type specified: {wave_type}! Must be one of "
                f"{list(SEARCH_PARAMETERS)}"
            )
            raise ValueError(msg)
        limits = {
            "velocity": velocity,
            "azimuth": azimuth,
            "inclination": inclination,
            "vp_to_vs": vp_to_vs,
            "ellipticity": ellipticity,
        }
        self._search_spaces[wave_type] = {
            name: _search_axis(limits[name])
            for name in SEARCH_PARAMETERS[wave_type]
        }

    def compute_steering_vectors(
        self,
        wave_type: str,
        frequency: float,
        **parameters: float | np.ndarray,
    ) -> np.ndarray:
        """Compute the steering vectors for given wave parameters.

        They describe the relative amplitude and phase of all channels.

        Parameters
        ----------
        wave_type : :obj:`str`
            Wave type, either 'P', 'SV', 'SH', 'L', or 'R'
        frequency : :obj:`float`
            Frequency in Hz
        **parameters : :obj:`float` or :obj:`~numpy.ndarray`
            Wave parameters of the wave type, see :meth:`set_search_space`

        Returns
        -------
        steering_vectors : :obj:`~numpy.ndarray` of :obj:`numpy.complex128`
            Steering vectors of shape (N_parameters, N_channels). The
            six-component polarization at a single station has unit length.
        """
        values = {
            name: np.atleast_1d(np.asarray(value, dtype=float))
            for name, value in parameters.items()
        }
        velocity, azimuth = values["velocity"], values["azimuth"]
        models = {"phi": azimuth}
        if wave_type in {"L", "R"}:
            models["v" + wave_type.lower()] = velocity
            inclination = np.full_like(velocity, 90.0)
        else:
            inclination = models["theta"] = values["inclination"]
            ratio = values.get("vp_to_vs", 1.0)
            models["vp"] = velocity * (1.0 if wave_type == "P" else ratio)
            models["vs"] = velocity / (ratio if wave_type == "P" else 1.0)
        if wave_type == "R":
            models["xi"] = values["ellipticity"]
        # The phase of the models has the opposite sign compared to the Fourier
        # transform that is used to estimate the spectra
        polarization = (
            PolarizationModel6C(
                wave_type,
                scaling_velocity=self.scaling_velocity,
                free_surface=self.free_surface,
                **models,
            )
            .polarization.reshape(len(COMPONENTS), -1)
            .conj()
        )
        horizontal = np.sin(np.radians(inclination))
        slowness = np.stack(
            np.broadcast_arrays(
                horizontal * np.cos(np.radians(azimuth)) / velocity,
                horizontal * np.sin(np.radians(azimuth)) / velocity,
                np.cos(np.radians(inclination)) / velocity,
            ),
            axis=-1,
        )
        if wave_type in {"L", "R"}:
            slowness[:, 2] = 0.0
        delays = slowness @ (self.coordinates - self.coordinates[0]).T
        phases = np.exp(-2j * np.pi * frequency * delays)
        stations = [station for station, _ in self.channels]
        indices = [COMPONENTS.index(name) for _, name in self.channels]
        return phases[:, stations] * polarization[indices].T

    def beamforming(  # noqa: PLR0913
        self,
        method: str = "MUSIC",
        *,
        event_time: UTCDateTime,
        frequency_band: tuple[float, float],
        window: float = 5,
        number_of_sources: int = 1,
        diagonal_loading: float = 0.1,
        time_bandwidth_product: float = 2.0,
        noise_window: tuple[UTCDateTime, UTCDateTime] | None = None,
        whiten: bool = False,
    ) -> dict[str, BeamPower]:
        r"""Compute the beam power for all wave types with a search space.

        The amplitudes of each station are normalized by the translational
        components that exist at all stations, which accounts for different
        site amplifications. The amplitude ratios between the components of a
        station, which contain the polarization, are not changed.

        Parameters
        ----------
        method : :obj:`str`, default='MUSIC'
            Beamforming method to use, either 'BARTLETT', 'MVDR', or 'MUSIC',
            see :meth:`BeamformingArray.beamforming`
        event_time : :obj:`~obspy.core.datetime.UTCDateTime`
            Start time of the analysis window
        frequency_band : :obj:`tuple`
            Frequency band (minimum_frequency, maximum_frequency) over which
            the covariance matrices are averaged
        window : :obj:`float`
            Length of the time window as the number of dominant periods, see
            :meth:`BeamformingArray.beamforming`
        number_of_sources : :obj:`int`
            Number of waves that arrive at the same time, including all wave
            types (only relevant for MUSIC)
        diagonal_loading : :obj:`float`, default=0.1
            Stabilization of the covariance matrix as a fraction of its mean
            eigenvalue (only relevant for MVDR)
        time_bandwidth_product : :obj:`float`, default=2.0
            Time-half-bandwidth product of the tapers that are used to estimate
            the spectra (at least 1)
        noise_window : :obj:`tuple` of :obj:`~obspy.core.UTCDateTime`
            Start and end time of a window that only contains noise. If
            specified, noisy channels get a smaller weight. This is recommended
            if there are rotational components, since their noise level is
            usually different from the one of the translational components. By
            default, the noise level of all channels is assumed to be equal
            after the scaling velocity has been applied.
        whiten : :obj:`bool`, default=False
            Flatten the average spectrum of the entire recording before the
            analysis. The same filter is applied to all channels, such that
            their relative amplitudes and phases do not change. This is
            recommended for short time windows if the spectrum is steep within
            or close to the frequency band, for example for ocean noise.
            Otherwise, energy from neighboring frequencies leaks into the
            frequency band, which leads to incorrect velocities. The recording
            should be several times longer than the time window.

        Returns
        -------
        beams : :obj:`dict` of :obj:`BeamPower`
            Beam power for each wave type. For MUSIC, the values of different
            wave types can be compared to each other: the largest one belongs
            to the wave that explains the data best.
        """
        if not self.channels:
            msg = f"There is no data attached to the array '{self.name}' yet!"
            raise ValueError(msg)
        if not self._search_spaces:
            msg = "Please specify a wave type with set_search_space() first!"
            raise ValueError(msg)
        if method == "MUSIC" and not (
            0 < number_of_sources < len(self.channels)
        ):
            msg = (
                "The number of sources must be larger than 0 and smaller than "
                f"the number of channels ({len(self.channels)})!"
            )
            raise ValueError(msg)
        stats = self.data[0].stats
        npts = int(window * stats.sampling_rate / np.mean(frequency_band))
        stream = self.data
        if whiten:
            stream = _whiten(stream, frequency_band, npts, event_time)
        spectra = _multitaper_spectra(
            self._window(event_time, npts, stream),
            time_bandwidth_product,
            frequency_band,
            stats.sampling_rate,
        )
        noise_level = None
        if noise_window is not None:
            start, end = noise_window
            noise_npts = int((end - start) * stats.sampling_rate)
            stream = self.data
            if whiten:
                stream = _whiten(
                    stream, frequency_band, npts, start, noise_npts
                )
            noise_level = self._noise_level(
                self._window(start, noise_npts, stream),
                time_bandwidth_product,
                frequency_band,
            )
        covariance, frequency, weights = self._covariance(spectra, noise_level)
        matrix = _power_matrix(
            covariance, method, number_of_sources, diagonal_loading
        )
        return {
            wave_type: BeamPower(
                wave_type,
                self._power(
                    wave_type, axes, matrix, frequency, weights, method=method
                ),
                axes,
            )
            for wave_type, axes in self._search_spaces.items()
        }

    def _noise_level(
        self,
        noise: np.ndarray,
        time_bandwidth_product: float,
        frequency_band: tuple[float, float],
    ) -> np.ndarray:
        """Compute the mean power of the noise at each channel."""
        return np.mean(
            _multitaper_spectra(
                noise,
                time_bandwidth_product,
                frequency_band,
                self.data[0].stats.sampling_rate,
            ).power(),
            axis=1,
        )

    def _covariance(
        self, spectra: _Spectra, noise_level: np.ndarray | None = None
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Compute the covariance matrix of the normalized channels.

        The mean frequency and the weight of each channel, which has already
        been applied to the covariance matrix, are returned as well.
        """
        # Normalize each station with the same factor for all of its channels
        power = spectra.power()
        common = self._common_translations(self.channels)
        station_power = np.stack(
            [
                sum(power[self.channels.index((i, name))] for name in common)
                for i in range(self.N)
            ]
        )
        scales = _inverse_amplitude(station_power)[
            [station for station, _ in self.channels]
        ]
        weights = np.ones(len(self.channels))
        if noise_level is not None:
            level = noise_level * np.nanmean(scales**2, axis=1)
            if not (level > 0).all():
                msg = "The noise window must contain a signal at all channels!"
                raise ValueError(msg)
            weights = np.sqrt(np.mean(level) / level)
        return *spectra.covariance(scales * weights[:, np.newaxis]), weights

    def _window(
        self, start: UTCDateTime, npts: int, stream: Stream | None = None
    ) -> np.ndarray:
        """Get a time window of all channels, by default of the added data."""
        if stream is None:
            stream = self.data
        rate = stream[0].stats.sampling_rate
        traces = [
            trace.slice(start, start + (npts - 1) / rate) for trace in stream
        ]
        if (
            any(
                trace.stats.npts != traces[0].stats.npts
                or not np.isclose(trace.stats.sampling_rate, rate)
                or abs(trace.stats.starttime - traces[0].stats.starttime)
                > MAXIMUM_TIME_SHIFT / rate
                for trace in traces
            )
            or traces[0].stats.npts < npts - 1
        ):
            msg = (
                "All traces need to have the same sampling times and to cover "
                "the entire time window!"
            )
            raise ValueError(msg)
        return np.asarray([trace.data for trace in traces], dtype=float)

    def _power(  # noqa: PLR0913
        self,
        wave_type: str,
        axes: dict[str, np.ndarray],
        matrix: np.ndarray,
        frequency: float,
        weights: np.ndarray,
        *,
        method: str,
    ) -> np.ndarray:
        """Compute the beam power of one wave type on its search grid."""
        shape = tuple(len(axis) for axis in axes.values())
        size = int(np.prod(shape))
        power = np.empty(size)
        step = max(1, CHUNK_SIZE // len(self.channels))
        for start in range(0, size, step):
            chunk = np.arange(start, min(start + step, size))
            indices = np.unravel_index(chunk, shape)
            vectors = weights * self.compute_steering_vectors(
                wave_type,
                frequency,
                **{
                    name: values[index]
                    for index, (name, values) in zip(
                        indices, axes.items(), strict=True
                    )
                },
            )
            norm = np.linalg.norm(vectors, axis=1, keepdims=True)
            # Waves without any motion on the components are not defined
            norm[norm < MINIMUM_AMPLITUDE * np.max(weights)] = np.nan
            with np.errstate(invalid="ignore"):
                power[chunk] = _quadratic_form(vectors / norm, matrix)
        if method != "BARTLETT":
            power = 1 / power
        return power.reshape(shape)


def _component(trace: Trace) -> str:
    """Get the name of the component from the channel code of a trace."""
    code = trace.stats.channel
    if len(code) != CHANNEL_CODE_LENGTH or code[-1] not in "NEZ":
        msg = (
            f"The component of the channel '{code}' is unknown! Please "
            "specify the argument 'components'."
        )
        raise ValueError(msg)
    return ("rot" if code[1] == "J" else "tra") + code[-1]


def _power_matrix(
    covariance: np.ndarray,
    method: str,
    number_of_sources: int,
    diagonal_loading: float,
) -> np.ndarray:
    """Get the matrix that yields the (inverse) power of steering vectors."""
    size = len(covariance)
    if method == "MUSIC":
        _, eigenvectors = np.linalg.eigh(covariance)
        noise = eigenvectors[:, : size - number_of_sources]
        return noise @ noise.conj().T
    if method == "MVDR":
        mean_eigenvalue = np.trace(covariance).real / size
        return pinvh(
            covariance + diagonal_loading * mean_eigenvalue * np.eye(size)
        )
    if method == "BARTLETT":
        return covariance
    msg = (
        f"Unknown beam-forming method: '{method}'! Available methods "
        "are: 'MUSIC', 'BARTLETT', 'MVDR'!"
    )
    raise ValueError(msg)


def _quadratic_form(vectors: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Compute the quadratic form of a matrix for vectors along the rows."""
    return np.sum(vectors.conj() @ matrix * vectors, axis=-1).real


class GradiometryArray:
    """Compute rotation and strain from small-aperture arrays."""


def cmmt(
    data: np.ndarray,
    Nw: float,  # noqa: N803
    freq_band: tuple,
    fsamp: float,
) -> np.ndarray:
    """Compute array data covariance matrix using the multitaper method.

    Parameters
    ----------
    data : :obj:`~numpy.ndarray`
        Data as an array of dimensions (NxNt) with N being the number of
        stations in the array and Nt the number of time samples.
    Nw : :obj:`float`
        Time-half-bandwidth product of the tapers. The spectra are estimated
        from the 2 * Nw - 1 tapers that are well concentrated in frequency.
    freq_band : :obj:`tuple`
         Frequency band within which covariance matrices are averaged as (fmin,
         fmax)
    fsamp : :obj:`float`
        Sampling rate of the data in Hz

    Returns
    -------
    C : :obj:`~numpy.ndarray` of :obj:`~numpy.complex128`
        Covariance matrix averaged within specified frequency band.

    """
    return _band_covariance(data, Nw, freq_band, fsamp)[0]


@dataclass(frozen=True)
class _Spectra:
    """Multitaper spectra within a frequency band."""

    # Weights of the tapers
    weights: np.ndarray
    # Spectra of shape (N_tapers, N_traces, N_frequencies)
    values: np.ndarray
    frequencies: np.ndarray
    frequency_band: tuple

    def power(self) -> np.ndarray:
        """Compute the power of each trace and frequency."""
        return np.einsum("t,tnf->nf", self.weights, np.abs(self.values) ** 2)

    def covariance(self, scales: np.ndarray) -> tuple[np.ndarray, float]:
        """Average the scaled covariance matrices over the frequency band.

        The mean of all frequencies that were used is returned as well.
        """
        scaled = self.values * scales
        covariances = np.einsum(
            "t,tif,tjf->fij",
            self.weights,
            scaled,
            scaled.conj(),
            optimize=True,
        )
        # Frequencies without any signal at one of the stations are not defined
        finite = np.isfinite(covariances).all(axis=(1, 2))
        if not finite.any():
            msg = (
                "No signal at all stations within the frequency band "
                f"{self.frequency_band}!"
            )
            raise ValueError(msg)
        return (
            np.mean(covariances[finite], axis=0),
            np.mean(self.frequencies[finite]),
        )


def _whiten(
    stream: Stream,
    freq_band: tuple[float, float],
    npts: int,
    start: UTCDateTime,
    length: int | None = None,
) -> Stream:
    """Flatten the average spectrum of all traces around a time window.

    The window begins at 'start' and contains 'length' samples (default: npts).
    The filter is determined from the entire recording, see
    :func:`~twistpy.utils.whitening_filter`.
    """
    rate = stream[0].stats.sampling_rate
    response = whitening_filter(
        [trace.data for trace in stream], rate, freq_band, npts
    )
    # The margin is longer than the impulse response of the filter
    margin = 4 * npts / rate
    end = start + (length or npts) / rate
    whitened = []
    for trace in stream:
        part = trace.slice(start - margin, end + margin)
        # Remove the mean, which would lead to artifacts at the ends
        data = part.data - np.mean(part.data) if part.stats.npts else part.data
        if part.stats.npts:
            data = apply_filter(data, response, rate)
        whitened.append(Trace(data, part.stats))
    return Stream(whitened)


@lru_cache(maxsize=8)
def _tapers(
    npts: int, time_bandwidth_product: float, number_of_tapers: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the Slepian sequences and their eigenvalues."""
    tapers, eigenvalues = dpss(
        npts, time_bandwidth_product, number_of_tapers, return_ratios=True
    )
    return tapers.T, eigenvalues


def _multitaper_spectra(
    data: np.ndarray,
    time_bandwidth_product: float,
    freq_band: tuple,
    fsamp: float,
) -> _Spectra:
    """Compute the multitaper spectra of all traces, see :func:`cmmt`."""
    npts = data.shape[1]
    # Next power of 2 (for FFT). For very short windows, the frequency
    # resolution might suffer
    nfft = max(257, 2 ** int(np.log2(npts) + 1) + 1)
    # Demean data
    data = data - np.mean(data, axis=1, keepdims=True)

    # Compute slepian sequences and eigenvalues
    number_of_tapers = max(1, int(2 * time_bandwidth_product) - 1)
    tapers, eigenvalues = _tapers(
        npts, time_bandwidth_product, number_of_tapers
    )

    # Compute weights from eigenvalues
    weights = eigenvalues / np.arange(1, number_of_tapers + 1)

    # Mutitaper spectral estimation (tapers, stations, frequencies)
    spectra = rfft(tapers.T[:, np.newaxis] * data, 2 * nfft, axis=-1)
    f = np.arange(nfft + 1) * fsamp / (2 * nfft)
    band = (f >= freq_band[0]) & (f < freq_band[1])
    return _Spectra(weights, spectra[:, :, band], f[band], freq_band)


def _inverse_amplitude(power: np.ndarray) -> np.ndarray:
    """Get normalization factors, which are NaN if there is no signal."""
    return 1 / np.sqrt(np.where(power == 0, np.nan, power))


def _band_covariance(
    data: np.ndarray,
    time_bandwidth_product: float,
    freq_band: tuple,
    fsamp: float,
) -> tuple[np.ndarray, float]:
    """Compute the averaged covariance matrix and its mean frequency.

    Each trace is normalized by its power spectrum. See :func:`cmmt` for a
    description of the parameters.
    """
    spectra = _multitaper_spectra(
        data, time_bandwidth_product, freq_band, fsamp
    )
    return spectra.covariance(_inverse_amplitude(spectra.power()))


def _grid_index(
    angles: np.ndarray, search: tuple[float, float, float]
) -> np.ndarray:
    """Get the index of the closest value in a (min, max, increment) range."""
    return np.rint((angles - search[0]) / search[2]).astype(int)


def plot_beam(  # noqa: PLR0913, PLR0917
    grid: np.ndarray,
    beam_origin: np.ndarray,
    P: np.ndarray,  # noqa: N803
    inclination: tuple,
    azimuth: tuple,
    ax: Axes,
    clip: float = 0.2,
) -> None:
    """Plot the beam power in 3D assuming a homogeneous velocity model.

    Parameters
    ----------
    grid : :obj:`~numpy.ndarray`
        x, y, and z coordinates where the beam should be plotted in an array of
        dimension Nx3 (N being the number of points)
    beam_origin : :obj:`~numpy.ndarray`
        x, y, and z coordinate of the origin of the beam
    P : :obj:`numpy.ndarray`
        Beam power as a function of inclination and azimuth (2D array or 3D
        array, depending on whether the velocity was included in the search)
    inclination : :obj:`tuple`
        Tuple with the inclination search parameters used to compute P
    azimuth : :obj:`tuple`
        Tuple with the azimuth search parameters used to compute P
    clip : :obj:`float`
        Percentage of beam power to be ignored for plotting, everything that
        has a power P < clip*P.max().max() will be ignored. (Defaults to 0.2).
    ax : :obj:`matplotlib.axes`
        Matplotlib axes object where the beam is plotted (defaults to the
        current axis)

    """
    power = beam(grid, beam_origin, P, inclination, azimuth)
    maximum = np.max(P)
    use = power > clip * maximum
    ax.scatter(
        grid[use, 1],
        grid[use, 0],
        grid[use, 2],
        marker=".",
        c=power[use],
        vmin=clip * maximum,
        vmax=maximum,
        cmap="inferno",
    )


def beam(  # noqa: PLR0913, PLR0917
    grid: np.ndarray,
    beam_origin: np.ndarray,
    P: np.ndarray,  # noqa: N803
    inclination: tuple,
    azimuth: tuple,
    clip: float = 0.2,  # noqa: ARG001
) -> np.ndarray:
    """Compute the beam power at specific points.

    Parameters
    ----------
    grid : :obj:`~numpy.ndarray`
        x, y, and z coordinates where the beam should be computed in an array
        of dimension Nx3 (N being the number of points)
    beam_origin : :obj:`~numpy.ndarray`
        x, y, and z coordinate of the origin of the beam
    P : :obj:`numpy.ndarray`
        Beam power as a function of inclination and azimuth (2D array or 3D
        array, depending on whether the velocity was included in the search)
    inclination : :obj:`tuple`
        Tuple with the inclination search parameters used to compute P
    azimuth : :obj:`tuple`
        Tuple with the azimuth search parameters used to compute P
    clip : :obj:`float`
        Not used, all points within the search range are returned

    Returns
    -------
    beam_power : :obj:`~numpy.ndarray`
        Beam power at each of the N points, 0 outside of the search range
    """
    x, y, z = (beam_origin - grid).T
    minimum, _, increment = azimuth
    offset = (np.degrees(np.arctan2(y, x)) - minimum) % 360
    # The closest direction can be on the other side of the full circle
    offset[offset >= 360 - increment / 2] = 0
    azimuth_index = _grid_index(offset, (0, 360, increment))
    inclination_index = _grid_index(
        np.degrees(np.arctan2(np.hypot(x, y), z)), inclination
    )
    use = (
        (inclination_index >= 0)
        & (inclination_index < P.shape[0])
        & (azimuth_index >= 0)
        & (azimuth_index < P.shape[1])
    )
    # Use the best-fitting velocity if it was included in the search
    power = np.max(np.reshape(P, (*P.shape[:2], -1)), axis=-1)
    beam_power = np.zeros(len(grid))
    beam_power[use] = power[inclination_index[use], azimuth_index[use]]
    return beam_power
