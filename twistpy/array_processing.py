# Copyright (C) 2022 The TwistPy Developers
"""Beamforming for seismic arrays."""

from typing import TYPE_CHECKING

import numpy as np
from obspy.core import Stream
from scipy.fft import rfft
from scipy.linalg import pinvh
from spectrum import dpss

from twistpy._grid import grid_axis
from twistpy._log import report

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from obspy.core import UTCDateTime

# Number of grid points for which the beam power is computed at once
CHUNK_SIZE = 2**16


def _search_axis(limits: float | tuple) -> np.ndarray:
    """Get the values of a parameter that is either known or searched."""
    if isinstance(limits, tuple):
        return grid_axis(limits)
    return np.array([limits], dtype=float)


class BeamformingArray:
    r"""Beamforming for arbitrarily-shaped arrays.

    This class serves as an interface to apply various beamforming techniques
    to single-component data recorded on arbitrarily-shaped arrays. It makes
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
        data_windowed = self.data.slice(
            starttime=event_time,
            endtime=event_time + (window_length_samples - 1) * stats.delta,
        )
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
        if method == "MUSIC":
            _, eigenvectors = np.linalg.eigh(covariance)
            noise = eigenvectors[:, : self.N - number_of_sources]
            matrix = noise @ noise.conj().T
        elif method == "MVDR":
            mean_eigenvalue = np.trace(covariance).real / self.N
            matrix = pinvh(
                covariance
                + diagonal_loading * mean_eigenvalue * np.eye(self.N)
            )
        elif method == "BARTLETT":
            matrix = covariance
        else:
            msg = (
                f"Unknown beam-forming method: '{method}'! Available methods "
                "are: 'MUSIC', 'BARTLETT', 'MVDR'!"
            )
            raise ValueError(msg)
        # Limit the memory that is needed for large search grids
        power = np.concatenate(
            [
                np.sum(chunk.conj() @ matrix * chunk, axis=-1)
                for chunk in np.array_split(
                    self.steering_vectors,
                    len(self.steering_vectors) // CHUNK_SIZE + 1,
                )
            ]
        )
        if method != "BARTLETT":
            power = 1 / power
        return np.reshape(power, self._grid_shape)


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


def _band_covariance(
    data: np.ndarray,
    time_bandwidth_product: float,
    freq_band: tuple,
    fsamp: float,
) -> tuple[np.ndarray, float]:
    """Compute the averaged covariance matrix and its mean frequency.

    See :func:`cmmt` for a description of the parameters.
    """
    # Number of stations and time sampling points
    n_stations, npts = data.shape
    # Next power of 2 (for FFT). For very short windows, the frequency
    # resolution might suffer
    nfft = max(257, 2 ** int(np.log2(npts) + 1) + 1)
    # Demean data
    data = data - np.mean(data, axis=1, keepdims=True)

    # Compute slepian sequences and eigenvalues
    number_of_tapers = max(1, int(2 * time_bandwidth_product) - 1)
    tapers, eigenvalues = dpss(
        N=npts, NW=time_bandwidth_product, k=number_of_tapers
    )

    # Compute weights from eigenvalues
    weights = eigenvalues / np.arange(1, number_of_tapers + 1)

    # Mutitaper spectral estimation (tapers, stations, frequencies)
    spectra = rfft(tapers.T[:, np.newaxis] * data, 2 * nfft, axis=-1)

    # Inverse of weighted Power spectrum for scaling
    # (not defined for stations without any signal)
    power = np.einsum("t,tnf->nf", weights, np.abs(spectra) ** 2)
    power[power == 0] = np.nan
    scales = 1 / np.sqrt(power)

    # Only compute covariance matrices within the specified frequency band
    f = np.arange(nfft + 1) * fsamp / (2 * nfft)
    band = (f >= freq_band[0]) & (f < freq_band[1])
    spectra = spectra[:, :, band] * scales[:, band]

    # Compute covariance matrices and sum over tapers
    covariances = np.einsum(
        "t,tif,tjf->fij", weights, spectra, spectra.conj(), optimize=True
    ).reshape(-1, n_stations, n_stations)

    # Frequencies without any signal at one of the stations are not defined
    finite = np.isfinite(covariances).all(axis=(1, 2))
    if not finite.any():
        msg = (
            f"No signal at all stations within the frequency band {freq_band}!"
        )
        raise ValueError(msg)

    # Average over frequency range
    return np.mean(covariances[finite], axis=0), np.mean(f[band][finite])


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
