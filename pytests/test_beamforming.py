# Copyright (C) 2022 The TwistPy Developers
"""Tests of the beamforming methods."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from obspy.core import Stream, UTCDateTime

from twistpy import array_processing
from twistpy.array_processing import BeamformingArray, beam, plot_beam
from twistpy.convenience import generate_synthetics, to_obspy_stream

rng = np.random.default_rng(1)
aperture = 5.0  # Array aperture in meters
center_point = np.asarray(
    [100, 100, 50]
)  # Coordinates of the center point of the array (meters)
coordinates = np.tile(center_point, (4, 1)) + aperture * np.array(
    [[-1, 1, 1], [1, -1, 1], [1, 1, -1], [-1, -1, -1]]
)
source_coordinates = np.asarray([0, 0, 0])  # Source at the origin
velocity = 6000  # Set medium velocity to 6000 m/s
dt = 2.5e-4  # sampling rate of seismograms (s)
tmax = 0.1  # total simulation time (s)
wavelet_center_frequency = 100  # wavelet center frequency in Hz
t = np.arange(0, tmax, dt)
nt = len(t)  # Number of samples


def test_beamforming() -> None:
    """All methods find the direction of the source."""
    array = BeamformingArray(
        name="Pytest array", coordinates=coordinates, reference_receiver=3
    )

    data = generate_synthetics(
        source_coordinates,
        array,
        t,
        velocity=velocity,
        center_frequency=wavelet_center_frequency,
    )  # Use helper function to generate synthetics
    data += rng.normal(
        scale=1e-2, size=data.shape
    )  # Add noise for numerical stability
    start_time = UTCDateTime(
        2022, 2, 1, 10, 00, 00, 0
    )  # Recording time of first sample
    data_st = to_obspy_stream(
        data, start_time, dt
    )  # Use helper function to convert data to ObsPy Stream()

    array.add_data(data_st)

    freq_band = (90.0, 110.0)
    # Search space in degrees (min_value, max_value, increment)
    inclination = (0, 90, 5)
    azimuth = (0, 360, 5)
    number_of_sources = 1

    array.compute_steering_vectors(
        inclination=inclination,
        azimuth=azimuth,
        intra_array_velocity=velocity,
    )

    event_time = start_time + 0.012
    p_music = array.beamforming(
        method="MUSIC",
        event_time=event_time,
        frequency_band=freq_band,
        window=5,
        number_of_sources=number_of_sources,
    )
    p_mvdr = array.beamforming(
        method="MVDR",
        event_time=event_time,
        frequency_band=freq_band,
        window=5,
    )
    p_bartlett = array.beamforming(
        method="BARTLETT",
        event_time=event_time,
        frequency_band=freq_band,
        window=5,
    )
    direction = coordinates[3] - source_coordinates
    expected = (
        np.degrees(np.arctan2(np.hypot(*direction[:2]), direction[2])),
        np.degrees(np.arctan2(direction[1], direction[0])),
    )
    for power in (p_music, p_mvdr, p_bartlett):
        assert np.isfinite(power).all()
        assert power.shape == (19, 73, 1)
        index = np.unravel_index(np.argmax(power), power.shape)
        np.testing.assert_allclose(
            (5 * index[0], 5 * index[1]), expected, atol=10
        )


def test_wrong_number_of_traces() -> None:
    """The error message contains the number of traces and stations."""
    array = BeamformingArray(name="Pytest array", coordinates=coordinates)
    with pytest.raises(ValueError, match=r"\(0\).*\(4\)"):
        array.add_data(Stream())


def test_missing_input() -> None:
    """Beamforming requires both data and steering vectors."""
    array = BeamformingArray(name="Pytest array", coordinates=coordinates)
    with pytest.raises(ValueError, match="no data"):
        array.beamforming(event_time=UTCDateTime(0))
    array.add_data(to_obspy_stream(np.zeros((4, nt)), UTCDateTime(0), dt))
    with pytest.raises(ValueError, match="Steering vectors"):
        array.beamforming(event_time=UTCDateTime(0))


@pytest.mark.parametrize("azimuth", [(0, 360, 10), (0, 350, 10)])
def test_beam_includes_all_directions(
    azimuth: tuple[int, int, int],
) -> None:
    """The first and last direction of the search range are included."""
    angles = np.radians(np.arange(0, 360, 2.5))
    grid = np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=-1)
    grid = np.concatenate([grid, [[0.0, 0.0, -1.0]]])
    power = np.ones((10, len(np.arange(azimuth[0], azimuth[1] + 1, 10)), 1))
    np.testing.assert_array_equal(
        beam(grid, np.zeros(3), power, (0, 90, 10), azimuth), 1.0
    )


def test_beam_with_several_velocities() -> None:
    """The beam is computed for the best-fitting velocity."""
    power = np.random.default_rng(0).random((10, 37, 3))
    grid = np.array([[-1.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    parameters = ((0, 90, 10), (0, 360, 10))
    np.testing.assert_allclose(
        beam(grid, np.zeros(3), power, *parameters),
        [power[9, 4].max(), power[0, 0].max()],
    )
    ax = plt.figure().add_subplot(projection="3d")
    plot_beam(grid, np.zeros(3), power, *parameters, ax, clip=0.0)
    assert len(ax.collections) == 1


def plane_wave(
    stations: np.ndarray,
    direction: tuple[float, float],
    noise: float,
    seed: int = 0,
    slope: int = 0,
) -> BeamformingArray:
    """Set up an array that records a plane wave with a velocity of 2 km/s."""
    generator = np.random.default_rng(seed)
    npts, sampling = 2000, 1e-3
    inc, azi = np.radians(direction)
    delays = (
        stations
        @ [np.sin(inc) * np.cos(azi), np.sin(inc) * np.sin(azi), np.cos(inc)]
        / 2000
    )
    frequencies = np.fft.rfftfreq(npts, sampling)
    spectrum = np.fft.rfft(generator.normal(size=npts))
    spectrum[(frequencies < 5) | (frequencies > 60)] = 0
    spectrum *= np.maximum(frequencies, 1.0) ** slope
    signal = np.fft.irfft(
        spectrum * np.exp(-2j * np.pi * frequencies * delays[:, np.newaxis]),
        npts,
    )
    signal /= signal.std()
    signal += noise * generator.normal(size=signal.shape)
    array = BeamformingArray(name="Pytest array", coordinates=stations)
    array.add_data(to_obspy_stream(signal, UTCDateTime(0), sampling))
    return array


@pytest.mark.parametrize("frequency", [None, 10.0, 20.0, 30.0])
@pytest.mark.parametrize("method", ["MUSIC", "MVDR", "BARTLETT"])
def test_velocity_is_independent_of_steering_frequency(
    method: str, frequency: float | None
) -> None:
    """The steering vectors match the analyzed frequency band."""
    stations = np.outer(np.arange(12), [20.0, 0.0, 0.0])
    velocities = []
    for seed in range(20):
        array = plane_wave(stations, (90, 0), noise=0.05, seed=seed)
        array.compute_steering_vectors(
            frequency=frequency,
            intra_array_velocity=(1000, 3500, 10),
            inclination=(90, 90, 1),
            azimuth=(0, 0, 1),
        )
        power = array.beamforming(
            method, UTCDateTime(0) + 0.3, frequency_band=(18, 22), window=20
        )
        velocities.append(1000 + 10 * np.argmax(power))
    # The estimate from a single window varies with the spectrum of the signal
    assert np.mean(velocities) == pytest.approx(2000, rel=0.03)


def test_mvdr_is_stable_for_short_noisy_windows() -> None:
    """Diagonal loading makes the inversion of the covariance robust."""
    errors = {0.0: [], 0.1: []}
    for seed in range(20):
        generator = np.random.default_rng(seed)
        stations = generator.uniform(-50, 50, (12, 3))
        direction = (60, 5 * generator.integers(0, 72))
        array = plane_wave(stations, direction, noise=0.3, seed=seed)
        array.compute_steering_vectors(
            intra_array_velocity=2000,
            inclination=(0, 180, 5),
            azimuth=(0, 355, 5),
        )
        for loading, values in errors.items():
            power = array.beamforming(
                "MVDR",
                UTCDateTime(0) + 0.3,
                frequency_band=(18, 22),
                window=5,
                diagonal_loading=loading,
            )
            index = np.unravel_index(np.argmax(power), power.shape)
            inc, azi = np.radians([5 * index[0], 5 * index[1]])
            true_inc, true_azi = np.radians(direction)
            cosine = np.cos(inc) * np.cos(true_inc) + np.sin(inc) * np.sin(
                true_inc
            ) * np.cos(azi - true_azi)
            values.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    assert max(errors[0.1]) < 10
    assert np.mean(errors[0.1]) < np.mean(errors[0.0])


def test_dead_trace() -> None:
    """A station without any signal is a clear error."""
    array = plane_wave(coordinates, (30, 60), noise=0.05)
    array.data[1].data[:] = 0
    array.compute_steering_vectors()
    with pytest.raises(ValueError, match="No signal at all stations"):
        array.beamforming(
            event_time=UTCDateTime(0) + 0.3, frequency_band=(18, 22)
        )


@pytest.mark.parametrize("window", [10, 20, 40])
@pytest.mark.parametrize("slope", [-1, 0, 1])
def test_velocity_is_independent_of_spectrum(slope: int, window: int) -> None:
    """Energy from outside of the frequency band has little influence."""
    stations = np.outer(np.arange(12), [8.0, 0.0, 0.0])
    velocities = []
    for seed in range(20):
        array = plane_wave(
            stations, (90, 0), noise=0.05, seed=seed, slope=slope
        )
        array.compute_steering_vectors(
            intra_array_velocity=(1200, 3200, 10),
            inclination=(90, 90, 1),
            azimuth=(0, 0, 1),
        )
        power = array.beamforming(
            "MUSIC",
            UTCDateTime(0) + 0.1,
            frequency_band=(18, 22),
            window=window,
        )
        velocities.append(1200 + 10 * np.argmax(power))
    assert np.mean(velocities) == pytest.approx(2000, rel=0.03)
    assert np.std(velocities) < 100


@pytest.mark.parametrize(
    ("limits", "number"),
    [((1.0, 1.3, 0.1), 4), ((1.0, 2.0, 0.3), 4), ((2.0, 2.0, 1.0), 1)],
)
def test_search_range_ends_at_maximum(
    limits: tuple[float, float, float], number: int
) -> None:
    """The search does not go beyond the maximum of each parameter."""
    array = BeamformingArray(name="Pytest array", coordinates=coordinates)
    array.compute_steering_vectors(
        frequency=1.0,
        intra_array_velocity=limits,
        inclination=limits,
        azimuth=limits,
    )
    assert (array.n_inc, array.n_azi, array.n_vel) == (number,) * 3
    assert array.steering_vectors.shape == (number**3, 4)


NEARBY_SOURCE = np.array([20.0, -15.0, -60.0])


@pytest.fixture
def surface_array() -> BeamformingArray:
    """Set up a surface array with a source below it."""
    generator = np.random.default_rng(1)
    stations = np.zeros((12, 3))
    stations[:, :2] = generator.uniform(-50, 50, (12, 2))
    array = BeamformingArray(name="Surface array", coordinates=stations)
    data = generate_synthetics(
        NEARBY_SOURCE,
        array,
        np.arange(0, 0.5, 1e-3),
        velocity=2000,
        center_frequency=50,
    )
    data /= data.std(axis=1, keepdims=True)
    data += generator.normal(scale=0.05, size=data.shape)
    array.add_data(to_obspy_stream(data, UTCDateTime(0), 1e-3))
    return array


@pytest.mark.parametrize("method", ["MUSIC", "MVDR", "BARTLETT"])
def test_spherical_waves_locate_source(
    surface_array: BeamformingArray, method: str
) -> None:
    """All methods find the location of a source close to the array."""
    surface_array.compute_spherical_steering_vectors(
        x=(-50, 50, 5),
        y=(-45, 45, 5),
        z=(-100, 0, 5),
        intra_array_velocity=2000,
    )
    power = surface_array.beamforming(
        method, UTCDateTime(0), frequency_band=(40, 60), window=10
    )
    assert power.shape == (21, 19, 21, 1)
    index = np.array(np.unravel_index(np.argmax(power), power.shape))[:3]
    location = np.array([-50, -45, -100]) + 5 * index
    np.testing.assert_allclose(location, NEARBY_SOURCE, atol=5)


def test_spherical_waves_velocity(surface_array: BeamformingArray) -> None:
    """The velocity can be estimated for a known source location."""
    surface_array.compute_spherical_steering_vectors(
        *NEARBY_SOURCE, intra_array_velocity=(1000, 4000, 20)
    )
    power = surface_array.beamforming(
        "MUSIC", UTCDateTime(0), frequency_band=(40, 60), window=10
    )
    assert power.shape == (1, 1, 1, 151)
    velocity_estimate = 1000 + 20 * np.argmax(power)
    assert velocity_estimate == pytest.approx(2000, rel=0.03)


def test_spherical_waves_become_plane_waves() -> None:
    """The steering vectors of a distant source are those of a plane wave."""
    stations = np.random.default_rng(0).uniform(-50, 50, (6, 3))
    array = BeamformingArray(
        name="Pytest array", coordinates=stations, reference_receiver=2
    )
    inclination, azimuth = 60, 130
    array.compute_steering_vectors(
        frequency=20,
        intra_array_velocity=2000,
        inclination=(inclination, inclination, 1),
        azimuth=(azimuth, azimuth, 1),
    )
    plane = array.steering_vectors
    inc, azi = np.radians([inclination, azimuth])
    # The wave propagates away from the source
    source = -1e7 * np.array(
        [
            np.sin(inc) * np.cos(azi),
            np.sin(inc) * np.sin(azi),
            np.cos(inc),
        ]
    )
    array.compute_spherical_steering_vectors(
        *source, intra_array_velocity=2000, frequency=20
    )
    np.testing.assert_allclose(array.steering_vectors, plane, atol=1e-3)


@pytest.mark.parametrize("npts", [50, 501])
@pytest.mark.parametrize("time_bandwidth_product", [1.0, 2.0, 2.5])
def test_tapers(npts: int, time_bandwidth_product: float) -> None:
    """The tapers are orthonormal and concentrated in frequency."""
    number = max(1, int(2 * time_bandwidth_product) - 1)
    tapers, eigenvalues = array_processing._tapers(  # noqa: SLF001
        npts, time_bandwidth_product, number
    )
    assert tapers.shape == (npts, number)
    np.testing.assert_allclose(tapers.T @ tapers, np.eye(number), atol=1e-9)
    # The eigenvalues are the fraction of the energy within the bandwidth
    padded = 64 * npts
    energy = np.abs(np.fft.fft(tapers, padded, axis=0)) ** 2 / padded
    inside = np.abs(np.fft.fftfreq(padded)) <= time_bandwidth_product / npts
    np.testing.assert_allclose(energy[inside].sum(0), eigenvalues, atol=0.01)
