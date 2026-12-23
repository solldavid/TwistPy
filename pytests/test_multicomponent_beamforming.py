# Copyright (C) 2022 The TwistPy Developers
"""Tests of the beamforming with several components per station.

The waves are generated from basic physics instead of the polarization models
of TwistPy, such that inconsistent signs are detected.
"""

from pathlib import Path

import numpy as np
import pytest
from obspy.core import Stream, Trace, UTCDateTime, read

from twistpy import array_processing
from twistpy.array_processing import (
    BeamformingArray,
    BeamPower,
    MultiComponentBeamformingArray,
)

START = UTCDateTime(2022, 2, 1)
RATE = 50.0
NPTS = 1500
BAND = (4.5, 5.5)
SCALING_VELOCITY = 800.0
COORDINATES = 30.0 * np.array(
    [[0, 0, 0], [1, 0, 0], [-0.5, 0.9, 0], [-0.5, -0.9, 0]]
)
CODES = ("HHN", "HHE", "HHZ", "HJN", "HJE", "HJZ")
LAYOUTS = {
    "3C": (CODES[:3],) * 4,
    "6C": (CODES,) * 4,
    "hybrid": (CODES, *(CODES[:3],) * 3),
}


def wave(
    motion: np.ndarray, slowness: np.ndarray, *, free_surface: bool, seed: int
) -> np.ndarray:
    """Generate a random plane wave of shape (N_stations, 6, N_samples).

    The complex motion (North, East, Up) belongs to the time dependency
    exp(i * omega * t). The rotations are half the curl of the motion.
    """
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(rng.normal(size=NPTS))
    omega = 2 * np.pi * np.fft.rfftfreq(NPTS, 1 / RATE)
    (north, east, up), (s_n, s_e, s_z) = motion, slowness
    if free_surface:
        # The shear traction vanishes
        rotation = [s_e * up, -s_n * up, (s_n * east - s_e * north) / 2]
    else:
        rotation = [
            (s_e * up - s_z * east) / 2,
            (s_z * north - s_n * up) / 2,
            (s_n * east - s_e * north) / 2,
        ]
    channels = np.array([*(motion / SCALING_VELOCITY), *rotation])
    delays = np.exp(-1j * omega * (COORDINATES @ slowness)[:, np.newaxis])
    return np.fft.irfft(
        channels[:, np.newaxis] * delays[:, np.newaxis] * spectrum, NPTS
    )


def rayleigh(
    azimuth: float, velocity: float, ellipticity: float, seed: int = 0
) -> np.ndarray:
    """Generate a Rayleigh wave, which is retrograde if ellipticity < 0.

    If the motion is retrograde, the particle moves against the propagation
    direction at the top, i.e. up = cos(t) and radial = -sin(t).
    """
    phi, xi = np.radians([azimuth, ellipticity])
    radial = -1j * np.sin(xi)
    return wave(
        np.array([radial * np.cos(phi), radial * np.sin(phi), np.cos(xi)]),
        np.array([np.cos(phi), np.sin(phi), 0]) / velocity,
        free_surface=True,
        seed=seed,
    )


def love(azimuth: float, velocity: float, seed: int = 1) -> np.ndarray:
    """Generate a Love wave."""
    phi = np.radians(azimuth)
    return wave(
        np.array([-np.sin(phi), np.cos(phi), 0]),
        np.array([np.cos(phi), np.sin(phi), 0]) / velocity,
        free_surface=True,
        seed=seed,
    )


def set_up(
    data: np.ndarray,
    layout: str,
    noise: float = 0.05,
    rotation_noise: float = 0.05,
    **parameters: bool,
) -> MultiComponentBeamformingArray:
    """Set up an array with noisy data."""
    rng = np.random.default_rng(2)
    level = np.array([noise] * 3 + [rotation_noise] * 3) / SCALING_VELOCITY
    data = data + level[:, np.newaxis] * rng.normal(size=data.shape)
    streams = [
        Stream(
            [
                Trace(
                    data[station, CODES.index(code)],
                    {
                        "channel": code,
                        "starttime": START,
                        "sampling_rate": RATE,
                    },
                )
                for code in codes
            ]
        )
        for station, codes in enumerate(LAYOUTS[layout])
    ]
    array = MultiComponentBeamformingArray(
        coordinates=COORDINATES,
        scaling_velocity=SCALING_VELOCITY,
        **parameters,
    )
    array.add_data(streams)
    return array


def beamform(
    array: MultiComponentBeamformingArray, **parameters: object
) -> dict[str, BeamPower]:
    """Run the beamforming with default parameters."""
    return array.beamforming(
        **{"event_time": START, "frequency_band": BAND, "window": 100}
        | parameters
    )


@pytest.mark.parametrize("layout", LAYOUTS)
def test_overlapping_surface_waves(layout: str) -> None:
    """Rayleigh and Love waves that arrive simultaneously are separated."""
    array = set_up(rayleigh(60, 600, -35) + love(100, 700), layout)
    search = {"velocity": (300, 1200, 20), "azimuth": (0, 355, 5)}
    array.set_search_space("R", **search, ellipticity=(-85, 85, 10))
    array.set_search_space("L", **search)
    beams = beamform(array, number_of_sources=2)
    best = beams["R"].best()
    assert best["azimuth"] == pytest.approx(60, abs=5)
    assert best["velocity"] == pytest.approx(600, abs=20)
    assert best["ellipticity"] == pytest.approx(-35)
    best = beams["L"].best()
    assert best["azimuth"] == pytest.approx(100, abs=5)
    assert best["velocity"] == pytest.approx(700, abs=20)


@pytest.mark.parametrize("method", ["MUSIC", "MVDR", "BARTLETT"])
@pytest.mark.parametrize("ellipticity", [-65, -25, 25, 65])
def test_sense_of_rotation(method: str, ellipticity: float) -> None:
    """All methods distinguish between prograde and retrograde motion."""
    array = set_up(rayleigh(200, 600, ellipticity), "hybrid")
    array.set_search_space(
        "R",
        velocity=600.0,
        azimuth=(0, 355, 5),
        ellipticity=(-85, 85, 10),
    )
    best = beamform(array, method=method)["R"].best()
    assert best["azimuth"] == pytest.approx(200, abs=5)
    assert best["ellipticity"] == pytest.approx(ellipticity, abs=10)


@pytest.mark.parametrize("wave_type", ["P", "SV", "SH"])
def test_body_waves(wave_type: str) -> None:
    """The type and direction of body waves is recovered."""
    theta, phi = np.radians([30, 130])
    direction = np.array(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ]
    )
    transverse = np.array([-np.sin(phi), np.cos(phi), 0])
    motion = {
        "P": direction,
        "SH": transverse,
        "SV": np.cross(direction, transverse),
    }[wave_type]
    data = wave(motion, direction / 900, free_surface=False, seed=0)
    array = set_up(data, "hybrid", free_surface=False)
    for name in ("P", "SV", "SH"):
        array.set_search_space(
            name,
            velocity=(500, 1300, 100),
            azimuth=(0, 350, 10),
            inclination=(0, 80, 10),
        )
    beams = beamform(array)
    assert max(beams, key=lambda key: beams[key].best()["power"]) == wave_type
    best = beams[wave_type].best()
    assert (best["velocity"], best["azimuth"], best["inclination"]) == (
        900,
        130,
        30,
    )


def free_surface_motion(
    wave_type: str, p: float, vp: float, vs: float
) -> np.ndarray:
    """Solve the boundary conditions for an upgoing P- or SV-wave.

    Returns the radial and vertical motion for the horizontal slowness p and
    the time dependency exp(i * omega * t).
    """
    # The reflected P-wave decays with depth beyond the critical angle
    eta_p = np.conj(np.emath.sqrt(1 / vp**2 - p**2))
    eta_s = np.sqrt(1 / vs**2 - p**2)
    incident = {
        "P": ((p, eta_p), (p, eta_p)),
        "SV": ((p, eta_s), (-eta_s, p)),
    }[wave_type]
    waves = [incident, ((p, -eta_p), (p, -eta_p)), ((p, -eta_s), (eta_s, p))]
    tractions = np.array(
        [
            [
                vs**2 * (s_z * u_r + s_r * u_z),
                (vp**2 - 2 * vs**2) * s_r * u_r + vp**2 * s_z * u_z,
            ]
            for (s_r, s_z), (u_r, u_z) in waves
        ]
    )
    amplitudes = np.linalg.solve(tractions[1:].T, -tractions[0])
    motion = np.array([u for _, u in waves])
    return motion[0] + amplitudes @ motion[1:]


@pytest.mark.parametrize(
    ("wave_type", "inclination"),
    [
        ("P", 20.0),
        ("P", 60.0),
        ("SV", 20.0),
        ("SV", 40.0),
        ("SV", 45.0),
        ("SV", 65.0),
    ],
)
def test_body_waves_at_free_surface(
    wave_type: str, inclination: float
) -> None:
    """Steering vectors fulfill the boundary conditions of the surface.

    The critical angle of SV-waves is 35 degrees for this model.
    """
    vp, vs, azimuth = 1730.0, 1000.0, 130.0
    velocity = {"P": vp, "SV": vs}[wave_type]
    phi = np.radians(azimuth)
    p = np.sin(np.radians(inclination)) / velocity
    radial, up = free_surface_motion(wave_type, p, vp, vs)
    north, east = radial * np.cos(phi), radial * np.sin(phi)
    s_n, s_e = p * np.cos(phi), p * np.sin(phi)
    expected = np.array(
        [
            north / SCALING_VELOCITY,
            east / SCALING_VELOCITY,
            up / SCALING_VELOCITY,
            s_e * up,
            -s_n * up,
            (s_n * east - s_e * north) / 2,
        ]
    )
    delays = COORDINATES @ np.array([s_n, s_e, 0])
    expected = (
        np.exp(-2j * np.pi * 5 * delays)[:, np.newaxis] * expected
    ).ravel()
    array = set_up(love(100, 700), "6C")
    vector = array.compute_steering_vectors(
        wave_type,
        5.0,
        velocity=velocity,
        azimuth=azimuth,
        inclination=inclination,
        vp_to_vs=vp / vs,
    )[0]
    similarity = np.abs(np.vdot(expected, vector)) / (
        np.linalg.norm(expected) * np.linalg.norm(vector)
    )
    assert similarity == pytest.approx(1, abs=1e-9)


def test_different_amplification() -> None:
    """The gain of a station has no influence on the result."""
    data = rayleigh(60, 600, -35)
    power = []
    for gain in (1.0, 100.0):
        array = set_up(data, "hybrid", noise=0.0, rotation_noise=0.0)
        for trace in array.data[-3:]:
            trace.data = trace.data * gain
        array.set_search_space("R", velocity=600.0, azimuth=(0, 350, 10))
        power.append(beamform(array, method="BARTLETT")["R"].power)
    np.testing.assert_allclose(*power, atol=1e-12)


def test_noise_window() -> None:
    """Noisy rotations are ignored if the noise level is known."""
    data = rayleigh(60, 600, -35)
    data[..., : NPTS // 2] = 0.0
    array = set_up(data, "6C", rotation_noise=30.0)
    array.set_search_space(
        "R",
        velocity=(300, 1200, 20),
        azimuth=(0, 355, 5),
        ellipticity=(-85, 85, 10),
    )
    window = {"event_time": START + 15.5, "window": 60}
    ignored = beamform(array, **window)["R"].best()
    weighted = beamform(array, **window, noise_window=(START, START + 14))
    weighted = weighted["R"].best()
    assert weighted["azimuth"] == pytest.approx(60, abs=5)
    assert weighted["velocity"] == pytest.approx(600, abs=40)
    assert weighted["ellipticity"] == pytest.approx(-35, abs=10)
    # Without weights, the noise leads to a wrong ellipticity or velocity
    error = {
        key: abs(best["ellipticity"] + 35) + abs(best["velocity"] - 600)
        for key, best in {"ignored": ignored, "weighted": weighted}.items()
    }
    assert error["weighted"] < error["ignored"]


def test_single_component() -> None:
    """Vertical components yield the same result as BeamformingArray."""
    array = set_up(rayleigh(60, 600, -35), "3C")
    vertical = array.data.select(component="Z")
    array.add_data([Stream([trace]) for trace in vertical])
    array.set_search_space(
        "R", velocity=(300, 900, 100), azimuth=(0, 330, 30), ellipticity=0.0
    )
    reference = BeamformingArray(coordinates=COORDINATES)
    reference.add_data(vertical)
    reference.compute_steering_vectors(
        intra_array_velocity=(300, 900, 100),
        inclination=(90, 90, 1),
        azimuth=(0, 330, 30),
    )
    for method in ("MUSIC", "MVDR", "BARTLETT"):
        parameters = {
            "method": method,
            "event_time": START,
            "frequency_band": BAND,
            "window": 100,
        }
        np.testing.assert_allclose(
            array.beamforming(**parameters)["R"].power[..., 0],
            reference.beamforming(**parameters)[0].T,
            rtol=1e-6,
        )


def test_recorded_earthquake() -> None:
    """A single 6C station yields the direction of a real earthquake."""
    directory = Path(__file__).parents[1] / "example_data"
    recording = read(directory / "ROMY_gulf_of_alaska_teleseism.mseed")
    recording.detrend("linear")
    for trace in recording[:3]:
        trace.data /= 4500.0
    array = MultiComponentBeamformingArray(
        coordinates=np.zeros((1, 3)), scaling_velocity=4500.0
    )
    array.add_data([recording])
    array.set_search_space(
        "R",
        velocity=(3000, 5000, 100),
        azimuth=(0, 355, 5),
        ellipticity=(-85, 85, 5),
    )
    # Rayleigh waves, see the tutorial on this earthquake
    best = beamform(
        array,
        event_time=UTCDateTime(2018, 1, 23, 10, 8),
        frequency_band=(0.025, 0.045),
        window=15,
    )["R"].best()
    assert best["azimuth"] == pytest.approx(169, abs=45)
    assert best["ellipticity"] < 0


def test_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The result does not depend on how the search grid is split."""
    array = set_up(love(100, 700), "hybrid")
    array.set_search_space("L", velocity=(300, 900, 50), azimuth=(0, 350, 10))
    expected = beamform(array)["L"].power
    monkeypatch.setattr(array_processing, "CHUNK_SIZE", 100)
    np.testing.assert_allclose(beamform(array)["L"].power, expected)


def test_maximum() -> None:
    """The parameters are returned in the requested order."""
    power = np.random.default_rng(0).random((2, 3, 4, 5))
    power[0, 0, 0, 0] = np.nan
    axes = {
        name: np.arange(n)
        for name, n in zip("abcd", (2, 3, 4, 5), strict=True)
    }
    beam = BeamPower("P", power, axes)
    np.testing.assert_array_equal(
        beam.maximum("d", "a", "c"),
        np.nanmax(power, axis=1).transpose(2, 0, 1),
    )
    assert np.nanmax(power) == beam.best()["power"]


def test_wave_without_motion() -> None:
    """Love waves cannot be observed on vertical components."""
    array = set_up(rayleigh(60, 600, -35), "3C")
    array.add_data(
        [Stream([trace]) for trace in array.data.select(component="Z")]
    )
    array.set_search_space("L", velocity=600.0)
    with pytest.raises(ValueError, match="cannot be observed"):
        beamform(array)["L"].best()


def test_component_names() -> None:
    """The components can be specified if the channel codes are unknown."""
    array = set_up(love(100, 700), "3C")
    streams = [array.data[3 * i : 3 * i + 3] for i in range(4)]
    for trace in array.data:
        trace.stats.channel = ""
    with pytest.raises(ValueError, match="is unknown"):
        array.add_data(streams)
    with pytest.raises(ValueError, match="Invalid components"):
        array.add_data(streams, [("traN", "traN", "traZ")] * 4)
    with pytest.raises(ValueError, match="in common"):
        array.add_data(
            [stream[:1] for stream in streams], [["traN"]] * 3 + [["traE"]]
        )
    array.add_data(streams, [("traN", "traE", "traZ")] * 4)
    assert array.channels[4] == (1, "traE")


def test_invalid_input() -> None:
    """Missing or inconsistent input yields a clear error."""
    array = set_up(love(100, 700), "hybrid")
    with pytest.raises(ValueError, match="set_search_space"):
        beamform(array)
    with pytest.raises(ValueError, match="Invalid wave type"):
        array.set_search_space("X", velocity=600.0)
    array.set_search_space("L", velocity=600.0)
    with pytest.raises(ValueError, match="number of sources"):
        beamform(array, number_of_sources=15)
    with pytest.raises(ValueError, match="entire time window"):
        beamform(array, event_time=START + 25)
    array.data[4].stats.starttime += 0.5 / RATE
    with pytest.raises(ValueError, match="same sampling times"):
        beamform(array)
    with pytest.raises(TypeError, match="one Stream for each station"):
        array.add_data(array.data)
    with pytest.raises(ValueError, match="no data attached"):
        beamform(MultiComponentBeamformingArray(coordinates=COORDINATES))


@pytest.mark.parametrize("method", ["MUSIC", "BARTLETT"])
def test_whitening(method: str) -> None:
    """Whitening reduces the bias in case of a steep spectrum."""
    data = rayleigh(60, 600, -35)
    f = np.fft.rfftfreq(NPTS, 1 / RATE)
    slope = (np.maximum(f, 0.5) / np.mean(BAND)) ** 4 * (f < 15)
    data = np.fft.irfft(np.fft.rfft(data) * slope, NPTS)
    array = set_up(data, "3C", noise=1e-3)
    array.set_search_space(
        "R", velocity=(300, 1200, 10), azimuth=60, ellipticity=-35
    )
    original = [trace.data.copy() for trace in array.data]
    velocity = {
        whiten: np.array(
            [
                beamform(
                    array,
                    method=method,
                    event_time=START + start,
                    window=8,
                    whiten=whiten,
                )["R"].best()["velocity"]
                for start in np.arange(0, 28, 2)
            ]
        )
        for whiten in (True, False)
    }
    error = {key: abs(v.mean() / 600 - 1) for key, v in velocity.items()}
    assert error[True] < 0.04
    assert error[False] > 0.08
    # The data of the array is not modified
    for trace, expected in zip(array.data, original, strict=True):
        np.testing.assert_array_equal(trace.data, expected)


def test_whitening_with_noise_window() -> None:
    """Whitening can be combined with a noise window."""
    array = set_up(rayleigh(60, 600, -35), "hybrid")
    array.set_search_space(
        "R", velocity=(300, 1200, 20), azimuth=(0, 355, 5), ellipticity=-35
    )
    best = beamform(array, noise_window=(START, START + 20), whiten=True)[
        "R"
    ].best()
    assert best["velocity"] == pytest.approx(600, abs=20)
    assert best["azimuth"] == pytest.approx(60, abs=5)


def test_whitening_single_component() -> None:
    """Whitening also reduces the bias of single-component beamforming."""
    data = rayleigh(60, 600, -35)[:, 2]
    f = np.fft.rfftfreq(NPTS, 1 / RATE)
    slope = (np.maximum(f, 0.5) / np.mean(BAND)) ** 4 * (f < 15)
    data = np.fft.irfft(np.fft.rfft(data) * slope, NPTS)
    array = BeamformingArray(coordinates=COORDINATES)
    array.add_data(
        Stream(
            [
                Trace(row, {"starttime": START, "sampling_rate": RATE})
                for row in data
            ]
        )
    )
    velocities = np.arange(300, 1210, 10)
    array.compute_steering_vectors(
        inclination=(90, 90, 1),
        azimuth=(60, 60, 1),
        intra_array_velocity=(300, 1200, 10),
    )
    error = {}
    for whiten in (True, False):
        best = [
            velocities[
                np.argmax(
                    array.beamforming(
                        method="BARTLETT",
                        event_time=START + start,
                        frequency_band=BAND,
                        window=8,
                        whiten=whiten,
                    ).ravel()
                )
            ]
            for start in np.arange(0, 28, 2)
        ]
        error[whiten] = abs(np.mean(best) / 600 - 1)
    assert error[True] < 0.04
    assert error[False] > 0.08
