# Copyright (C) 2022 The TwistPy Developers
"""Tests of the array design tool."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.optimize import minimize

from twistpy.array_design import ArrayDesign

ANGLES = np.radians(np.arange(0, 360, 72))
RING = 25 * np.stack([np.cos(ANGLES), np.sin(ANGLES), 0 * ANGLES], axis=1)
COORDINATES = np.vstack([np.zeros((1, 3)), RING])
HYBRID = ["6C"] + 5 * ["3C"]
SCALING_VELOCITY = 500.0


@pytest.mark.parametrize("wave_type", ["L", "R"])
@pytest.mark.parametrize("components", ["3C", "6C", HYBRID])
def test_precision_of_simulated_estimates(
    wave_type: str, components: str | list
) -> None:
    """The errors of maximum-likelihood estimates agree with the prediction."""
    rng = np.random.default_rng(0)
    design = ArrayDesign(COORDINATES, components, SCALING_VELOCITY)
    f, snr, snapshots = 3.0, 20.0, 4
    true = {"velocity": 400.0, "azimuth": 35.0, "ellipticity": -40.0}
    if wave_type == "L":
        del true["ellipticity"]
    errors = design.precision(
        wave_type, frequency=f, snr=snr, snapshots=snapshots, **true
    )
    scale = np.array([float(errors[name]) for name in true])
    center = np.array(list(true.values()))
    wave = snr * design._vectors(wave_type, f, **true)[0]  # noqa: SLF001

    def misfit(x: np.ndarray, data: np.ndarray) -> float:
        values = dict(zip(true, center + scale * x, strict=True))
        vector = design._vectors(  # noqa: SLF001
            wave_type, f, **values
        )[0]
        vector /= np.linalg.norm(vector)
        return -np.sum(np.abs(data @ vector.conj()) ** 2)

    estimates = []
    for _ in range(300):
        phase = np.exp(2j * np.pi * rng.random((snapshots, 1)))
        noise = rng.normal(size=(2, snapshots, wave.size)) / np.sqrt(2)
        data = phase * wave + noise[0] + 1j * noise[1]
        estimates.append(
            minimize(misfit, np.zeros(center.size), (data,), "Powell").x
        )
    # The estimates are scaled by the predicted errors
    np.testing.assert_allclose(np.std(estimates, axis=0), 1, rtol=0.15)
    np.testing.assert_allclose(np.mean(estimates, axis=0), 0, atol=0.25)


def test_precision_of_vertical_array() -> None:
    """The errors of vertical sensors agree with the analytical solution."""
    f, velocity, snr, ellipticity = 2.0, 600.0, 10.0, -40.0
    errors = ArrayDesign(COORDINATES, [["traZ"]] * 6).precision(
        "R",
        frequency=f,
        velocity=velocity,
        azimuth=20.0,
        ellipticity=ellipticity,
        snr=snr,
    )
    # The five stations of the ring have the same moment in all directions
    moment = 5 * 25.0**2 / 2
    wavenumber = 2 * np.pi * f / velocity
    expected = 1 / (
        snr
        * np.cos(np.radians(ellipticity))
        * wavenumber
        * np.sqrt(2 * moment)
    )
    np.testing.assert_allclose(errors["velocity"], velocity * expected, 1e-4)
    np.testing.assert_allclose(errors["azimuth"], np.degrees(expected), 1e-4)
    assert np.isinf(errors["ellipticity"])


@pytest.mark.parametrize("wave_type", ["L", "R"])
def test_single_station(wave_type: str) -> None:
    """The velocity can only be measured with rotational components."""
    wave = {"frequency": [1.0, 5.0], "velocity": 400.0}
    station = np.zeros((1, 3))
    errors_3c = ArrayDesign(station).precision(wave_type, **wave)
    errors_6c = ArrayDesign(station, "6C", SCALING_VELOCITY).precision(
        wave_type, **wave
    )
    assert np.isinf(errors_3c["velocity"]).all()
    assert np.isfinite(errors_3c["azimuth"]).all()
    assert all(np.isfinite(error).all() for error in errors_6c.values())
    # There are no time delays, so the errors do not depend on the frequency
    np.testing.assert_allclose(*errors_6c["velocity"])


def test_six_component_station_helps_at_low_frequencies() -> None:
    """The rotations are most useful if the wavelength is long."""
    wave = {"frequency": [0.2, 10.0], "velocity": [1500.0, 300.0]}
    arrays = [
        ArrayDesign(COORDINATES, components, SCALING_VELOCITY)
        for components in ("3C", HYBRID)
    ]
    only_3c, hybrid = (a.precision("L", **wave)["velocity"] for a in arrays)
    gain = only_3c / hybrid
    assert (gain >= 1).all()
    assert gain[0] > 2
    assert gain[1] < 1.1


def test_precision_scales_with_snr_and_snapshots() -> None:
    """The errors decrease with the SNR and the number of snapshots."""
    design = ArrayDesign(COORDINATES)
    errors = design.precision(
        "R",
        frequency=5.0,
        velocity=400.0,
        snr=[10, 20, 10],
        snapshots=[1, 1, 4],
    )
    for error in errors.values():
        np.testing.assert_allclose(error[1:], error[0] / 2)


@pytest.mark.parametrize("wave_type", ["L", "R"])
@pytest.mark.parametrize("components", ["3C", HYBRID])
def test_response_peaks_at_wave(
    wave_type: str, components: str | list
) -> None:
    """The largest beam power belongs to the true wave."""
    response = ArrayDesign(COORDINATES, components, SCALING_VELOCITY).response(
        wave_type, frequency=5.0, velocity=400.0, azimuth=30.0
    )
    north, east = np.unravel_index(
        np.nanargmax(response.power), response.power.shape
    )
    step = np.diff(response.slowness)[0]
    np.testing.assert_allclose(
        response.slowness[[north, east]],
        np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)]) / 400,
        atol=step,
    )
    assert np.nanmax(response.power) == pytest.approx(1, abs=0.02)


def test_sidelobe_level_of_regular_grid() -> None:
    """Aliasing occurs if the stations are too far apart."""
    north, east = np.meshgrid(np.arange(4) * 20.0, np.arange(4) * 20.0)
    coordinates = np.stack([north.ravel(), east.ravel(), np.zeros(16)], axis=1)
    vertical = ArrayDesign(coordinates, [["traZ"]] * 16)

    def level(design: ArrayDesign, frequency: float) -> float:
        # Waves with a wavelength between 20 m and infinity are tested
        return design.response(
            "R", frequency=frequency, velocity=400.0, minimum_velocity=200.0
        ).sidelobe_level()

    # The first alias has a slowness of 1 / (20 m * f) - 1 / (400 m/s), which
    # is only within the tested range above 6.7 Hz
    assert level(vertical, 3.0) < 0.3
    assert level(vertical, 14.0) > 0.95
    # The rotations reduce the ambiguity
    design = ArrayDesign(coordinates, "6C", SCALING_VELOCITY)
    assert level(design, 14.0) < 0.95


def test_response_is_limited_to_tested_velocities() -> None:
    """Velocities below the minimum are not included."""
    response = ArrayDesign(COORDINATES).response(
        "L", frequency=5.0, velocity=400.0, minimum_velocity=250.0
    )
    velocity = 1 / np.hypot(*np.meshgrid(response.slowness, response.slowness))
    np.testing.assert_array_equal(np.isnan(response.power), velocity < 250)


def test_response_with_unknown_ellipticity() -> None:
    """The response of Rayleigh waves agrees with a grid search."""
    design = ArrayDesign(COORDINATES, HYBRID, SCALING_VELOCITY)
    response = design.response(
        "R", frequency=5.0, velocity=400.0, azimuth=30.0, number_of_points=10
    )
    wave = {"velocity": 400.0, "azimuth": 30.0, "ellipticity": -40.0}
    true = design._vectors("R", 5.0, **wave)[0]  # noqa: SLF001
    angles = np.arange(-90, 90, 0.5)
    expected = np.full_like(response.power, np.nan)
    for i, j in np.argwhere(np.isfinite(response.power)):
        north, east = response.slowness[[i, j]]
        tested = design._vectors(  # noqa: SLF001
            "R",
            5.0,
            velocity=np.full(angles.size, 1 / np.hypot(north, east)),
            azimuth=np.full(angles.size, np.degrees(np.arctan2(east, north))),
            ellipticity=angles,
        )
        fit = np.abs(tested.conj() @ true) / np.linalg.norm(tested, axis=1)
        expected[i, j] = np.max(fit / np.linalg.norm(true)) ** 2
    np.testing.assert_allclose(response.power, expected, atol=1e-4)


def test_opposite_direction_of_rayleigh_waves() -> None:
    """Only the rotations distinguish retrograde from prograde motion."""

    def level(components: str) -> float:
        design = ArrayDesign([0, 0, 0], components, SCALING_VELOCITY)
        return design.response(
            "R", frequency=5.0, velocity=400.0
        ).sidelobe_level()

    assert level("3C") == pytest.approx(1, abs=1e-3)
    assert level("6C") < 0.9


@pytest.mark.parametrize("wave_type", ["L", "R"])
def test_opposite_direction_is_a_sidelobe(wave_type: str) -> None:
    """The side lobe of a small array is found for all azimuths."""
    design = ArrayDesign(RING, "3C")
    levels = [
        design.response(
            wave_type,
            frequency=2.0,
            velocity=700.0,
            azimuth=azimuth,
            minimum_velocity=200.0,
        ).sidelobe_level()
        for azimuth in range(0, 360, 15)
    ]
    assert min(levels) > 0.6
    assert np.ptp(levels) < 0.1


def test_long_wavelengths_have_no_sidelobes() -> None:
    """There is only one lobe if the array is much smaller than the wave."""
    response = ArrayDesign(COORDINATES, [["traZ"]] * 6).response(
        "R", frequency=0.5, velocity=1000.0
    )
    assert response.sidelobe_level() == 0


def test_wavelength_limits() -> None:
    """The limits are obtained from the distances between the stations."""
    limits = ArrayDesign(COORDINATES).wavelength_limits
    assert limits == pytest.approx((50, 3 * 50 * np.sin(np.radians(72))))
    assert ArrayDesign([0, 0, 0]).wavelength_limits is None


def test_plots() -> None:
    """The plots can be created."""
    design = ArrayDesign(COORDINATES, HYBRID, SCALING_VELOCITY)
    design.plot_layout(show=False)
    design.response("L", frequency=5.0, velocity=400.0).plot(show=False)
    _, ax = plt.subplots()
    assert design.plot_layout(ax, show=False) is ax
    plt.close("all")


@pytest.mark.parametrize(
    "arguments",
    [
        {"coordinates": np.zeros((2, 2))},
        {"coordinates": COORDINATES, "components": ["3C"]},
        {"coordinates": COORDINATES, "components": "4C"},
        {"coordinates": np.zeros((1, 3)), "components": [["traZ", "traZ"]]},
        {"coordinates": COORDINATES, "scaling_velocity": 0.0},
    ],
)
def test_invalid_array(arguments: dict) -> None:
    """Invalid arrays raise an error."""
    with pytest.raises(ValueError, match=r"[Mm]ust|does not agree"):
        ArrayDesign(**arguments)


@pytest.mark.parametrize(
    ("wave_type", "arguments"),
    [
        ("P", {}),
        ("L", {"frequency": 0.0}),
        ("L", {"velocity": -1.0}),
        ("L", {"snr": 0.0}),
    ],
)
def test_invalid_wave(wave_type: str, arguments: dict) -> None:
    """Invalid wave parameters raise an error."""
    wave = {"frequency": 5.0, "velocity": 400.0} | arguments
    design = ArrayDesign(COORDINATES)
    with pytest.raises(ValueError, match=r"[Mm]ust"):
        design.precision(wave_type, **wave)


def test_invalid_minimum_velocity() -> None:
    """The tested velocities need to include the wave."""
    with pytest.raises(ValueError, match="minimum velocity"):
        ArrayDesign(COORDINATES).response(
            "L", frequency=5.0, velocity=400.0, minimum_velocity=500.0
        )
