# Copyright (C) 2022 The TwistPy Developers
"""Tests of the dispersion analysis with arrays and of its statistics."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from obspy.core import Stream, Trace, UTCDateTime

from twistpy.array_dispersion import ArrayDispersionAnalysis
from twistpy.array_processing import MultiComponentBeamformingArray
from twistpy.polarization import PolarizationModel6C
from twistpy.polarization.statistics import parameter_statistics

CHANNELS = ["HHN", "HHE", "HHZ", "HJN", "HJE", "HJZ"]
SCALING_VELOCITY = 500.0
DELTA = 0.02
COORDINATES = np.array(
    [[0.0, 0.0, 0.0], [25.0, 0.0, 0.0], [-12.0, 21.0, 0.0], [-13.0, -20.0, 0]]
)
LAYOUTS = {
    "3C": (3, 3, 3, 3),
    "6C": (6, 6, 6, 6),
    "hybrid": (6, 3, 3, 3),
    "single station": (6,),
}
TRUTH = {
    "L": {"velocity": 520.0, "azimuth": 72.0},
    "R": {"velocity": 430.0, "azimuth": 222.0, "ellipticity": -35.0},
}


def make_array(
    wave_type: str,
    layout: tuple[int, ...] = LAYOUTS["hybrid"],
    noise: float = 0.05,
    duration: float = 60.0,
) -> MultiComponentBeamformingArray:
    """Generate an array that records a single surface wave."""
    rng = np.random.default_rng(3)
    size = int(duration / DELTA)
    truth = TRUTH[wave_type]
    velocity, azimuth = truth["velocity"], truth["azimuth"]
    model = PolarizationModel6C(
        wave_type,
        vl=velocity,
        vr=velocity,
        phi=azimuth,
        xi=truth.get("ellipticity", 0.0),
        scaling_velocity=SCALING_VELOCITY,
    )
    coordinates = COORDINATES[: len(layout)]
    angle = np.radians(azimuth)
    delays = coordinates @ [np.cos(angle), np.sin(angle), 0.0] / velocity
    f = np.fft.rfftfreq(size, DELTA)
    spectrum = np.fft.rfft(rng.normal(size=size)) * np.exp(
        -2j * np.pi * f * delays[:, np.newaxis, np.newaxis]
    )
    data = np.fft.irfft(
        model.polarization.conj().reshape(1, 6, 1) * spectrum, size
    )
    data += noise * rng.normal(size=data.shape)
    array = MultiComponentBeamformingArray(
        coordinates=coordinates, scaling_velocity=SCALING_VELOCITY
    )
    array.add_data(
        [
            Stream(
                [
                    Trace(station[i], {"channel": channel, "delta": DELTA})
                    for i, channel in enumerate(CHANNELS[:number])
                ]
            )
            for station, number in zip(data, layout, strict=True)
        ]
    )
    return array


def analyze(
    array: MultiComponentBeamformingArray, **parameters: object
) -> ArrayDispersionAnalysis:
    """Run the analysis in two frequency bands."""
    return ArrayDispersionAnalysis(
        array,
        **{
            "velocity": (200, 1000, 20),
            "azimuth": (0, 360, 5),
            "fmin": 4.5,
            "fmax": 8.0,
            "octaves": 0.5,
            "verbose": False,
        }
        | parameters,
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("wave_type", ["L", "R"])
def test_wave_parameters(wave_type: str, layout: str) -> None:
    """All types of arrays yield the correct wave type and parameters."""
    analysis = analyze(make_array(wave_type, LAYOUTS[layout]))
    truth = TRUTH[wave_type]
    suffix = wave_type.lower()
    expected_parameters = {
        "c_" + suffix: (truth["velocity"], 15),
        "phi_" + suffix: (truth["azimuth"], 2),
    }
    if wave_type == "R":
        expected_parameters["xi"] = (truth["ellipticity"], 2)
    for parameters in analysis.parameters:
        assert np.mean(parameters["wave_types"] == wave_type) > 0.9
    for name, (expected, tolerance) in expected_parameters.items():
        median = analysis.statistics(name).median
        np.testing.assert_allclose(median, expected, atol=tolerance)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("wave_type", ["L", "R"])
def test_agreement_with_beamforming(wave_type: str, *, weighted: bool) -> None:
    """The closed form of the ellipticity angle agrees with a grid search."""
    array = make_array(wave_type, noise=0.3)
    noise_window = (UTCDateTime(1), UTCDateTime(40)) if weighted else None
    analysis = analyze(
        array, fmin=7.0, noise_window=noise_window, whiten=False
    )
    array.set_search_space(
        wave_type,
        velocity=(200, 1000, 20),
        azimuth=(0, 355, 5),
        ellipticity=(-90, 90, 1),
    )
    band = (analysis.f_lower[0], analysis.f_higher[0])
    beam = array.beamforming(
        "BARTLETT",
        event_time=UTCDateTime(0),
        frequency_band=band,
        window=10 * np.mean(band) / analysis.f[0],
        noise_window=noise_window,
    )[wave_type].best()
    suffix = wave_type.lower()
    parameters = analysis.parameters[0]
    assert parameters["c_" + suffix][0] == pytest.approx(
        beam["velocity"], abs=11
    )
    assert parameters["phi_" + suffix][0] == pytest.approx(
        beam["azimuth"], abs=3
    )
    if wave_type == "R":
        assert parameters["xi"][0] == pytest.approx(beam["ellipticity"], abs=1)


def test_whitening_reduces_leakage() -> None:
    """Strong spectral peaks do not bias the velocity in other bands."""
    array = make_array("R", noise=1e-4, duration=200.0)
    # Energy is concentrated at 5 Hz, i.e. below the frequency of interest
    f = np.fft.rfftfreq(array.data[0].stats.npts, DELTA)
    peak = 0.02 + np.exp(-(((f - 5.0) / 0.4) ** 2))
    for trace in array.data:
        trace.data = np.fft.irfft(np.fft.rfft(trace.data) * peak)
    errors = {}
    for whiten in (True, False):
        analysis = analyze(
            array,
            fmin=6.0,
            fmax=6.5,
            octaves=0.25,
            window={"number_of_periods": 6, "overlap": 0.5},
            whiten=whiten,
        )
        velocity = analysis.statistics("c_r").median[0]
        errors[whiten] = abs(velocity / TRUTH["R"]["velocity"] - 1)
    assert errors[True] < 0.02
    assert errors[False] > 0.05


def test_data_gaps_are_skipped() -> None:
    """Windows without data do not contain estimates."""
    array = make_array("L")
    for trace in array.data:
        trace.data[:1000] = 0.0
    parameters = analyze(array).parameters[0]
    assert (parameters["wave_types"][:5] == "Noise").all()
    assert np.isnan(parameters["c_l"][:5]).all()
    assert (parameters["wave_types"][-5:] == "L").all()


def test_estimates_at_the_velocity_limit_are_rejected() -> None:
    """Waves with a velocity outside of the range are not detected."""
    analysis = analyze(make_array("L"), velocity=(200, 400, 20))
    for name in ("c_l", "c_r"):
        velocity = analysis.parameters[0][name]
        assert np.isnan(velocity).mean() > 0.9


def make_two_modes() -> MultiComponentBeamformingArray:
    """Generate an array that records two Rayleigh wave modes together.

    Both modes are always excited by the same source. The sources are located
    in different directions and at different distances.
    """
    rng = np.random.default_rng(0)
    angles = np.radians(np.arange(0, 360, 60))
    ring = 60 * np.stack([np.cos(angles), np.sin(angles), 0 * angles], axis=1)
    coordinates = np.vstack([np.zeros((1, 3)), 0.4 * ring[::2], ring])
    size = 1000
    f = np.fft.rfftfreq(size, DELTA)
    segments = []
    for _ in range(40):
        azimuth, distance = rng.uniform(0, 360), rng.uniform(200, 1500)
        angle = np.radians(azimuth)
        position = distance + coordinates @ [np.cos(angle), np.sin(angle), 0]
        source = np.fft.rfft(rng.normal(size=size))
        segment = 0.05 * rng.normal(size=(len(coordinates), 3, size))
        for velocity, ellipticity, amplitude in (
            (400.0, -40.0, 1.0),
            (600.0, 30.0, 0.7),
        ):
            model = PolarizationModel6C(
                "R", vr=velocity, phi=azimuth, xi=ellipticity
            )
            delay = position[:, np.newaxis, np.newaxis] / velocity
            polarization = model.polarization[:3].conj().reshape(1, 3, 1)
            segment += np.fft.irfft(
                amplitude
                * polarization
                / np.linalg.norm(polarization)
                * source
                * np.exp(-2j * np.pi * f * delay),
                size,
            )
        segments.append(segment)
    array = MultiComponentBeamformingArray(coordinates=coordinates)
    array.add_data(
        [
            Stream(
                [
                    Trace(trace, {"channel": channel, "delta": DELTA})
                    for trace, channel in zip(
                        station, CHANNELS[:3], strict=True
                    )
                ]
            )
            for station in np.concatenate(segments, axis=-1)
        ]
    )
    return array


def test_modes_are_separated() -> None:
    """The stacked beam power contains the weaker mode as well."""
    analysis = analyze(make_two_modes(), fmin=9.0, fmax=12.0, octaves=0.25)
    velocities = analysis.modes("R")
    np.testing.assert_allclose(velocities[:, 0], 400, atol=20)
    np.testing.assert_allclose(velocities[:, 1], 600, atol=20)
    # There are no Love waves in the data
    assert np.isnan(analysis.modes("L", prominence=0.2)).all()
    # Only the strongest mode is left
    assert analysis.modes("R", number_of_modes=1).shape == (len(velocities), 1)
    with pytest.raises(ValueError, match="Invalid wave type"):
        analysis.modes("P")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("wave_type", ["L", "R"])
def test_stacked_beam_power(wave_type: str, layout: str) -> None:
    """The maximum of the stacked beam power belongs to the wave."""
    analysis = analyze(make_array(wave_type, LAYOUTS[layout]))
    power = analysis.beam_power[wave_type]
    assert power.shape == (len(analysis.f), len(analysis.velocity))
    np.testing.assert_allclose(
        analysis.velocity[np.argmax(power, axis=1)],
        TRUTH[wave_type]["velocity"],
        rtol=0.08,
    )
    other = analysis.beam_power["R" if wave_type == "L" else "L"]
    assert (power.max(axis=1) > 2 * other.max(axis=1)).all()


def test_plot_beam_power() -> None:
    """The picked modes are marked in the plot of the beam power."""
    analysis = analyze(make_array("L"))
    analysis.plot_beam_power(number_of_modes=1, show=False)
    ax = plt.gcf().axes[0]
    assert ax.get_title() == "Love"
    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(), analysis.modes("L", number_of_modes=1)[:, 0]
    )


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"window": {"number_of_periods": 5, "overlap": 1.0}}, "overlap"),
        ({"velocity": (200, 220, 20)}, "velocity range"),
        ({"fmax": 25.0}, "Nyquist"),
        ({"fmin": 9.0}, "frequency bands"),
        ({"window": {"number_of_periods": 1e4, "overlap": 0.0}}, "shorter"),
    ],
)
def test_invalid_parameters(parameters: dict, message: str) -> None:
    """Invalid parameters are explained."""
    with pytest.raises(ValueError, match=message):
        analyze(make_array("L"), **parameters)


def test_single_station_needs_rotations() -> None:
    """A single 3C station does not constrain the velocity."""
    with pytest.raises(ValueError, match="several stations"):
        analyze(make_array("L", (3,)))
    empty = MultiComponentBeamformingArray(coordinates=COORDINATES)
    with pytest.raises(ValueError, match="no data"):
        analyze(empty)


def test_plots() -> None:
    """The median and its uncertainty are plotted."""
    analysis = analyze(make_array("R"))
    analysis.plot(show=False, velocity_range=(0, 1000), confidence=0.9)
    axes = plt.gcf().axes
    labels = axes[0].get_legend_handles_labels()[1]
    assert "Median (90% confidence)" in labels
    assert "Longest wavelength" in labels
    assert axes[6].get_ylabel() == "Explained fraction of power"
    analysis.plot_baz(freq=8.0, show=False)
    rayleigh = plt.gcf().axes[1]
    back_azimuth = np.degrees(rayleigh.lines[0].get_xdata()[0]) % 360
    assert back_azimuth == pytest.approx(TRUTH["R"]["azimuth"] - 180, abs=2)
    # There is no preferred direction without any detections
    assert not plt.gcf().axes[0].lines


def test_plotted_distribution() -> None:
    """The distribution is normalized and centered at each frequency."""
    analysis = analyze(make_array("R"))
    rng = np.random.default_rng(0)
    # Different widths, and too few estimates at the last frequency
    for parameters, width in zip(analysis.parameters, (5, 50), strict=True):
        number = len(parameters["dop"])
        parameters["dop"][:] = 1.0
        parameters["c_r"][:] = rng.normal(500, width, number)
        parameters["c_l"][:] = np.nan
        parameters["c_l"][:3] = 500.0
    analysis.plot(show=False, velocity_range=(0, 1000), nbins=100)
    love, rayleigh = (ax.collections[0] for ax in plt.gcf().axes[:2])
    assert not love.get_array().any()
    density = np.reshape(rayleigh.get_array(), (100, 2))
    np.testing.assert_allclose(density.max(axis=0), 1)
    assert rayleigh.get_clim() == (0, 1)
    np.testing.assert_allclose(np.argmax(density, axis=0), 49.5, atol=4)
    assert (density > 0.1)[:, 0].sum() < (density > 0.1)[:, 1].sum()


def test_ellipticity_angles_are_not_connected_across_the_limit() -> None:
    """Angles of -89 and 89 degrees are not connected by a line."""
    analysis = analyze(make_array("R"))
    for parameters, angle in zip(
        analysis.parameters, (-89.0, 89.0), strict=True
    ):
        parameters["xi"][:] = angle
    analysis.plot(show=False)
    ax = plt.gcf().axes[2]
    for line in ax.lines:
        if line.get_linestyle() in {"-", ":"} and len(line.get_ydata()) > 0:
            assert np.ptp(line.get_ydata()) < 90


def test_statistics_selection() -> None:
    """Only reliable estimates within the limits are used."""
    analysis = analyze(make_array("L"))
    everything = analysis.statistics("c_l", dop_min=0.0)
    assert (everything.number > 0).all()
    assert (analysis.statistics("c_l", dop_min=1.0).number == 0).all()
    outside = analysis.statistics("c_l", limits=(0, 100))
    assert (outside.number == 0).all()
    assert np.isnan(outside.median).all()
    with pytest.raises(ValueError, match="Invalid parameter"):
        analysis.statistics("velocity")


@pytest.mark.parametrize(
    ("name", "expected"), [("c_l", 400.0), ("xi", 88.0), ("phi_l", 2.0)]
)
def test_confidence_interval(name: str, expected: float) -> None:
    """The confidence interval contains the true value with its probability.

    The estimates of overlapping windows are correlated, some are missing, and
    the angles are close to the limits of their range.
    """
    period = {"c_l": np.inf, "xi": 180.0, "phi_l": 360.0}[name]
    rng = np.random.default_rng(5)
    noise = rng.normal(size=(200, 401))
    values = expected + 14 * (noise[:, 1:] + noise[:, :-1])
    if name != "c_l":
        lowest = -90.0 if name == "xi" else 0.0
        values = (values - lowest) % period + lowest
    values[rng.random(values.shape) < 0.5] = np.nan
    statistics = parameter_statistics(
        name,
        np.arange(200),
        list(values),
        overlap=0.5,
        number_of_samples=300,
    )

    def deviation(angles: np.ndarray) -> np.ndarray:
        difference = angles - expected
        if name == "c_l":
            return difference
        return (difference + period / 2) % period - period / 2

    covered = (deviation(statistics.ci_lower) <= 0) & (
        deviation(statistics.ci_upper) >= 0
    )
    assert 0.87 < covered.mean() < 0.99
    assert np.mean(statistics.standard_error) == pytest.approx(
        np.std(deviation(statistics.median)), rel=0.2
    )
    # The spread is the standard deviation of the normal distribution
    spread = (statistics.spread_upper - statistics.spread_lower) / 2
    assert np.mean(spread) == pytest.approx(14 * np.sqrt(2), rel=0.05)
    assert (statistics.ci_lower <= statistics.median).all()
    assert (statistics.ci_upper >= statistics.median).all()


def test_overlap_increases_the_uncertainty() -> None:
    """Overlapping windows are not treated as independent estimates."""
    values = np.repeat(np.random.default_rng(0).normal(size=100), 10)
    errors = [
        parameter_statistics(
            "c_l", np.ones(1), [values], overlap=overlap
        ).standard_error[0]
        for overlap in (0.0, 0.9)
    ]
    assert errors[1] > 1.1 * errors[0]


def test_uncertainty_needs_enough_estimates() -> None:
    """There is no confidence interval if it would not be reliable."""
    rng = np.random.default_rng(0)
    few = np.full(100, np.nan)
    few[:4] = 300.0
    statistics = parameter_statistics(
        "c_l", np.arange(3), [few, np.full(100, np.nan), np.ones(0)]
    )
    np.testing.assert_array_equal(statistics.number, [4, 0, 0])
    np.testing.assert_array_equal(statistics.median, [300, np.nan, np.nan])
    assert np.isnan(statistics.ci_lower).all()
    # Waves from all directions do not have a preferred direction
    uniform = parameter_statistics(
        "phi_l", np.ones(1), [rng.permutation(np.linspace(0, 359, 360))]
    )
    assert uniform.concentration[0] < 0.01
    assert np.isnan(uniform.ci_lower[0])
    with pytest.raises(ValueError, match="confidence level"):
        parameter_statistics("c_l", np.ones(1), [few], confidence=95)
