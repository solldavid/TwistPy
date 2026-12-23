# Copyright (C) 2022 The TwistPy Developers
"""Tests of the six-component polarization analysis."""

import sys
import tracemalloc
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from obspy.core import Trace, read

from twistpy.polarization import (
    DispersionAnalysis,
    EstimatorConfiguration,
    PolarizationModel6C,
    SupportVectorMachine,
    TimeDomainAnalysis6C,
    TimeFrequencyAnalysis6C,
    _common,
    machinelearning,
)

rng = np.random.default_rng(1)

data = rng.random((20, 6))

tra_n = Trace(data=data[:, 0], header={"starttime": 0, "delta": 1})
tra_e = Trace(data=data[:, 1], header={"starttime": 0, "delta": 1})
tra_z = Trace(data=data[:, 2], header={"starttime": 0, "delta": 1})
rot_n = Trace(data=data[:, 3], header={"starttime": 0, "delta": 1})
rot_e = Trace(data=data[:, 4], header={"starttime": 0, "delta": 1})
rot_z = Trace(data=data[:, 5], header={"starttime": 0, "delta": 1})

WAVE_TYPES = ["R", "L", "P", "SV", "SH"]
METHODS = ["DOT", "MUSIC", "MVDR", "BARTLETT"]


def configure(method: str, **parameters: object) -> EstimatorConfiguration:
    """Set up a coarse grid search."""
    return EstimatorConfiguration(
        **{
            "wave_types": WAVE_TYPES,
            "method": method,
            "use_ml_classification": False,
            "vp": (1000, 2000, 200),
            "vp_to_vs": (1.7, 2.1, 0.2),
            "vs": (100, 500, 200),
            "vl": (200, 400, 100),
            "vr": (200, 400, 100),
            "phi": (0, 360, 180),
            "xi": (-90, 90, 90),
            "theta": (0, 80, 40),
        }
        | parameters
    )


def test_tda() -> None:
    """Run all methods in the time domain."""
    window = {"window_length_seconds": 5.0, "overlap": 1.0}
    tda = TimeDomainAnalysis6C(
        traN=tra_n,
        traE=tra_e,
        traZ=tra_z,
        rotN=rot_n,
        rotE=rot_e,
        rotZ=rot_z,
        scaling_velocity=1.0,
        free_surface=True,
        window=window,
        verbose=False,
    )

    for method in METHODS:
        tda.polarization_analysis(estimator_configuration=configure(method))


def test_tfa() -> None:
    """Run all methods in the time-frequency domain."""
    window = {"number_of_periods": 1.0, "frequency_extent": 0.01}
    tfa = TimeFrequencyAnalysis6C(
        traN=tra_n,
        traE=tra_e,
        traZ=tra_z,
        rotN=rot_n,
        rotE=rot_e,
        rotZ=rot_z,
        scaling_velocity=1.0,
        free_surface=True,
        window=window,
        verbose=False,
    )

    for method in METHODS:
        tfa.polarization_analysis(estimator_configuration=configure(method))


def time_analysis(traces: list[Trace]) -> TimeDomainAnalysis6C:
    """Set up an analysis in the time domain."""
    window = {"window_length_seconds": 5.0, "overlap": 1.0}
    return TimeDomainAnalysis6C(*traces, window=window, verbose=False)


def frequency_analysis(traces: list[Trace]) -> TimeFrequencyAnalysis6C:
    """Set up an analysis in the time-frequency domain."""
    window = {"number_of_periods": 1.0, "frequency_extent": 0.1}
    return TimeFrequencyAnalysis6C(*traces, window=window, verbose=False)


@pytest.mark.parametrize("method", METHODS)
def test_estimator_file(traces: list[Trace], method: str) -> None:
    """The estimator power is written to the disk for all wave types."""
    analysis = time_analysis(traces)
    configuration = configure(method)
    analysis.polarization_analysis(configuration)
    with h5py.File("estimator.h5") as file:
        assert set(file) == set(WAVE_TYPES)
        for wave_type in WAVE_TYPES:
            vectors = configuration.compute_steering_vectors(wave_type)
            assert file[wave_type].size == len(analysis.C) * vectors.shape[1]


def test_unsupported_plot(traces: list[Trace]) -> None:
    """Plotting a grid search in the time domain is a clear error."""
    with pytest.raises(ValueError, match="only supported for the method"):
        time_analysis(traces).polarization_analysis(
            configure("MUSIC"), plot=True
        )


@pytest.mark.parametrize("wave_type", WAVE_TYPES)
@pytest.mark.parametrize("method", METHODS)
def test_plot_wave_parameters(
    traces: list[Trace], method: str, wave_type: str
) -> None:
    """The wave parameters can be plotted for each method."""
    frequency_analysis(traces).polarization_analysis(
        configure(method, wave_types=[wave_type]), plot=True
    )
    assert len(plt.get_fignums()) == 1


@pytest.mark.parametrize("wave_type", ["P", "SV", "SH"])
def test_grid_search_recovers_parameters(wave_type: str) -> None:
    """The estimated parameters agree with the ones of the input data."""
    model = PolarizationModel6C(
        wave_type, theta=20.0, phi=120.0, vp=1000.0, vs=500.0
    )
    t = np.arange(40) * 0.5
    carrier = np.exp(2j * np.pi * 0.5 * t)
    traces = [
        Trace(np.real(component * carrier), {"delta": 0.5})
        for component in model.polarization.ravel()
    ]
    analysis = frequency_analysis(traces)
    analysis.polarization_analysis(
        configure(
            "DOT",
            wave_types=[wave_type],
            vp=(500, 1500, 500),
            vp_to_vs=(1.5, 2.5, 0.5),
            vs=(250, 750, 250),
            phi=(0, 300, 60),
            theta=(0, 40, 20),
        )
    )
    frequency = np.argmin(np.abs(analysis.f_pol - 0.5))
    parameters = analysis.wave_parameters[wave_type]
    estimated = {
        name: np.reshape(values, analysis.dop.shape)[frequency, 20]
        for name, values in parameters.items()
        if name in {"phi", "theta", "vs", "vp", "vp_to_vs"}
    }
    expected = {"P": {"vp": 1000, "vp_to_vs": 2}, "SH": {"vs": 500}}
    expected["SV"] = expected["P"]
    expected = {"phi": 120, "theta": 20} | expected[wave_type]
    assert estimated == pytest.approx(expected)


@pytest.mark.parametrize("wave_type", ["P", "L"])
def test_grid_search_with_classification(
    traces: list[Trace], svm: SupportVectorMachine, wave_type: str
) -> None:
    """Only pixels of the wave type of interest are searched."""
    analysis = frequency_analysis(traces)
    analysis.polarization_analysis(
        configure(
            "DOT", wave_types=[wave_type], svm=svm, use_ml_classification=True
        )
    )
    phi = analysis.wave_parameters[wave_type]["phi"]
    np.testing.assert_array_equal(
        np.isfinite(np.ravel(phi)),
        np.ravel(analysis.classification["0"]) == wave_type,
    )


def test_surface_waves_from_classification(
    traces: list[Trace],
    svm: SupportVectorMachine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The method 'ML' does not depend on the import path of Python."""
    monkeypatch.setattr(sys, "path", ["/", *sys.path])
    configuration = configure("ML", wave_types=["L", "R"], svm=svm)
    for analysis in (time_analysis(traces), frequency_analysis(traces)):
        analysis.polarization_analysis(configuration)
        assert np.shape(analysis.classification["0"]) == analysis.dop.shape


def test_plot_keeps_results(
    traces: list[Trace], svm: SupportVectorMachine
) -> None:
    """Clipping a plot does not remove any of the results."""
    analysis = time_analysis(traces)
    analysis.classification["0"] = np.full(len(analysis.C), "L")
    configuration = configure("ML", wave_types=["L"], svm=svm)
    analysis.polarization_analysis(configuration)
    assert np.isfinite(analysis.c_l).all()
    analysis.plot(configuration, dop_clip=2.0)
    assert np.isfinite(analysis.c_l).all()


def test_plotted_seismograms(traces: list[Trace]) -> None:
    """Each component is plotted once."""
    for analysis in (time_analysis(traces), frequency_analysis(traces)):
        ax = plt.figure().add_subplot()
        analysis._plot_seismograms(ax)  # noqa: SLF001
        for line, trace in zip(ax.lines, traces, strict=True):
            np.testing.assert_array_equal(line.get_ydata(), trace.data)


def test_classification_colors(
    traces: list[Trace], svm: SupportVectorMachine
) -> None:
    """Colors are the same regardless of the wave types that occur."""
    analysis = frequency_analysis(traces)
    analysis.classify(svm)
    limits = []
    for label in ("R", "Noise"):
        analysis.classification["0"][:] = label
        ax = plt.figure().add_subplot()
        analysis.plot_classification(ax)
        limits.append((ax.collections + ax.images)[0].get_clim())
    assert limits[0] == limits[1]


@pytest.fixture
def dispersion(
    traces: list[Trace], svm: SupportVectorMachine
) -> DispersionAnalysis:
    """Dispersion analysis, in which no Rayleigh wave has been detected."""
    analysis = DispersionAnalysis(
        *traces, fmin=0.3, fmax=0.6, svm=svm, verbose=False
    )
    for parameters in analysis.parameters:
        number = len(parameters["dop"])
        for name in ("xi", "phi_r", "c_r"):
            parameters[name] = np.full(number, np.nan)
        parameters["c_l"] = np.full(number, 300.0)
        parameters["phi_l"] = np.full(number, 45.0)
        parameters["dop"] = np.ones(number)
    return analysis


def test_dispersion_without_detections(
    dispersion: DispersionAnalysis,
) -> None:
    """Missing detections do not lead to undefined values in the plots."""
    dispersion.plot(show=False)
    for ax in plt.gcf().axes:
        assert "(ms)" not in ax.get_ylabel()
        for collection in ax.collections:
            values = collection.get_array()
            if values is not None:
                assert np.isfinite(np.ma.filled(values, 0.0)).all()


@pytest.mark.parametrize("freq", [None, 0.6])
def test_back_azimuth(
    dispersion: DispersionAnalysis, freq: float | None
) -> None:
    """The propagation direction is always converted to back-azimuth."""
    dispersion.plot_baz(freq=freq, show=False)
    for number in plt.get_fignums():
        bars = plt.figure(number).axes[0].patches
        highest = max(bars, key=lambda bar: bar.get_height())
        angle = np.degrees(highest.get_x() + highest.get_width() / 2)
        assert angle == pytest.approx(225, abs=4)


@pytest.mark.parametrize("method", METHODS)
def test_grid_search_in_chunks(
    traces: list[Trace], monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """The size of the chunks has no influence on the result."""
    analysis = time_analysis(traces)
    power = []
    for size in (1, 200, _common.CHUNK_SIZE):
        monkeypatch.setattr(_common, "CHUNK_SIZE", size)
        analysis.polarization_analysis(configure(method, wave_types=["P"]))
        with h5py.File("estimator.h5") as file:
            power.append(file["P"][:])
    np.testing.assert_allclose(power[0], power[2], rtol=1e-6)
    np.testing.assert_allclose(power[1], power[2], rtol=1e-6)


def test_memory_of_grid_search(traces: list[Trace]) -> None:
    """The power of all models is not kept in memory."""
    analysis = frequency_analysis(traces)
    configuration = configure("DOT", wave_types=["R"], phi=(0, 360, 0.25))
    models = len(configuration.search_grid("R")["phi"])
    tracemalloc.start()
    analysis.polarization_analysis(configuration)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < len(analysis.C) * models * np.dtype("float64").itemsize


def test_memory_of_covariance_matrices() -> None:
    """Covariance matrices are not computed for unused samples."""
    npts = 20000
    noise = np.random.default_rng(0).normal(size=(6, npts))
    traces = [Trace(data) for data in noise]
    window = {"window_length_seconds": 100.0, "overlap": 0.0}
    tracemalloc.start()
    analysis = TimeDomainAnalysis6C(*traces, window=window, verbose=False)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert analysis.C.shape == (199, 6, 6)
    assert peak < npts * 36 * np.dtype("complex128").itemsize


def eigenvectors(polarization: np.ndarray) -> np.ndarray:
    """Give polarization vectors of shape (6, N) an arbitrary phase."""
    phase = np.random.default_rng(0).uniform(
        0, 2 * np.pi, polarization.shape[1]
    )
    vectors = (polarization * np.exp(1j * phase)).T
    return _common.orient_eigenvectors(vectors[:, :, np.newaxis])[:, :, 0]


def test_rayleigh_parameters() -> None:
    """Rayleigh wave parameters are recovered, including their signs."""
    xi, phi = (
        axis.ravel()
        for axis in np.meshgrid(
            np.arange(-85.0, 90, 10), np.arange(5.0, 360, 30)
        )
    )
    vectors = PolarizationModel6C(
        "R", vr=300.0, phi=phi, xi=xi, scaling_velocity=400.0
    ).polarization
    estimates = _common.rayleigh_parameters(eigenvectors(vectors), 400.0)
    np.testing.assert_allclose(estimates[0], phi)
    np.testing.assert_allclose(estimates[1], 300.0)
    np.testing.assert_allclose(estimates[2], xi)


def test_phase_of_training_data(svm: SupportVectorMachine) -> None:
    """The training data has the same phase as the classified eigenvectors.

    Otherwise, waves in the data do not resemble the ones that are used for the
    training. The sign of the vectors is arbitrary.
    """
    features, labels = svm._training_data(["Noise", *WAVE_TYPES])  # noqa: SLF001
    vectors = features.to_numpy()[:, :6] + 1j * features.to_numpy()[:, 6:]
    expected = eigenvectors(vectors.T)
    sign = np.sign(np.sum(vectors * expected.conj(), axis=1).real)
    assert set(labels) == {"Noise", *WAVE_TYPES}
    np.testing.assert_allclose(
        vectors, sign[:, np.newaxis] * expected, atol=1e-9
    )


def test_recorded_earthquake() -> None:
    """The example data follows the documented conventions.

    The Rayleigh waves of the Gulf of Alaska earthquake propagate with an
    azimuth of about 169 degrees at the station, and their motion is
    retrograde. The tolerance is large, since a single recording is noisy, but
    wrong signs reverse the direction.
    """
    directory = Path(__file__).parents[1] / "example_data"
    recording = read(directory / "ROMY_gulf_of_alaska_teleseism.mseed")
    recording.trim(endtime=recording[0].stats.starttime + 3600)
    recording.detrend("linear").taper(0.1)
    recording.filter("bandpass", freqmin=0.03, freqmax=0.05, zerophase=True)
    for trace in recording[:3]:
        trace.data /= 4500.0
    analysis = TimeDomainAnalysis6C(
        *recording,
        window={"window_length_seconds": 100.0, "overlap": 0.5},
        scaling_velocity=4500.0,
        verbose=False,
    )
    _, vectors = np.linalg.eigh(analysis.C)
    vectors = _common.orient_eigenvectors(vectors)[:, :, -1]
    # Strongest Rayleigh waves, which dominate the vertical component
    energy = analysis.C[:, 2, 2].real
    strongest = np.argsort(energy)[-5:]
    phi, _, xi = _common.rayleigh_parameters(vectors[strongest], 4500.0)
    assert np.median(phi) == pytest.approx(169, abs=45)
    assert np.median(xi) < 0


@pytest.mark.usefixtures("_model_directory")
def test_rayleigh_wave_is_not_classified_as_sv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SV-waves beyond the critical angle resemble Rayleigh waves."""
    # Always train with the same random polarization models
    generator = np.random.default_rng(1)
    monkeypatch.setattr(np.random, "default_rng", lambda: generator)
    model = SupportVectorMachine(name="rayleigh")
    model.train(
        wave_types=["R", "SV"],
        N=5000,
        scaling_velocity=400,
        vp=(400, 3000),
        vr=(100, 3000),
        C=100,
        plot_confusion_matrix=False,
    )
    phi = np.arange(0, 360, 10)
    vectors = PolarizationModel6C(
        wave_type="R", phi=phi, vr=300, xi=-45, scaling_velocity=400
    ).polarization.T
    vectors = _common.orient_eigenvectors(vectors[:, :, np.newaxis])[:, :, 0]
    features = pd.DataFrame(
        np.concatenate((vectors.real, vectors.imag), axis=1),
        columns=list(machinelearning.FEATURES),
    )
    labels = model.load_model().predict(features)
    assert np.mean(labels == "R") > 0.9


@pytest.mark.parametrize("exponent", [4, -4])
@pytest.mark.usefixtures("_model_directory")
def test_whitening(exponent: int) -> None:
    """Whitening reduces the bias of dispersive waves with steep spectra."""
    rate, npts, scaling_velocity = 100.0, 20000, 800.0
    svm = SupportVectorMachine(name="whitening")
    svm.train(
        wave_types=["L", "R", "Noise"],
        N=300,
        scaling_velocity=scaling_velocity,
        vl=(100, 3000),
        vr=(100, 3000),
        plot_confusion_matrix=False,
    )
    f = np.maximum(np.fft.rfftfreq(npts, 1 / rate), 0.3)

    def velocity(frequency: np.ndarray) -> np.ndarray:
        return 300 + 700 * np.exp(-frequency / 4)

    rng = np.random.default_rng(3)
    amplitude = (f / 5) ** exponent * (f < 30) * (f > 0.3)
    spectrum = np.fft.rfft(rng.normal(size=npts)) * amplitude
    # Love wave that propagates towards the North
    data = np.zeros((6, npts))
    data[1] = np.fft.irfft(spectrum / scaling_velocity, npts)
    data[5] = np.fft.irfft(spectrum / (2 * velocity(f)), npts)
    noise = np.fft.rfft(rng.normal(size=data.shape)) * amplitude
    data += 0.03 / scaling_velocity * np.fft.irfft(noise, npts)
    traces = [Trace(row, {"sampling_rate": rate}) for row in data]

    error = {}
    for whiten in (True, False):
        analysis = DispersionAnalysis(
            *traces,
            fmin=2.0,
            fmax=8.0,
            octaves=0.5,
            window={"number_of_periods": 3, "overlap": 0.5},
            scaling_velocity=scaling_velocity,
            svm=svm,
            verbose=False,
            whiten=whiten,
        )
        love = analysis.statistics("c_l", dop_min=0.7)
        assert (love.number > 50).all()
        error[whiten] = np.abs(love.median / velocity(love.f) - 1)
    assert (error[True] < 0.05).all()
    assert (error[False] > 0.05).all()
    # The input is not modified
    for trace, row in zip(traces, data, strict=True):
        np.testing.assert_array_equal(trace.data, row)
