# Copyright (C) 2022 The TwistPy Developers
"""Surface wave dispersion analysis."""

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from obspy import Stream, Trace
from scipy.ndimage import gaussian_filter1d

from twistpy._log import report
from twistpy.polarization._common import Analysis
from twistpy.polarization.estimator import EstimatorConfiguration
from twistpy.polarization.statistics import (
    MINIMUM_NUMBER,
    ParameterStatistics,
    parameter_statistics,
)
from twistpy.polarization.time import TimeDomainAnalysis6C
from twistpy.utils import apply_filter, whitening_filter

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import QuadMesh

    from twistpy.polarization.machinelearning import SupportVectorMachine


# Names of the estimated wave parameters
ESTIMATES = ("c_l", "c_r", "xi", "phi_l", "phi_r")


def _select(
    values: np.ndarray,
    dop: np.ndarray,
    dop_min: float,
    quantiles: tuple[float, float],
    limits: tuple[float, float] = (-np.inf, np.inf),
) -> tuple[np.ndarray, np.ndarray]:
    """Select reliable estimates of a wave parameter.

    Parameters
    ----------
    values : :obj:`numpy.ndarray`
        Estimated wave parameter in each window (NaN if there is no estimate)
    dop : :obj:`numpy.ndarray`
        Degree of polarization in each window
    dop_min : :obj:`float`
        Minimum degree of polarization
    quantiles : :obj:`tuple`
        Only keep estimates within these quantiles
    limits : :obj:`tuple`
        Only keep estimates within these limits

    Returns
    -------
    values : :obj:`numpy.ndarray`
        Selected estimates
    dop : :obj:`numpy.ndarray`
        Degree of polarization of the selected estimates
    """
    valid = (dop > dop_min) & ~np.isnan(values)
    values, dop = values[valid], dop[valid]
    if values.size == 0:
        return values, dop
    lower, upper = np.quantile(values, quantiles)
    valid = (
        (values >= lower)
        & (values <= upper)
        & (values > limits[0])
        & (values < limits[1])
    )
    return values[valid], dop[valid]


def _density(
    values: np.ndarray, bins: int, limits: tuple[float, float]
) -> np.ndarray:
    """Compute a normalized histogram, which is 0 if there are no values."""
    counts, edges = np.histogram(values, bins=bins, range=limits)
    return counts / max(counts.sum(), 1) / np.diff(edges)


def _smooth_density(
    values: np.ndarray,
    bins: int,
    limits: tuple[float, float],
    *,
    periodic: bool = False,
) -> np.ndarray:
    """Compute a smooth distribution with a maximum of 1.

    The histogram is smoothed with a Gaussian, whose width is adjusted to the
    number of values and their spread (Silverman's rule of thumb).
    """
    density = _density(values, bins, limits)
    if not density.any():
        return density
    spread = np.subtract(*np.quantile(values, (0.75, 0.25))) / 1.34
    width = 0.9 * min(np.std(values), spread) * len(values) ** -0.2
    density = gaussian_filter1d(
        density,
        max(width * bins / (limits[1] - limits[0]), 0.5),
        mode="wrap" if periodic else "constant",
    )
    return density / density.max()


class SurfaceWaveAnalysis(Analysis):
    """Base class of the surface wave dispersion analyses.

    Contains the statistics and the plots of the estimated wave parameters.
    """

    # Meaning and default threshold of the measure of reliability, which is
    # stored as 'dop' in the parameters
    _quality = "Degree of polarization"
    _dop_min = 0.3
    # Overlap of subsequent time windows
    _overlap = 0.0

    parameters: list[dict[str, np.ndarray]]

    def _set_frequency_bands(
        self, fmin: float, fmax: float, octaves: float
    ) -> None:
        """Define frequency bands with a constant width in octaves."""
        self.f, self.f_lower, self.f_higher = [], [], []
        f_center = fmax
        while f_center > fmin:
            self.f.append(f_center)
            self.f_lower.append(f_center / 2 ** (octaves / 2))
            self.f_higher.append(f_center * 2 ** (octaves / 2))
            f_center /= 2**octaves

    def statistics(  # noqa: PLR0913
        self,
        name: str,
        *,
        dop_min: float | None = None,
        limits: tuple[float, float] = (-np.inf, np.inf),
        confidence: float = 0.95,
        number_of_samples: int = 1000,
        seed: int = 0,
    ) -> ParameterStatistics:
        r"""Compute the statistics of a wave parameter at each frequency.

        This includes the median, its confidence interval, and the spread of
        the estimates. The confidence interval is computed with a block
        bootstrap: blocks of subsequent time windows are randomly selected many
        times, and the median is computed for each selection. The blocks
        account for the overlap of the windows, whose estimates are not
        independent.

        Parameters
        ----------
        name : :obj:`str`
            Name of the wave parameter: 'c_l', 'c_r', 'xi', 'phi_l', or 'phi_r'
        dop_min : :obj:`float`, optional
            Only use estimates from windows in which the measure of reliability
            that is stored as 'dop' is larger than dop_min. By default, the
            same value as in :meth:`plot` is used.
        limits : :obj:`tuple` of (:obj:`float`, :obj:`float`)
            Only use estimates within these limits. By default, all estimates
            are used.
        confidence : :obj:`float`, default=0.95
            Confidence level of the confidence interval
        number_of_samples : :obj:`int`, default=1000
            Number of bootstrap samples
        seed : :obj:`int`, default=0
            Seed of the random number generator, such that the results are
            reproducible

        Returns
        -------
        statistics : :obj:`~twistpy.polarization.ParameterStatistics`
            Statistics at each frequency in f
        """
        if name not in ESTIMATES:
            msg = f"Invalid parameter: {name}! Must be one of {ESTIMATES}"
            raise ValueError(msg)
        if dop_min is None:
            dop_min = self._dop_min
        estimates = []
        for parameters in self.parameters:
            values = parameters[name]
            with np.errstate(invalid="ignore"):
                valid = (
                    (parameters["dop"] > dop_min)
                    & (values >= limits[0])
                    & (values <= limits[1])
                )
            estimates.append(np.where(valid, values, np.nan))
        return parameter_statistics(
            name,
            self.f,
            estimates,
            overlap=self._overlap,
            confidence=confidence,
            number_of_samples=number_of_samples,
            seed=seed,
        )

    def _distributions(
        self,
        name: str,
        *,
        nbins: int,
        limits: tuple[float, float],
        quantiles: tuple[float, float],
        dop_min: float,
    ) -> dict[str, np.ndarray]:
        """Compute the distribution of a wave parameter at each frequency."""
        statistics = {
            "counts": np.zeros((nbins, len(self.f))),
            "counts_dop": np.zeros((nbins, len(self.f))),
        }
        for i, parameters in enumerate(self.parameters):
            values, dop = _select(
                parameters[name],
                parameters["dop"],
                dop_min,
                quantiles,
                limits,
            )
            if len(values) < MINIMUM_NUMBER:
                continue
            statistics["counts"][:, i] = _smooth_density(
                values, nbins, limits, periodic=name == "xi"
            )
            statistics["counts_dop"][:, i] = _smooth_density(
                dop, nbins, (0, 1)
            )
        return statistics

    def _plot_density(
        self, ax: Axes, counts: np.ndarray, limits: tuple[float, float]
    ) -> QuadMesh:
        """Plot the distribution of a parameter against the frequency."""
        mesh = ax.pcolormesh(
            np.append(self.f_higher, self.f_lower[-1]),
            np.linspace(*limits, len(counts) + 1),
            counts,
            vmin=0,
            vmax=1,
            cmap="magma",
        )
        ax.set_ylim(limits)
        ax.set_xlabel("Frequency (Hz)")
        return mesh

    def _plot_statistics(
        self, ax: Axes, statistics: ParameterStatistics
    ) -> None:
        """Plot the median with its confidence interval and the spread."""
        # Do not connect ellipticity angles close to -90 and 90 degrees, which
        # describe almost the same motion
        connected = np.ones(max(len(self.f) - 1, 0), dtype=bool)
        if statistics.name == "xi":
            connected = np.abs(np.diff(statistics.median)) <= 90  # noqa: PLR2004
        for values, style, color in (
            (statistics.spread_lower, ":", "white"),
            (statistics.spread_upper, ":", "white"),
            (statistics.median, "-", "cyan"),
        ):
            for i in np.flatnonzero(connected):
                ax.plot(
                    self.f[i : i + 2],
                    values[i : i + 2],
                    style,
                    color=color,
                    lw=1.2,
                )
        ax.plot([], [], ":", color="white", lw=1.2, label="Spread (16-84%)")
        ax.errorbar(
            self.f,
            statistics.median,
            yerr=np.clip(
                [
                    statistics.median - statistics.ci_lower,
                    statistics.ci_upper - statistics.median,
                ],
                0,
                None,
            ),
            fmt="o",
            ms=3,
            capsize=3,
            color="cyan",
            label=f"Median ({100 * statistics.confidence:g}% confidence)",
        )

    def _plot_resolution(self, ax: Axes) -> None:
        """Plot the limits of the resolution, which only exist for arrays."""

    def _plot_detection_rate(
        self, ax: Axes, detection_rate: np.ndarray, top: float
    ) -> None:
        """Plot the detection rate at each frequency."""
        for f_lower, f_higher, rate in zip(
            self.f_lower, self.f_higher, detection_rate, strict=True
        ):
            ax.add_patch(
                Rectangle(
                    (f_lower, 0),
                    f_higher - f_lower,
                    rate * 100,
                    edgecolor="k",
                    facecolor="none",
                )
            )
        ax.set_xlim([self.f_lower[-1], self.f_higher[0]])
        ax.set_ylim([0, top])

    def plot(  # noqa: PLR0913, PLR0917
        self,
        nbins: int = 100,
        velocity_range: tuple[float, float] = (0, 2500),
        quantiles: tuple[float, float] = (0.0, 1.0),
        dop_min: float | None = None,
        show: bool = True,  # noqa: FBT001, FBT002
        confidence: float = 0.95,
    ) -> None:
        r"""Plot the estimated dispersion curves and the ellipticity angle.

        The colors show the distribution of the estimates, which is normalized
        by its maximum at each frequency. The number of estimates is therefore
        only visible in the detection rate. Frequencies with less than 5
        estimates are left empty. The median is shown on top.
        The error bars are the confidence interval of the median and the dotted
        lines are the spread of the estimates (16th and 84th percentile), see
        :meth:`statistics`.

        Parameters
        ----------
        nbins: :obj:`int`, default=100
            Number of bins to use in the dispersion plot.
        velocity_range: :obj:`tuple` of (:obj:`float`, :obj:`float`),
        default=(0, 2500)
            Range of the velocity axis in m/s.
        quantiles: :obj:`tuple` of (:obj:`float`, :obj:`float`), default=(0,
        1)
            Only show the distribution of the data points that lie within the
            specified quantile range. This has no influence on the median, its
            confidence interval, the spread, and the detection rate.
        dop_min: :obj:`float`, optional
            Only use data points that were extracted in windows with a degree
            of polarization larger than dop_min (default: 0.3). For arrays,
            this is the explained fraction of the power (default: 0.5).
        show: :obj:`bool`, default=True
            If True, show the plot interactively after plotting.
        confidence: :obj:`float`, default=0.95
            Confidence level of the error bars.
        """
        if dop_min is None:
            dop_min = self._dop_min
        angles = (-90, 90)
        names = (
            ("c_l", velocity_range),
            ("c_r", velocity_range),
            ("xi", angles),
        )
        love, rayleigh, ellipticity = (
            self._distributions(
                name,
                nbins=nbins,
                limits=limits,
                quantiles=quantiles,
                dop_min=dop_min,
            )
            for name, limits in names
        )
        summaries = [
            self.statistics(
                name, dop_min=dop_min, limits=limits, confidence=confidence
            )
            for name, limits in names
        ]

        fig, ax = plt.subplots(
            3,
            3,
            gridspec_kw={"height_ratios": [3, 1, 1]},
            figsize=(15, 10),
            layout="constrained",
        )
        columns = (
            ("Love", love, velocity_range, "Phase velocity (m/s)"),
            (
                "Rayleigh",
                rayleigh,
                velocity_range,
                "Phase velocity (m/s)",
            ),
            (
                "Rayleigh",
                ellipticity,
                angles,
                "Ellipticity angle (degrees)",
            ),
        )
        for axis, (title, statistics, limits, label), summary in zip(
            ax[0], columns, summaries, strict=True
        ):
            mesh = self._plot_density(axis, statistics["counts"], limits)
            axis.set_ylabel(label)
            axis.set_title(title)
            self._plot_statistics(axis, summary)
            if limits == velocity_range:
                self._plot_resolution(axis)
        ax[0, 0].legend(loc="upper right")

        rates = [summaries[i].detection_rate for i in (0, 1, 1)]
        # Avoid identical axis limits if there are no detections at all
        top = 100 * 1.2 * np.max(rates) or 1.0
        for axis, rate in zip(ax[1], rates, strict=True):
            self._plot_detection_rate(axis, rate, top)
        ax[1, 0].set_ylabel("Detection rate (%)")

        for i, statistics in enumerate((love, rayleigh, rayleigh)):
            self._plot_density(ax[2, i], statistics["counts_dop"], (0, 1))
            ax[2, i].set_xlim(ax[0, min(i, 1)].get_xlim())
        ax[2, 0].set_ylabel(self._quality)
        fig.colorbar(mesh, ax=ax, label="Normalized density", aspect=40)
        if show:
            plt.show()

    def plot_baz(
        self,
        freq: float | None = None,
        nbins: int = 90,
        show: bool = True,  # noqa: FBT001, FBT002
    ) -> None:
        r"""Plot the back-azimuth of surface wave sources as a polar plot.

        If there is a preferred direction, the median and its 95% confidence
        interval are shown in red. The concentration ranges from 0 (waves from
        all directions) to 1 (waves from a single direction).

        Parameters
        ----------
        freq: :obj:`float`
            If specified, the back-azimuth is only plotted for sources detected
            at the specified frequency. Needs to be a frequency belonging to
            the vector in attribute f of the DispersionAnalysis object.
        nbins: :obj:`int`, default=90
            Number of bins used to split the circle.
        show: :obj:`bool`, default=True
            If True, show the plot interactively after plotting.
        """
        if freq is None:
            for indx in range(len(self.f)):
                self._plot_baz(indx, nbins)
        else:
            indx = int(np.argmin(np.abs(np.asarray(self.f) - freq)))
            self._plot_baz(indx, nbins)
        if show:
            plt.show()

    def _plot_baz(self, indx: int, nbins: int) -> None:
        """Plot the back-azimuth at one of the frequencies."""
        width = (2 * np.pi) / nbins
        theta = np.linspace(0.0, 2 * np.pi, nbins, endpoint=False)
        fig, ax = plt.subplots(
            1,
            2,
            sharex=True,
            sharey=True,
            figsize=(15, 6),
            subplot_kw={"polar": True},
            layout="constrained",
        )
        for axis, name, title, color in (
            (ax[0], "phi_l", "Love waves", "darkgreen"),
            (ax[1], "phi_r", "Rayleigh waves", "yellow"),
        ):
            phi = self.parameters[indx][name]
            # Add Pi to convert from propagation direction to back azimuth
            phi = np.radians(phi[~np.isnan(phi)]) + np.pi
            phi[phi > 2 * np.pi] -= 2 * np.pi
            height = _density(phi, nbins, (0, 2 * np.pi))
            if height.any():
                height /= height.max() * 1.2
            axis.set_theta_direction(-1)
            axis.set_theta_offset(np.pi / 2.0)
            axis.bar(
                theta,
                height,
                width=width,
                bottom=0,
                facecolor=color,
                edgecolor=(0, 0, 0),
            )
            summary = parameter_statistics(
                name,
                [self.f[indx]],
                [self.parameters[indx][name]],
                overlap=self._overlap,
            )
            self._plot_direction(axis, summary)
            axis.set_title(
                f"{title} (n = {summary.number[0]:.0f}, "
                f"concentration {np.nan_to_num(summary.concentration[0]):.2f})"
            )
        fig.suptitle(f"Back-azimuth at  {self.f[indx]: .2f} Hz")

    @staticmethod
    def _plot_direction(ax: Axes, statistics: ParameterStatistics) -> None:
        """Plot the median back-azimuth and its confidence interval."""
        if np.isnan(statistics.ci_lower[0]):
            return
        median, lower, upper = (
            np.radians(values[0]) + np.pi
            for values in (
                statistics.median,
                statistics.ci_lower,
                statistics.ci_upper,
            )
        )
        ax.plot([median, median], [0, 1], "r", lw=1.5)
        ax.plot(np.linspace(lower, upper, 50), np.ones(50), "r", lw=4)


class DispersionAnalysis(SurfaceWaveAnalysis):
    r"""Single-station six-component surface wave dispersion estimation.

    Estimates the parameters of Love and Rayleigh waves.

    Under the hood, the DispersionAnalysis class runs a
    :obj:`~twistpy.polarization.time.TimeDomainAnalysis6C`. The data is
    filtered to different frequency bands of interest, and the wave parameters
    are estimated at each frequency independently.

    Parameters
    ----------
    traN : :obj:`~obspy.core.trace.Trace`
        North component of translation (ground acceleration), see
        :ref:`conventions`
    traE : :obj:`~obspy.core.trace.Trace`
        East component of translation
    traZ : :obj:`~obspy.core.trace.Trace`
        Vertical component of translation (positive upwards)
    rotN : :obj:`~obspy.core.trace.Trace`
        North component of rotation (rotation rate), right-handed, i.e.
        positive counter-clockwise if the axis points towards the observer
    rotE : :obj:`~obspy.core.trace.Trace`
        East component of rotation (right-handed)
    rotZ : :obj:`~obspy.core.trace.Trace`
        Vertical component of rotation (right-handed, axis pointing upwards)
    fmin : :obj:`float`
        Minimum frequency to be considered in the analysis (in Hz)
    fmax : :obj:`float`
        Maximum frequency to be considered in the analysis (in Hz)
    octaves : :obj:`float`
        Width of the frequency band used for bandpass filtering in octaves
    window : :obj:`dict`
        Window parameters defined as:

        |  window = {'number_of_periods': :obj:`float`, 'overlap':
           :obj:`float`}
        |  Overlap should be on the interval 0 (no overlap between subsequent
           time windows) and 1 (complete overlap, window is moved by 1 sample
           only). The window is frequency dependent and extends over
           number_of_periods times the dominant period at the current frequency
           band
    scaling_velocity : :obj:`float`, default=1.
        Scaling velocity (in m/s) that was applied to the translational data
        to ensure numerical stability. The input data is not modified, i.e. the
        amplitudes of the translational components need to be divided by the
        scaling velocity beforehand. This ensures that both translation and
        rotation amplitudes are on the same order of magnitude and
        dimensionless. Ideally, the scaling velocity is close to the S-Wave
        velocity at the receiver.
    verbose : :obj:`bool`, default=True
        Run in verbose mode.
    whiten : :obj:`bool`, default=False
        Flatten the average spectrum of the data before the analysis. The same
        filter is applied to all components, such that their relative
        amplitudes and phases do not change. This is recommended if the
        spectrum is steep or has strong peaks. Otherwise, energy from
        neighboring frequencies leaks into a frequency band, which leads to
        incorrect velocities if they depend on the frequency. Note that
        frequencies without any signal remain unreliable, since the noise is
        amplified as well.

    Attributes
    ----------
    parameters : :obj:`list` of :obj:`dict`
        List containing the estimated surface wave parameters at each
        frequency. The parameters for each frequency are saved in a dictionary
        with the following keys:

        |  'xi': Rayleigh wave ellipticity angle (degrees)

        |  'phi_r': Rayleigh wave propagation azimuth (degrees)

        |  'c_r': Rayleigh wave phase-velocity (m/s)

        |  'phi_l': Love wave propagation azimuth (degrees)

        |  'c_l': Love wave phase velocity (m/s)

        |  'wave_types': Wave type classification labels

        |  'dop': Degree of polarization
    f : :obj:`numpy.ndarray` of :obj:`float`
        Frequency vector for parameters.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        traN: Trace | None = None,  # noqa: N803
        traE: Trace | None = None,  # noqa: N803
        traZ: Trace | None = None,  # noqa: N803
        rotN: Trace | None = None,  # noqa: N803
        rotE: Trace | None = None,  # noqa: N803
        rotZ: Trace | None = None,  # noqa: N803
        fmin: float = 1.0,
        fmax: float = 20.0,
        octaves: float = 0.5,
        window: dict | None = None,
        scaling_velocity: float = 1.0,
        svm: SupportVectorMachine | None = None,
        verbose: bool = True,  # noqa: FBT001, FBT002
        *,
        whiten: bool = False,
    ) -> None:
        if window is None:
            window = {"number_of_periods": 1, "overlap": 0.0}
        traces = [traN, traE, traZ, rotN, rotE, rotZ]
        if not all(isinstance(trace, Trace) for trace in traces):
            msg = "All six components must be provided as ObsPy traces!"
            raise TypeError(msg)
        data = Stream(traces)
        self.traN, self.traE, self.traZ = traN, traE, traZ
        self.rotN, self.rotE, self.rotZ = rotN, rotE, rotZ

        self._set_frequency_bands(fmin, fmax, octaves)
        self._overlap = window["overlap"]
        if whiten:
            data = self._whiten(data, window["number_of_periods"])

        est = EstimatorConfiguration(
            wave_types=["L", "R"],
            method="ML",
            scaling_velocity=scaling_velocity,
            use_ml_classification=True,
            svm=svm,
        )
        self.parameters = []

        for i, (f, f_lower, f_higher) in enumerate(
            zip(self.f, self.f_lower, self.f_higher, strict=True)
        ):
            report(
                "Estimating surface wave parameters at frequency "
                f"f = {f: 0.2f} Hz. "
                f"Frequency step {i + 1} out of {len(self.f)}.",
                verbose=verbose,
            )
            data_f = data.copy()
            data_f.filter("lowpass", freq=f_higher, zerophase=True)
            data_f.filter("highpass", freq=f_lower, zerophase=True)
            analysis = TimeDomainAnalysis6C(
                *data_f,
                window={
                    "window_length_seconds": 1
                    / f
                    * window["number_of_periods"],
                    "overlap": window["overlap"],
                },
                scaling_velocity=scaling_velocity,
                verbose=False,
            )
            analysis.polarization_analysis(estimator_configuration=est)
            self.parameters.append(
                {
                    "xi": analysis.xi,
                    "phi_r": analysis.phi_r,
                    "phi_l": analysis.phi_l,
                    "c_l": analysis.c_l,
                    "c_r": analysis.c_r,
                    "wave_types": analysis.classification["0"],
                    "dop": analysis.dop,
                }
            )

    def _whiten(self, data: Stream, number_of_periods: float) -> Stream:
        """Flatten the average spectrum of all components."""
        rate = data[0].stats.sampling_rate
        # Short windows do not resolve the spectrum at the lowest frequency
        npts = int(max(number_of_periods, 3) * rate / self.f[-1])
        response = whitening_filter(
            [trace.data for trace in data],
            rate,
            (self.f_lower[-1], self.f_higher[0]),
            npts,
        )
        # Do not modify the traces of the user
        data = data.copy()
        for trace in data:
            trace.data = apply_filter(trace.data, response, rate)
        return data
