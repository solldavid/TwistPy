# Copyright (C) 2022 The TwistPy Developers
"""Surface wave dispersion analysis."""

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from obspy import Stream, Trace

from twistpy._log import report
from twistpy.polarization._common import Analysis
from twistpy.polarization.estimator import EstimatorConfiguration
from twistpy.polarization.time import TimeDomainAnalysis6C

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from twistpy.polarization.machinelearning import SupportVectorMachine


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
        (values > lower)
        & (values < upper)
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


class DispersionAnalysis(Analysis):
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

        # Compute width of bandpass filters (width in octaves)
        self.f, self.f_lower, self.f_higher = [], [], []
        f_center = fmax
        while f_center > fmin:
            self.f.append(f_center)
            self.f_lower.append(f_center / 2 ** (octaves / 2))
            self.f_higher.append(f_center * 2 ** (octaves / 2))
            f_center /= 2**octaves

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

    def _statistics(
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
            "median": np.full(len(self.f), np.nan),
            "detection_rate": np.zeros(len(self.f)),
        }
        for i, parameters in enumerate(self.parameters):
            values, dop = _select(
                parameters[name],
                parameters["dop"],
                dop_min,
                quantiles,
                limits,
            )
            statistics["counts"][:, i] = _density(values, nbins, limits)
            statistics["counts_dop"][:, i] = _density(dop, nbins, (0, 1))
            if values.size > 0:
                statistics["median"][i] = np.median(values)
            statistics["detection_rate"][i] = values.size / max(
                1, len(parameters[name])
            )
        return statistics

    def _plot_density(
        self,
        ax: Axes,
        counts: np.ndarray,
        limits: tuple[float, float],
        vmax: float,
    ) -> None:
        """Plot the distribution of a parameter against the frequency."""
        ax.pcolormesh(
            *np.meshgrid(self.f, np.linspace(*limits, len(counts))),
            counts,
            vmin=0.005 * counts.max(),
            vmax=vmax * counts.max(),
            cmap="magma",
        )
        ax.set_ylim(limits)
        ax.set_xlabel("Frequency (Hz)")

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

    def plot(
        self,
        nbins: int = 100,
        velocity_range: tuple[float, float] = (0, 2500),
        quantiles: tuple[float, float] = (0.2, 0.8),
        dop_min: float = 0.3,
        show: bool = True,  # noqa: FBT001, FBT002
    ) -> None:
        r"""Plot the estimated dispersion curves and the ellipticity angle.

        Parameters
        ----------
        nbins: :obj:`int`, default=100
            Number of bins to use in the dispersion plot.
        velocity_range: :obj:`tuple` of (:obj:`float`, :obj:`float`),
        default=(0, 2500)
            Range of the velocity axis in m/s.
        quantiles: :obj:`tuple` of (:obj:`float`, :obj:`float`), default=(0.2,
        0.8)
            Only show data points that lie within the specified quantile range.
        dop_min: :obj:`float`, default=0.3
            Only show data points that were extracted in windows with a degree
            of polarization larger than dop_min.
        show: :obj:`bool`, default=True
            If True, show the plot interactively after plotting.
        """
        angles = (-90, 90)
        love, rayleigh, ellipticity = (
            self._statistics(
                name,
                nbins=nbins,
                limits=limits,
                quantiles=quantiles,
                dop_min=dop_min,
            )
            for name, limits in (
                ("c_l", velocity_range),
                ("c_r", velocity_range),
                ("xi", angles),
            )
        )

        _, ax = plt.subplots(
            3,
            3,
            gridspec_kw={"height_ratios": [3, 1, 1]},
            figsize=(15, 10),
        )
        columns = (
            ("Love", love, velocity_range, 0.2, "Phase velocity (m/s)"),
            (
                "Rayleigh",
                rayleigh,
                velocity_range,
                0.2,
                "Phase velocity (m/s)",
            ),
            (
                "Rayleigh",
                ellipticity,
                angles,
                0.6,
                "Ellipticity angle (degrees)",
            ),
        )
        for axis, (title, statistics, limits, vmax, label) in zip(
            ax[0], columns, strict=True
        ):
            self._plot_density(axis, statistics["counts"], limits, vmax)
            axis.set_ylabel(label)
            axis.set_title(title)
            axis.plot(np.flip(self.f), np.flip(statistics["median"]), "-.r")

        rates = [
            statistics["detection_rate"]
            for statistics in (love, rayleigh, rayleigh)
        ]
        # Avoid identical axis limits if there are no detections at all
        top = 100 * 1.2 * np.max(rates) or 1.0
        for axis, rate in zip(ax[1], rates, strict=True):
            self._plot_detection_rate(axis, rate, top)
        ax[1, 0].set_ylabel("Detection rate (%)")

        for i, statistics in enumerate((love, rayleigh, rayleigh)):
            self._plot_density(ax[2, i], statistics["counts_dop"], (0, 1), 0.6)
            ax[2, i].set_xlim(ax[0, min(i, 1)].get_xlim())
        ax[2, 0].set_ylabel("Degree of polarization")
        if show:
            plt.show()

    def plot_baz(
        self,
        freq: float | None = None,
        nbins: int = 90,
        show: bool = True,  # noqa: FBT001, FBT002
    ) -> None:
        r"""Plot the back-azimuth of surface wave sources as a polar plot.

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
            axis.set_title(title)
        fig.suptitle(f"Back-azimuth at  {self.f[indx]: .2f} Hz")
