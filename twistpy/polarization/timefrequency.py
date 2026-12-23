# Copyright (C) 2022 The TwistPy Developers
"""Time-frequency domain polarization analysis."""

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from obspy import Stream, Trace, UTCDateTime
from scipy.ndimage import uniform_filter1d

from twistpy._log import report
from twistpy.polarization import _common
from twistpy.utils import istransform, stransform

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes

    from twistpy.polarization.estimator import EstimatorConfiguration
    from twistpy.polarization.machinelearning import SupportVectorMachine

# Label that is used for wave types that are not plotted
NOISE = 4


class _TimeFrequencyAnalysis(_common.Analysis):
    """Base class of the time-frequency domain analyses."""

    def _setup(  # noqa: PLR0913
        self,
        traces: Sequence[Trace],
        window: dict,
        *,
        dsfacf: int,
        dsfact: int,
        frange: tuple[float, float] | None,
        trange: tuple[UTCDateTime | float, UTCDateTime | float] | None,
        k: float,
        verbose: bool,
        timeaxis: str,
    ) -> None:
        """Compute the covariance matrix at each time-frequency pixel."""
        _common.check_traces(traces)
        self.window = window
        self.dsfact = dsfact
        self.dsfacf = dsfacf
        self.k = k
        self.timeaxis = timeaxis
        self.time = _common.time_axis(traces[0], timeaxis)
        self.verbose = verbose
        self.delta = traces[0].stats.delta
        self.frange = frange
        self.trange = trange

        npts = traces[0].stats.npts
        frequencies = (
            ((np.arange(npts // 2 + 1) / npts)[::dsfacf]) / self.delta
        )

        # Compute extent of window in no. of samples in the time and frequency
        # direction. The period at DC is the length of the signal.
        df = frequencies[1] - frequencies[0]
        periods = np.append((npts - 1) * self.delta, 1.0 / frequencies[1:])
        self.window_t_samples = np.clip(
            (window["number_of_periods"] * periods / self.delta).astype(int),
            1,
            npts,
        )
        self.window_f_samples = max(1, int(window["frequency_extent"] / df))

        # Compute the S-transform of the input signal
        u = np.stack(
            [
                stransform(trace.data, dsfacf=dsfacf, k=k)[0]
                for trace in traces
            ],
            axis=-1,
        )

        times = slice(0, npts, dsfact)
        if trange is not None:
            times = slice(
                self._time_index(traces[0], trange[0]),
                self._time_index(traces[0], trange[1]),
                dsfact,
            )
        band = slice(0, len(frequencies))
        if frange is not None:
            band = slice(
                *(int(np.abs(frequencies - f).argmin()) for f in frange)
            )
        self.t_pol = self.time[times]
        self.f_pol = frequencies[band]
        self.signal_amplitudes_st = np.linalg.norm(u, axis=-1)[band, times]

        # Compute covariance matrices
        report("Computing covariance matrices...", verbose=verbose)
        window_t_samples = self.window_t_samples[band]

        def average(element: np.ndarray) -> np.ndarray:
            element = _common.smooth(element, self.window_f_samples)[band]
            for i, size in enumerate(window_t_samples):
                element[i] = _common.smooth(element[i], size)
            # Flatten the time and frequency dimension
            return element[:, times].ravel()

        self.C = _common.covariance(u, average)
        report("Covariance matrices computed!", verbose=verbose)

    def _time_index(self, trace: Trace, time: UTCDateTime | float) -> int:
        """Get the index of the sample that is closest to the given time."""
        if self.timeaxis == "utc" or isinstance(time, UTCDateTime):
            times = trace.times(type="utcdatetime").astype("float")
        else:
            times = trace.times()
        return int(np.abs(times - float(time)).argmin())

    @property
    def _shape(self) -> tuple[int, int]:
        """Number of samples along the frequency and time axis."""
        return len(self.f_pol), len(self.t_pol)

    @property
    def _extent(self) -> list[float]:
        """Limits of the time and frequency axis in plots."""
        return [
            float(self.t_pol[0]),
            float(self.t_pol[-1]),
            self.f_pol[0],
            self.f_pol[-1],
        ]

    def _check_filter(self) -> None:
        """Check that the S-transform can be inverted."""
        if (
            self.dsfacf != 1
            or self.dsfact != 1
            or self.frange is not None
            or self.trange is not None
        ):
            msg = (
                "Filtering is only supported if the polarization attributes "
                "have been computed at each time-frequency pixel. To do so, "
                "recompute the polarization attributes and set dsfacf=1, "
                "dsfact=1, frange=None, and trange=None."
            )
            raise ValueError(msg)


class TimeFrequencyAnalysis6C(_TimeFrequencyAnalysis):
    """Time-frequency domain six-component polarization analysis.

    Single-station six degree-of-freedom polarization analysis on
    time-frequency decomposed signals. The time-frequency representation is
    obtained via the S-transform (:func:`twistpy.utils.stransform`) [1], [2].

    .. hint::
        [1] Sollberger et al. (2018). *6-C polarization analysis using point
        measurements of translational and rotational ground-motion: theory and
        applications*, Geophysical Journal International, 213(1),
        https://doi.org/10.1093/gji/ggx542

        [2] Sollberger et al. (2020). *Seismological processing of six
        degree-of-freedom ground-motion data*, Sensors, 20(23),
        https://doi.org/10.3390/s20236904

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
    window : :obj:`dict`
        2-D time-frequency window within which the covariance matrices are
        averaged:

        |  window = {'number_of_periods': :obj:`float`, 'frequency_extent':
           :obj:`float`}
        |  The width of the window in time is frequency-dependent and stretches
           over 'number_of_periods' periods, where the period is defined as
           1/f. In frequency, the window stretches over the specified
           'frequency_extent' in Hz.
    dsfact : :obj:`int`, default=1
        Down-sampling factor of the time-axis prior to the computation of
        polarization attributes.
    dsfacf : :obj:`int`, default=1
        Down-sampling factor of the frequency-axis prior to the computation of
        polarization attributes.

        .. warning:: Downsampling of the frequency axis (dsfacf > 1) prevents
                the accurate computation of the inverse S-transform!
                Down-sampling should be avoided for filtering applications.

    frange : :obj:`tuple`, (f_min, f_max)
        Limit the analysis to the specified frequency band in Hz
    trange : :obj:`tuple`, (t_min, t_max)
        Limit the analysis to the specified time window. t_min and t_max should
        either be specified as a tuple of two
        :obj:`~obspy.core.utcdatetime.UTCDateTime` objects (if timeaxis='utc'),
        or as a tuple of :obj:`float` (if timeaxis='rel').
    k : :obj:`float`, default=1.
        k-value used in the S-transform, corresponding to a scaling factor that
        controls the number of oscillations in the Gaussian window. When k
        increases, the frequency resolution increases, with a corresponding
        loss of time resolution.

        .. seealso:: :func:`twistpy.utils.stransform`

    scaling_velocity : :obj:`float`, default=1.
        Scaling velocity (in m/s) that was applied to the translational data
        to ensure numerical stability. The input data is not modified, i.e. the
        amplitudes of the translational components need to be divided by the
        scaling velocity beforehand. This ensures that both translation and
        rotation amplitudes are on the same order of magnitude and
        dimensionless. Ideally, the scaling velocity is close to the S-Wave
        velocity at the receiver.
    free_surface : :obj:`bool`, default=True
        Specify whether the recording station is located at the
        free surface in order to use the corresponding polarization models.
    verbose : :obj:`bool`, default=True
        Run in verbose mode.
    timeaxis : :obj:'str', default='utc'
        Specify whether the time axis of plots is shown in UTC (timeaxis='utc')
        or in seconds relative to the first sample (timeaxis='rel').

    Attributes
    ----------
    classification : :obj:`dict`
        Dictionary containing the labels of classified wave types at each
        position of the analysis window in time and frequency. The dictionary
        has six entries corresponding to classifications for each eigenvector.

        |  classification = {'0':
           list_with_classifications_of_first_eigenvector, '1':
           list_with_classification_of_second_eigenvector, ... , '5':
           list_with_classification_of_last_eigenvector}
    wave_parameters : :obj:`dict`
        Dictionary containing the estimated wave parameters.
    t_pol : :obj:`list` of :obj:`~obspy.core.utcdatetime.UTCDateTime`
        Time axis of the computed polarization attributes.
    f_pol : :obj:`~numpy.ndarray` of :obj:`float`
        Frequency axis of the computed polarization attributes.
    C : :obj:`~numpy.ndarray` of :obj:`~numpy.complex128`
        Complex covariance matrices at each window position
    dop : :obj:`~numpy.ndarray` of :obj:`float`
        Degree of polarization as a function of time- and frequency.
    time : :obj:`list` of :obj:`~obspy.core.utcdatetime.UTCDateTime`
        Time axis of the input traces
    delta : :obj:`float`
        Sampling interval of the input data in seconds
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        traN: Trace,  # noqa: N803
        traE: Trace,  # noqa: N803
        traZ: Trace,  # noqa: N803
        rotN: Trace,  # noqa: N803
        rotE: Trace,  # noqa: N803
        rotZ: Trace,  # noqa: N803
        window: dict,
        dsfacf: int = 1,
        dsfact: int = 1,
        frange: tuple[float, float] | None = None,
        trange: tuple[UTCDateTime | float, UTCDateTime | float] | None = None,
        k: float = 1,
        scaling_velocity: float = 1.0,
        free_surface: bool = True,  # noqa: FBT001, FBT002
        verbose: bool = True,  # noqa: FBT001, FBT002
        timeaxis: str = "utc",
    ) -> None:
        self.dop = None
        self.phi_r = None
        self.c_r = None
        self.xi = None
        self.phi_l = None
        self.c_l = None
        self.traN, self.traE, self.traZ = traN, traE, traZ
        self.rotN, self.rotE, self.rotZ = rotN, rotE, rotZ
        self.scaling_velocity = scaling_velocity
        self.free_surface = free_surface
        self.classification: dict[str, np.ndarray | None] = {
            str(eigenvector): None for eigenvector in range(6)
        }
        self.wave_parameters = {
            "P": dict.fromkeys(("vp", "vp_to_vs", "theta", "phi", "lh")),
            "SV": dict.fromkeys(("vp", "vp_to_vs", "theta", "phi", "lh")),
            "SH": dict.fromkeys(("vs", "theta", "phi", "lh")),
            "R": dict.fromkeys(("vr", "phi", "xi", "lh")),
            "L": dict.fromkeys(("vl", "phi", "lh")),
        }
        self._setup(
            self._traces,
            window,
            dsfacf=dsfacf,
            dsfact=dsfact,
            frange=frange,
            trange=trange,
            k=k,
            verbose=verbose,
            timeaxis=timeaxis,
        )

    @property
    def _traces(self) -> list[Trace]:
        """Input data."""
        return [
            self.traN,
            self.traE,
            self.traZ,
            self.rotN,
            self.rotE,
            self.rotZ,
        ]

    def classify(
        self,
        svm: SupportVectorMachine,
        eigenvector_to_classify: int = 0,
        compute_dop: bool = True,  # noqa: FBT001, FBT002
    ) -> None:
        """Classify wave types using a support vector machine.

        Parameters
        ----------
        svm : :obj:`~twistpy.MachineLearning.SupportVectorMachine`
            Trained support vector machine used for wave type classification
        eigenvector_to_classify : :obj:`int`, optional, default=0
            Integer value identifying the eigenvector that will be classified.
            The eigenvectors are sorted in descending order of their
            corresponding eigenvalue

            |  If 0: first eigenvector, corresponding to the dominant signal in
               the time window (associated with the largest eigenvalue).
        compute_dop : :obj:`bool`, optional, default = True
            Specify whether the degree of polarization is computed.
        """
        key = str(eigenvector_to_classify)
        if self.classification[key] is not None:
            report(
                "Wave types are already classified for eigenvector with "
                f"number '{key}'! Classification will not be run a second "
                "time. To access the previous classification, check the "
                f"attribute TimeFrequencyAnalysis6C.classification['{key}']"
            )
            return

        report(
            "Performing eigen-decomposition of covariance matrices...",
            verbose=self.verbose,
        )
        eigenvalues, eigenvectors = np.linalg.eigh(self.C)
        if compute_dop:
            self.dop = _common.degree_of_polarization(eigenvalues).reshape(
                self._shape
            )
        eigenvectors = _common.orient_eigenvectors(
            eigenvectors, eigenvector_to_classify
        )
        report(
            "Eigenvectors and eigenvalues have been computed!",
            verbose=self.verbose,
        )
        report("Wave type classification in progress...", verbose=self.verbose)
        self.classification[key] = np.reshape(
            _common.classify_eigenvectors(
                svm, eigenvectors[:, :, -(eigenvector_to_classify + 1)]
            ),
            self._shape,
        )
        report("Wave types have been classified!", verbose=self.verbose)

    def polarization_analysis(
        self,
        estimator_configuration: EstimatorConfiguration | None = None,
        plot: bool = False,  # noqa: FBT001, FBT002
    ) -> None:
        r"""Perform polarization analysis.

        If the configured method is 'ML', the estimated wave parameters are
        stored in the attributes phi_l and c_l (Love waves), as well as phi_r,
        c_r, and xi (Rayleigh waves). For all other methods, they are stored in
        the attribute wave_parameters. Wave parameters are NaN where the
        corresponding wave type was not detected by the machine learning
        classification.

        Parameters
        ----------
        estimator_configuration : :obj:`.EstimatorConfiguration`
            Estimator Configuration to be used in the polarization analysis
        plot : :obj:`bool`, default=False
            Plot the estimated wave parameters. Not supported for the method
            'ML'.
        """
        if estimator_configuration is None:
            msg = (
                "Please provide an EstimatorConfiguration for polarization "
                "analysis!"
            )
            raise ValueError(msg)
        if plot:
            self._check_plot(estimator_configuration)

        # Classify wave types if this has not been done already.
        eigenvector = estimator_configuration.eigenvector
        if (
            estimator_configuration.use_ml_classification
            and self.classification[str(eigenvector)] is None
        ):
            self.classify(estimator_configuration.svm, eigenvector)

        report("Computing wave parameters...", verbose=self.verbose)
        eigenvalues, eigenvectors = np.linalg.eigh(self.C)
        self.dop = _common.degree_of_polarization(eigenvalues).reshape(
            self._shape
        )
        eigenvectors = _common.orient_eigenvectors(eigenvectors, eigenvector)

        for wave_type in estimator_configuration.wave_types:
            if estimator_configuration.use_ml_classification:
                indices = (
                    self.classification[str(eigenvector)].ravel() == wave_type
                )
            else:
                indices = np.ones(len(self.C), dtype="bool")
            # Estimate wave parameters directly from the specified eigenvector
            # if method=='ML'
            if estimator_configuration.method == "ML":
                parameters = _common.surface_wave_parameters(
                    wave_type,
                    eigenvectors[:, :, -(eigenvector + 1)],
                    indices,
                    self.scaling_velocity,
                )
                for name, value in parameters.items():
                    setattr(self, name, value.reshape(self._shape))
            else:
                self._estimate(
                    estimator_configuration, wave_type, eigenvectors, indices
                )

        if plot:
            self.plot_wave_parameters(
                estimator_configuration=estimator_configuration
            )

    def _estimate(
        self,
        configuration: EstimatorConfiguration,
        wave_type: str,
        eigenvectors: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        """Estimate the wave parameters of one wave type by grid search."""
        report(
            f"Estimating wave parameters for {wave_type}-Waves...",
            verbose=self.verbose,
        )
        covariances = self.C[indices]
        if configuration.method in {"MVDR", "BARTLETT"}:
            covariances = covariances / np.linalg.norm(
                covariances, axis=(1, 2), keepdims=True
            )
        best = np.zeros(len(covariances), dtype="int")
        likelihood = np.zeros(len(covariances))
        for chunk, power in _common.grid_search(
            configuration, wave_type, covariances, eigenvectors[indices]
        ):
            best[chunk] = np.nanargmax(power, axis=1)
            likelihood[chunk] = np.nanmax(power, axis=1)
        estimates = {
            name: values[best]
            for name, values in configuration.search_grid(wave_type).items()
        }
        estimates["lh"] = likelihood
        for name, values in estimates.items():
            result = np.full(len(self.C), np.nan)
            result[indices] = values
            self.wave_parameters[wave_type][name] = result.reshape(self._shape)
        report("Done!", verbose=self.verbose)

    @staticmethod
    def _check_plot(configuration: EstimatorConfiguration) -> None:
        """Check that there is something to plot for the configuration."""
        if configuration.method == "ML":
            msg = "Plotting is not supported for the method 'ML'!"
            raise ValueError(msg)

    def plot_wave_parameters(
        self,
        estimator_configuration: EstimatorConfiguration,
        lh_min: float | None = None,
        lh_max: float | None = None,
    ) -> None:
        r"""Plot estimated wave parameters.

        Parameters
        ----------
        estimator_configuration : :obj:`.EstimatorConfiguration`
            Estimator configuration object
        lh_min : :obj:`float`, optional
            Minimum likelihood for which wave parameters are plotted. Defaults
            to the minimum of the estimated likelihood.
        lh_max : :obj:`float`, optional
            Maximum likelihood for which wave parameters are plotted. Defaults
            to the maximum of the estimated likelihood.
        """
        self._check_plot(estimator_configuration)
        for wave_type in estimator_configuration.wave_types:
            self._plot_wave_type(
                estimator_configuration, wave_type, lh_min, lh_max
            )
        plt.show()

    def _plot_wave_type(
        self,
        configuration: EstimatorConfiguration,
        wave_type: str,
        lh_min: float | None,
        lh_max: float | None,
    ) -> None:
        """Plot the estimated parameters of one wave type."""
        parameters = self.wave_parameters[wave_type]
        likelihood = parameters["lh"]
        if likelihood is None:
            msg = (
                f"Wave parameters for '{wave_type}'-waves have not been "
                "computed yet!"
            )
            raise ValueError(msg)
        if np.isnan(likelihood).all():
            report(f"No {wave_type}-waves have been detected!")
            return
        lh_min = np.nanmin(likelihood) if lh_min is None else lh_min
        lh_max = np.nanmax(likelihood) if lh_max is None else lh_max

        wave_names = {"R": "Rayleigh", "L": "Love"}
        wave_name = wave_names.get(wave_type, wave_type)
        velocity_name = {
            "R": "Rayleigh-wave phase velocity",
            "L": "Love-wave velocity",
            "SH": "S-wave velocity",
        }.get(wave_type, "P-wave velocity")
        azimuth_range = (
            configuration.phi[:2] if wave_type in {"L", "SH"} else (0, 360)
        )
        # Title, color map, limits, and label for each parameter
        styles = {
            "vp_to_vs": (
                "Vp/Vs Ratio",
                "inferno",
                configuration.vp_to_vs[:2],
                "Vp/Vs",
            ),
            "theta": (
                "Incidence angle",
                "inferno",
                configuration.theta[:2],
                "Degrees",
            ),
            "phi": ("Propagation Azimuth", "hsv", azimuth_range, "Degrees"),
            "xi": ("Ellipticity angle", "Spectral", (-90, 90), "Degrees"),
        }
        for name in ("vp", "vs", "vl", "vr"):
            limits = getattr(configuration, name)[:2]
            styles[name] = (velocity_name, "inferno", limits, "m/s")

        names = [name for name in parameters if name != "lh"]
        rows = len(names) + 1
        _, ax = plt.subplots(
            rows,
            1,
            sharex=True,
            figsize=(10, 2.2 * rows),
            layout="constrained",
        )
        self._plot_panel(
            ax[0],
            likelihood,
            (
                f"{wave_name}-wave model fit",
                "inferno",
                (lh_min, lh_max),
                "Estimator power",
            ),
        )
        alpha = np.ma.filled(
            Normalize(vmin=lh_min, vmax=lh_max)(np.nan_to_num(likelihood)), 0
        ).clip(0, 1)
        alpha[np.isnan(likelihood)] = 0
        for axis, name in zip(ax[1:], names, strict=True):
            self._plot_panel(axis, parameters[name], styles[name], alpha=alpha)
        for axis in ax:
            axis.set_ylabel("Frequency (Hz)")
        _common.label_time_axis(ax, self.timeaxis)

    def _plot_panel(
        self,
        ax: Axes,
        values: np.ndarray,
        style: tuple[str, str, tuple[float, float], str],
        alpha: np.ndarray | None = None,
    ) -> None:
        """Plot an image as a function of time and frequency."""
        title, cmap, (vmin, vmax), label = style
        ax.imshow(
            values,
            origin="lower",
            cmap=cmap,
            aspect="auto",
            extent=self._extent,
            alpha=alpha,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title)
        colorbar = plt.colorbar(
            ScalarMappable(Normalize(vmin=vmin, vmax=vmax), cmap=cmap),
            ax=ax,
            extend="max",
        )
        colorbar.set_label(label)
        if label == "Degrees" and (vmax - vmin) % 180 == 0:
            # Show the full range of angles, e.g. -90, -45, 0, 45, 90
            colorbar.set_ticks(np.linspace(vmin, vmax, 5))

    def filter(
        self,
        svm: SupportVectorMachine,
        wave_types: Sequence[str] = ("P", "SV", "R"),
        no_of_eigenvectors: int = 1,
        suppress: bool = False,  # noqa: FBT001, FBT002
    ) -> dict[str, np.ndarray]:
        r"""Separate the wavefield into different wave types.

        Parameters
        ----------
        svm : :obj:`~twistpy.polarization.machinelearning.SupportVectorMachine`
            Support vector machine for wave type classification
        wave_types : :obj:`list`, default=['P', 'SV', 'R']
            List of wave types to separate
        no_of_eigenvectors : :obj:`int`, default=1
            Number of eigenvectors to classify and use in the separated data
        suppress: :obj:`bool`, default=False
            If set to True, the wave types in listed in wave_types are
            suppressed from the data instead of being isolated
        """
        self._check_filter()
        for eigenvector in range(no_of_eigenvectors):
            self.classify(svm=svm, eigenvector_to_classify=eigenvector)

        # Compute eigenvectors for projection
        _, eigenvectors = np.linalg.eigh(self.C)

        # Compute S-transform of each component
        transforms = [
            stransform(trace.data, k=self.k) for trace in self._traces
        ]
        f_stran = transforms[0][1]
        data_st = np.stack([st.ravel() for st, _ in transforms], axis=-1)

        # Project data into coordinate frame spanned by eigenvectors
        data_proj = np.einsum("...i,...ij->...j", data_st, eigenvectors)

        # Coefficients that belong to each of the wave types
        detected = {}
        for wave_type in wave_types:
            detected[wave_type] = np.zeros(data_proj.shape, dtype="bool")
            for eigenvector in range(no_of_eigenvectors):
                detected[wave_type][:, -(eigenvector + 1)] = (
                    self.classification[str(eigenvector)].ravel() == wave_type
                )

        def back_project(keep: np.ndarray) -> np.ndarray:
            filtered = np.einsum(
                "...j,...ij->...i", data_proj * keep, eigenvectors.conj()
            ).reshape(*self._shape, 6)
            return np.stack(
                [
                    istransform(filtered[:, :, trace], f=f_stran, k=self.k)
                    for trace in range(6)
                ],
                axis=-1,
            )

        if suppress:
            filtered = back_project(~np.any(list(detected.values()), axis=0))
            return {wave_type: filtered.copy() for wave_type in wave_types}
        return {
            wave_type: back_project(keep)
            for wave_type, keep in detected.items()
        }

    def _classification_labels(
        self, eigenvector: int, clip: float
    ) -> np.ndarray:
        """Convert wave types to numbers for plotting."""
        numbers = {
            "P": 0,
            "SV": 1,
            "SH": 2,
            "L": 2,
            "R": 3,
            "Noise": NOISE,
        }
        classification = self.classification[str(eigenvector)]
        labels = np.array(
            [numbers[wave_type] for wave_type in classification.ravel()]
        ).reshape(classification.shape)
        labels[
            self.signal_amplitudes_st < clip * self.signal_amplitudes_st.max()
        ] = NOISE
        return labels

    def plot_classification(
        self, ax: Axes, classified_eigenvector: int = 0, clip: float = 0.05
    ) -> None:
        """Plot wave type labels as a function of time and frequency.

        Parameters
        ----------
        ax : :obj:`~matplotlib.axes.Axes`
            Matplotlib Axes instance where the classification should be plotted
        classified_eigenvector : :obj:`int`, default = 0
            Specify for which eigenvector the classification is plotted
        clip : :obj:`float`, default=0.05 (between 0 and 1)
            Results are only plotted at time-frequency points where the signal
            amplitudes exceed a value of amplitudes * maximum amplitude in the
            signal (given by the l2-norm of all three components).
        """
        if self.classification[str(classified_eigenvector)] is None:
            msg = (
                "No wave types have been classified for this eigenvector yet "
                f"(eigenvector: {classified_eigenvector})!"
            )
            raise ValueError(msg)

        # The classification of the second eigenvector is not plotted at
        # positions where the first eigenvector was classified as Noise, as
        # there should not be any signal there. This avoids plotting noise
        # samples that randomly align with one of the polarization vectors.
        alpha = None
        if (
            classified_eigenvector != 0
            and self.classification["0"] is not None
        ):
            alpha = (self._classification_labels(0, clip) != NOISE).astype(
                "float"
            )
        cmap = ListedColormap(["blue", "red", "green", "yellow", "white"])
        # The color limits are fixed, so that the colors match the color bar
        # even if some of the wave types have not been detected.
        norm = Normalize(vmin=0, vmax=NOISE)
        ax.imshow(
            self._classification_labels(classified_eigenvector, clip),
            origin="lower",
            extent=self._extent,
            cmap=cmap,
            norm=norm,
            aspect="auto",
            alpha=alpha,
            interpolation="nearest",
        )
        colorbar = plt.colorbar(
            ScalarMappable(norm, cmap=cmap), ax=ax, extend="max"
        )
        colorbar.set_ticks([0.4, 1.2, 2.0, 2.8, 3.6])
        colorbar.set_ticklabels(["P", "SV", "SH", "R", "Noise"])
        colorbar.set_label("Wave type")
        _common.label_time_axis([ax], self.timeaxis)

    def _plot_seismograms(self, ax: Axes) -> None:
        """Plot the input data."""
        formats = ("k:", "k--", "k", "r:", "r--", "r")
        labels = ("traN", "traE", "traZ", "rotN", "rotE", "rotZ")
        _common.plot_traces(
            ax, zip(self._traces, formats, labels, strict=True), self.timeaxis
        )


class TimeFrequencyAnalysis3C(_TimeFrequencyAnalysis):
    r"""Time-frequency domain three-component polarization analysis.

    Single-station three-component polarization analysis on time-frequency
    decomposed signals. The time-frequency representation is obtained via the
    S-transform (:func:`twistpy.utils.stransform`).

    Parameters
    ----------
    N : :obj:`~obspy.core.trace.Trace`
     North component seismogram
    E : :obj:`~obspy.core.trace.Trace`
     East component seismogram
    Z : :obj:`~obspy.core.trace.Trace`
        Vertical component seismogram (positive upwards), see
        :ref:`conventions`
    window : :obj:`dict`
        2-D time-frequency window within which the covariance matrices are
        averaged:

        |  window = {'number_of_periods': :obj:`float`, 'frequency_extent':
           :obj:`float`}
        |  The width of the window in time is frequency-dependent and stretches
           over 'number_of_periods' periods, where the period is defined as
           1/f. In frequency, the window stretches over the specified
           'frequency_extent' in Hz.
    dsfact : :obj:`int`, default=1
        Down-sampling factor of the time-axis prior to the computation of
        polarization attributes.
    dsfacf : :obj:`int`, default=1
        Down-sampling factor of the frequency-axis prior to the computation of
        polarization attributes.

        .. warning:: Downsampling of the frequency axis (dsfacf > 1) prevents
                the accurate computation of the inverse S-transform!
                Down-sampling should be avoided for filtering applications.

    frange : :obj:`tuple`, (f_min, f_max)
        Limit the analysis to the specified frequency band in Hz
    trange : :obj:`tuple`, (t_min, t_max)
        Limit the analysis to the specified time window. t_min and t_max should
        either be specified as a tuple of two
        :obj:`~obspy.core.utcdatetime.UTCDateTime` objects (if timeaxis='utc'),
        or as a tuple of :obj:`float` (if timeaxis='rel').
    k : :obj:`float`, default=1.
        k-value used in the S-transform, corresponding to a scaling factor that
        controls the number of oscillations in the Gaussian window. When k
        increases, the frequency resolution increases, with a corresponding
        loss of time resolution.

        .. seealso:: :func:`twistpy.utils.stransform`

    verbose : :obj:`bool`, default=True
        Run in verbose mode.
    timeaxis : :obj:'str', default='utc'
        Specify whether the time axis of plots is shown in UTC (timeaxis='utc')
        or in seconds relative to the first sample (timeaxis='rel').

    Attributes
    ----------
    t_pol : :obj:`list` of :obj:`~obspy.core.utcdatetime.UTCDateTime`
        Time axis of the computed polarization attributes.
    f_pol : :obj:`~numpy.ndarray` of :obj:`float`
        Frequency axis of the computed polarization attributes.
    C : :obj:`~numpy.ndarray` of :obj:`~numpy.complex128`
        Complex covariance matrices at each window position
    time : :obj:`list` of :obj:`~obspy.core.utcdatetime.UTCDateTime`
        Time axis of the input traces
    delta : :obj:`float`
        Sampling interval of the input data in seconds
    dop : 2D :obj:`numpy.ndarray` of :obj:`float`
        Degree of polarization estimated at each window position in time and
        frequency.

        .. hint:: The definition of the degree of polarization follows the one
                from Samson & Olson (1980): *Some comments on the descriptions
                of the polarization states of waves*, Geophysical Journal of
                the Royal Astronomical Society,
                https://doi.org/10.1111/j.1365-246X.1980.tb04308.x. It is
                defined as:

                .. math::
                    P^2=\sum_{j,k=1}^{n}(\lambda_j-\lambda_k)^2/
                    [2(n-1)(\sum_{j=1}^{n}\lambda_j)^2]

                where :math:`P^2` is the degree of polarization and
                :math:`\lambda_j` are the eigenvalues of the covariance matrix.
    elli : 2D :obj:`numpy.ndarray` of :obj:`float`
        Ellipticity estimated at each window position
    inc1 : 2D :obj:`numpy.ndarray` of :obj:`float`
        Inclination of the major semi-axis of the polarization ellipse
        estimated at each window position
    inc2 : 2D :obj:`numpy.ndarray` of :obj:`float`
        Inclination of the minor semi-axis of the polarization ellipse
        estimated at each window position
    azi1 : 2D :obj:`numpy.ndarray` of :obj:`float`
        Azimuth of the major semi-axis of the polarization ellipse estimated at
        each window position
    azi2 : 2D :obj:`numpy.ndarray` of :obj:`float`
        Azimuth of the minor semi-axis of the polarization ellipse estimated at
        each window position
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        N: Trace,  # noqa: N803
        E: Trace,  # noqa: N803
        Z: Trace,  # noqa: N803
        window: dict,
        dsfacf: int = 1,
        dsfact: int = 1,
        frange: tuple[float, float] | None = None,
        trange: tuple[UTCDateTime | float, UTCDateTime | float] | None = None,
        k: float = 1,
        verbose: bool = True,  # noqa: FBT001, FBT002
        timeaxis: str = "utc",
    ) -> None:
        self.dop = None
        self.elli = None
        self.inc1 = None
        self.inc2 = None
        self.azi1 = None
        self.azi2 = None
        self.N, self.E, self.Z = N, E, Z
        self._setup(
            [N, E, Z],
            window,
            dsfacf=dsfacf,
            dsfact=dsfact,
            frange=frange,
            trange=trange,
            k=k,
            verbose=verbose,
            timeaxis=timeaxis,
        )

    def polarization_analysis(self) -> None:
        r"""Perform polarization analysis."""
        report(
            "Computing polarization attributes...",
            verbose=self.verbose,
        )
        eigenvalues, eigenvectors = np.linalg.eigh(self.C)
        self.dop = _common.degree_of_polarization(eigenvalues).reshape(
            self._shape
        )
        eigenvectors = _common.orient_eigenvectors(eigenvectors)
        attributes = _common.polarization_ellipse(eigenvectors[:, :, -1])
        for name, value in attributes.items():
            setattr(self, name, value.reshape(self._shape))
        report(
            "Polarization attributes have been computed!",
            verbose=self.verbose,
        )

    def _filter_mask(
        self, params: dict[str, tuple[float, float]], *, smooth_mask: bool
    ) -> np.ndarray:
        """Get a mask that is 1 where signal is kept and 0 elsewhere."""
        mask = np.ones(self._shape)
        for name, (lower, upper) in params.items():
            attribute = getattr(self, name)
            mask *= (attribute >= lower) & (attribute <= upper)
        if smooth_mask:
            mask = uniform_filter1d(mask, size=self.window_f_samples, axis=0)
            for i, size in enumerate(self.window_t_samples):
                mask[i, :] = uniform_filter1d(mask[i, :], size=size)
        return mask

    def filter(  # noqa: PLR0913, PLR0917
        self,
        plot_filtered_attributes: bool = False,  # noqa: FBT001, FBT002
        suppress: bool = False,  # noqa: FBT001, FBT002
        smooth_mask: bool = False,  # noqa: FBT001, FBT002
        return_mask: bool = False,  # noqa: FBT001, FBT002
        clip: float = 0.05,
        log_frequency: bool = False,  # noqa: FBT001, FBT002
        fmin: float | None = None,
        fmax: float | None = None,
        no_of_eigenvectors: int = 1,
        **kwargs: tuple[float, float] | None,
    ) -> Stream | tuple[Stream, np.ndarray]:
        r"""Filter data based on polarization attributes.

        Parameters
        ----------
         **kwargs : For example elli=[0, 0.3]
            Polarization attributes used for filtering. The filter parameters
            are specified as a list with two entries, specifying the range of
            the polarization attributes that are kept by the filter. In the
            above example the filter would only retain all signal with an
            ellipticity between 0 and 0.3 and suppress all signal with an
            ellipticity larger than 0.3. Multiple polarization attributes can
            be specified.

            .. hint:: Supported polariziation attributes are:

                dop (degree of polarization)

                elli (Ellipticity)

                inc1 (Incidence angle of major semi axis)

                inc2 (Incidence angle of minor semi axis)

                azi1 (Azimuth of the major semi axis)

                azi2 (Azimuth of the minor semi axis)

        plot_filtered_attributes : :obj:`bool`, default = False
            If set to True, a plot will be generated that shows the
            polarization attributes after filtering
        suppress : :obj:`bool`, default = False
            If set to True the polarization states that fulfill the filtering
            criterion will be suppressed from the data while preserving any
            underlying signal that is orthogonal to the polarization state.
        no_of_eigenvectors : :obj:`int`, optional
            Number of eigenvectors to be isolate or suppress from the signal.
            For example, no_of_eigenvectors=2 and suppress=True will suppress
            all signal that is aligned with the first two principal
            eigenvectors of the data covariance matrix.
        smooth_mask : :obj:`bool`, default = False
            If set to True, the filter mask will be smoothed within the same
            time-frequency window that was used to compute the polarization
            attributes
        return_mask : :obj:`bool`, default = False
            If set to True, the filter mask will be returned after the function
            is called.
        clip : :obj:`float`, default = 0.05
            Only used if plot_filtered_attributes = True. Results are only
            plotted at time-frequency points where the signal amplitudes exceed
            a value of amplitudes * maximum amplitude in the signal (given by
            the l2-norm of all three components).
        log_frequency : :obj:`bool` = False
            Only used if plot_filtered_attributes = True. Plot polarization
            attributes on a logarithmic frequency axis.
        fmin : :obj:`float`, optional
            Only used if plot_filtered_attributes = True. Set the lower limit
            of the frequency axis.
        fmax : :obj:`float`, optional
            Only used if plot_filtered_attributes = True. Set the upper limit
            of the frequency axis.

        Returns
        -------
        data_filtered : :obj:`~obspy.core.stream.Stream`
            Filtered data. The order of traces in the stream is Z, N, E.
        """
        self._check_filter()
        if no_of_eigenvectors not in {1, 2}:
            msg = (
                "The parameter no_of_eigenvectors must be set to either 1 or 2"
            )
            raise ValueError(msg)

        params = {
            name: limits
            for name, limits in kwargs.items()
            if limits is not None
        }
        if not params:
            msg = "No values provided"
            raise ValueError(msg)

        if self.elli is None:
            msg = "No polarization attributes computed yet!"
            raise ValueError(msg)

        # Compute eigenvectors for projection
        _, eigenvectors = np.linalg.eigh(self.C)

        # Compute S-transform of each component
        transforms = [
            stransform(trace.data, k=self.k)
            for trace in (self.N, self.E, self.Z)
        ]
        f_stran = transforms[0][1]
        data_st = np.stack([st for st, _ in transforms], axis=-1)

        mask = self._filter_mask(params, smooth_mask=smooth_mask)
        indx = mask > 0

        # Only keep or suppress data that is aligned with the principal
        # eigenvectors
        signal_space = 3 - no_of_eigenvectors
        projected = _common.project(
            data_st[indx],
            eigenvectors[indx.ravel()],
            slice(0, signal_space) if suppress else slice(signal_space, 3),
        )
        if suppress:
            separated = data_st
            separated[indx] = projected
        else:
            separated = np.zeros_like(data_st)
            separated[indx] = projected
            separated *= mask[:, :, np.newaxis]

        data_filtered = Stream(
            traces=[self.Z.copy(), self.N.copy(), self.E.copy()]
        )
        for trace, component in zip(data_filtered, (2, 0, 1), strict=True):
            trace.data = istransform(
                separated[:, :, component], f=f_stran, k=self.k
            )

        if plot_filtered_attributes:
            self.plot(
                show=False,
                alpha=mask,
                seismograms=data_filtered,
                clip=clip,
                log_frequency=log_frequency,
                fmin=fmin,
                fmax=fmax,
            )
        if return_mask:
            return data_filtered, mask
        return data_filtered

    def plot(  # noqa: PLR0913, PLR0917
        self,
        clip: float = 0.05,
        major_semi_axis: bool = True,  # noqa: FBT001, FBT002
        show: bool = True,  # noqa: FBT001, FBT002
        alpha: np.ndarray | None = None,
        seismograms: Stream | None = None,
        log_frequency: bool = False,  # noqa: FBT001, FBT002
        fmin: float | None = None,
        fmax: float | None = None,
    ) -> None:
        """Plot polarization analysis.

        Parameters
        ----------
        clip : :obj:`float`, default=0.05 (between 0 and 1)
            Results are only plotted at time-frequency points where the signal
            amplitudes exceed a value of amplitudes * maximum amplitude in the
            signal (given by the l2-norm of all three components).
        major_semi_axis : obj:`bool`, default=True
            If True, the inclination and azimuth of the major semi-axis is
            plotted. Otherwise (major_semi_axis=False), The inclination and
            azimuth are plotted for the minor semi-axis.
        show : :obj:`bool`, default=True
            Display the plot directly after plotting. If set to False, the plot
            will only show up once
            :func:`~matplotlib.pyplot.show` is called.
        alpha : :obj:`numpy.ndarray`, default = None
            A mask (values between zero and 1) of the same dimension as the
            polarization attributes, that will be plotted on the alpha channel.
        seismograms : :obj:`obspy.core.Stream`, default = None
            Manually provide seismograms to be plotted in the first panel. By
            default, the input data is plotted.
        log_frequency : :obj:`bool` Optional, Default = False
            Plot polarization attributes on a logarithmic frequency axis.
        fmin : :obj:`float`, optional
            Set the lower limit of the frequency axis.
        fmax : :obj:`float`, optional
            Set the upper limit of the frequency axis.
        """
        if self.elli is None:
            msg = "No polarization attributes have been computed so far!"
            raise ValueError(msg)

        alpha_channel = np.ones(self.dop.shape)
        if alpha is not None:
            alpha_channel *= alpha
        alpha_channel[
            self.signal_amplitudes_st < clip * self.signal_amplitudes_st.max()
        ] = 0
        alpha_channel = alpha_channel.clip(0, 1)

        number, name = (1, "major") if major_semi_axis else (2, "minor")
        # Attribute, title, color map, upper limit, and label for each panel
        panels = (
            ("elli", "Ellipticity", "inferno", 1, "Ellipticity"),
            (
                f"inc{number}",
                f"Inclination of {name} semi-axis",
                "inferno",
                90,
                "Inclination (Degrees)",
            ),
            (
                f"azi{number}",
                f"Azimuth of {name} semi-axis",
                "twilight",
                180,
                "Azimuth (Degrees)",
            ),
            ("dop", "Degree of polarization", "inferno", 1, "DOP"),
        )
        with plt.rc_context({"axes.grid": False}):
            _, ax = plt.subplots(5, 1, sharex=True, figsize=(10, 10))
            self._plot_seismograms(ax[0], seismograms=seismograms)
            ax[0].set_ylabel("Amplitude")
            for axis, (attribute, title, cmap, vmax, label) in zip(
                ax[1:], panels, strict=True
            ):
                if log_frequency:
                    axis.set_yscale("log")
                axis.pcolorfast(
                    (self.t_pol[0], self.t_pol[-1]),
                    (self.f_pol[0], self.f_pol[-1]),
                    getattr(self, attribute),
                    alpha=alpha_channel,
                    cmap=cmap,
                    vmin=0,
                    vmax=vmax,
                )
                axis.set_ylim(
                    bottom=self.f_pol[1] if fmin is None else fmin,
                    top=self.f_pol[-1] if fmax is None else fmax,
                )
                colorbar = plt.colorbar(
                    ScalarMappable(Normalize(vmin=0, vmax=vmax), cmap=cmap),
                    ax=axis,
                    extend="max",
                )
                colorbar.set_label(label)
                axis.set_title(title)
                axis.set_ylabel("Frequency (Hz)")

        # Ensure that all subplots have the same width
        pos = ax[4].get_position()
        pos0 = ax[0].get_position()
        ax[0].set_position([pos0.x0, pos0.y0, pos.width, pos.height])
        _common.label_time_axis(ax[1:], self.timeaxis)
        if show:
            plt.show()

    def _plot_seismograms(
        self, ax: Axes, seismograms: Stream | None = None
    ) -> None:
        """Plot the input data or the provided seismograms (Z, N, E)."""
        z, n, e = seismograms or (self.Z, self.N, self.E)
        _common.plot_traces(
            ax, [(n, "k:", "N"), (e, "k--", "E"), (z, "k", "Z")], self.timeaxis
        )
