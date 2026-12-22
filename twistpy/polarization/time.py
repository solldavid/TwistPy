# Copyright (C) 2022 The TwistPy Developers
"""Time domain polarization analysis."""

from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import matplotlib.pyplot as plt
import numpy as np
from obspy import Stream, Trace
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert

from twistpy._log import report
from twistpy.polarization import _common

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes

    from twistpy.polarization.estimator import EstimatorConfiguration
    from twistpy.polarization.machinelearning import SupportVectorMachine


class _TimeDomainAnalysis(_common.Analysis):
    """Base class of the time domain analyses."""

    def _setup(
        self,
        traces: Sequence[Trace],
        window: dict,
        timeaxis: str,
        *,
        verbose: bool,
    ) -> None:
        """Compute the covariance matrix at each window position."""
        _common.check_traces(traces)
        self.window = window
        self.verbose = verbose
        self.timeaxis = timeaxis
        self.time = _common.time_axis(traces[0], timeaxis)
        self.delta = traces[0].stats.delta
        self.window_length_samples = 2 * int(
            (window["window_length_seconds"] / self.delta) / 2
        )
        positions = slice(
            self._valid.start,
            self._valid.stop,
            max(1, int((1 - window["overlap"]) * self.window_length_samples)),
        )
        self.t_windows = self.time[positions]
        # Compute the analytic signal
        u = np.array([hilbert(trace.data) for trace in traces]).T
        # Compute covariance matrices
        report("Computing covariance matrices...", verbose=verbose)
        self.C = _common.covariance(
            u,
            lambda element: _common.smooth(
                element, self.window_length_samples
            )[positions],
        )
        report("Covariance matrices computed!", verbose=verbose)

    @property
    def _valid(self) -> slice:
        """Samples at which the time window is fully inside the data."""
        half = self.window_length_samples // 2
        return slice(half, -1 - half)


class TimeDomainAnalysis6C(_TimeDomainAnalysis):
    r"""Time domain six-component polarization analysis.

    Single-station six degree-of-freedom polarization analysis in the time
    domain. Polarization analysis is performed in a sliding time window using
    the complex analytic signal [1].

    [1] Sollberger et al. (2018). *6-C polarization analysis using point
    measurements of translational and rotational ground-motion: theory and
    applications*, Geophysical Journal International, 213(1),
    https://doi.org/10.1093/gji/ggx542

    .. note:: It is recommended to bandpass filter the data to a narrow
       frequency band before attempting a time-domain polarization analysis in
       order to avoid that dispersion effects  and wave type interference
       affect the polarization.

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
        Window parameters defined as:

        |  window = {'window_length_seconds': :obj:`float`, 'overlap':
           :obj:`float`}
        |  Overlap should be on the interval 0 (no overlap between subsequent
           time windows) and 1 (complete overlap, window is moved by 1 sample
           only).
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
    timeaxis : :obj:`str`, default='utc'
        Specify whether the time axis of plots is shown in UTC (timeaxis='utc')
        or in seconds relative to the first sample (timeaxis='rel').

    Attributes
    ----------
    classification : :obj:`dict`
        Dictionary containing the labels of classified wave types at each
        position of the sliding time window. The dictionary has up to six
        entries corresponding to classifications for each eigenvector.

        | classification = {'0':
           list_with_classifications_of_first_eigenvector, '1':
           list_with_classification_of_second_eigenvector, ... , '5':
           list_with_classification_of_last_eigenvector}
    t_windows : :obj:`list` of :obj:`~obspy.core.utcdatetime.UTCDateTime`
        Window positions of the sliding time window on the time axis (center
        point of the window)
    C : :obj:`~numpy.ndarray` of :obj:`~numpy.complex128`
        Complex covariance matrices at each window position
    time : :obj:`list` of :obj:`~obspy.core.utcdatetime.UTCDateTime`
        Time axis of the input traces
    delta : :obj:`float`
        Sampling interval of the input data in seconds
    window_length_samples : :obj:`int`
        Window length in samples
    dop : :obj:`numpy.ndarray` of :obj:`float`
        Degree of polarization estimated at each window position.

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
        self.P = {"P": None, "SV": None, "R": None, "L": None, "SH": None}
        self.traN, self.traE, self.traZ = traN, traE, traZ
        self.rotN, self.rotE, self.rotZ = rotN, rotE, rotZ
        self.scaling_velocity = scaling_velocity
        self.free_surface = free_surface
        self.classification: dict[str, np.ndarray | None] = {
            str(eigenvector): None for eigenvector in range(6)
        }
        self._setup(
            [traN, traE, traZ, rotN, rotE, rotZ],
            window,
            timeaxis,
            verbose=verbose,
        )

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
                f"attribute TimeDomainAnalysis6C.classification['{key}']"
            )
            return

        report(
            "Performing eigen-decomposition of covariance matrices...",
            verbose=self.verbose,
        )
        eigenvalues, eigenvectors = np.linalg.eigh(self.C)
        if compute_dop:
            self.dop = _common.degree_of_polarization(eigenvalues)
        eigenvectors = _common.orient_eigenvectors(
            eigenvectors, eigenvector_to_classify
        )
        report(
            "Eigenvectors and eigenvalues have been computed!",
            verbose=self.verbose,
        )
        report("Wave type classification in progress...", verbose=self.verbose)
        self.classification[key] = _common.classify_eigenvectors(
            svm, eigenvectors[:, :, -(eigenvector_to_classify + 1)]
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
        c_r, and xi (Rayleigh waves). For all other methods, the estimator
        power is written to the file 'estimator.h5' in the current working
        directory. It contains one dataset for each wave type.

        Parameters
        ----------
        estimator_configuration : :obj:`.EstimatorConfiguration`
            Estimator Configuration to be used in the polarization analysis
        plot : :obj:`bool`, default=False
            Plot the estimated wave parameters. Only supported for the method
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
        self.dop = _common.degree_of_polarization(eigenvalues)
        eigenvectors = _common.orient_eigenvectors(eigenvectors, eigenvector)

        # Directly estimate wave parameters from the specified eigenvector
        if estimator_configuration.method == "ML":
            for wave_type in estimator_configuration.wave_types:
                parameters = _common.surface_wave_parameters(
                    wave_type,
                    eigenvectors[:, :, -(eigenvector + 1)],
                    self.classification[str(eigenvector)] == wave_type,
                    self.scaling_velocity,
                )
                for name, value in parameters.items():
                    setattr(self, name, value)
        else:
            self._write_estimator(estimator_configuration, eigenvectors)
        if plot:
            self.plot(estimator_configuration=estimator_configuration)

    def _write_estimator(
        self,
        configuration: EstimatorConfiguration,
        eigenvectors: np.ndarray,
    ) -> None:
        """Write the estimator power of all wave types to the disk."""
        with h5py.File(Path("estimator.h5"), "w") as file:
            for wave_type in configuration.wave_types:
                if configuration.use_ml_classification:
                    indices = (
                        self.classification[str(configuration.eigenvector)]
                        == wave_type
                    )
                else:
                    indices = np.ones(len(self.C), dtype="bool")
                dataset = file.create_dataset(
                    wave_type,
                    shape=(
                        np.count_nonzero(indices),
                        len(configuration.search_grid(wave_type)["phi"]),
                    ),
                    dtype="float64",
                )
                for chunk, power in _common.grid_search(
                    configuration,
                    wave_type,
                    self.C[indices],
                    eigenvectors[indices],
                ):
                    dataset[chunk] = power

    @staticmethod
    def _check_plot(configuration: EstimatorConfiguration) -> None:
        """Check that there is something to plot for the configuration."""
        if configuration.method != "ML":
            msg = (
                "Plotting is only supported for the method 'ML'! The results "
                "of all other methods are written to the file 'estimator.h5'."
            )
            raise ValueError(msg)

    def plot(
        self,
        estimator_configuration: EstimatorConfiguration,
        dop_clip: float = 0,
    ) -> None:
        """Plot the estimated Love and Rayleigh wave parameters.

        Parameters
        ----------
        estimator_configuration : :obj:`.EstimatorConfiguration`
            Estimator configuration that was used in the polarization analysis
        dop_clip : :obj:`float`, default=0
            Wave parameters are only plotted where the degree of polarization
            is at least dop_clip.
        """
        self._check_plot(estimator_configuration)
        panels = {
            "L": (
                ("phi_l", "Propagation azimuth", "Degrees"),
                ("c_l", "Phase velocity", "m/s"),
            ),
            "R": (
                ("phi_r", "Propagation azimuth", "Degrees"),
                ("c_r", "Phase velocity", "m/s"),
                ("xi", "Ellipticity angle", "Degrees"),
            ),
        }
        names = {"L": "Love", "R": "Rayleigh"}
        for wave_type in estimator_configuration.wave_types:
            if wave_type not in panels:
                continue
            if getattr(self, panels[wave_type][0][0]) is None:
                msg = (
                    f"No polarization attributes for {names[wave_type]} waves "
                    "have been computed so far!"
                )
                raise ValueError(msg)
            fig, ax = plt.subplots(
                len(panels[wave_type]) + 2, 1, sharex=True, figsize=(10, 10)
            )
            self._plot_seismograms(ax[0])
            for axis, (attribute, title, label) in zip(
                ax[1:-1], panels[wave_type], strict=True
            ):
                values = np.where(
                    self.dop < dop_clip, np.nan, getattr(self, attribute)
                )
                axis.plot(self.t_windows, values, "k.")
                axis.set_title(title)
                axis.set_ylabel(label)
            ax[-1].plot(self.t_windows, self.dop, "k.")
            ax[-1].set_title("Degree of polarization")
            ax[-1].set_ylabel("DOP")
            _common.label_time_axis(ax[1:], self.timeaxis)
            fig.suptitle(f"{names[wave_type]} wave analysis")
        plt.show()

    def _plot_seismograms(self, ax: Axes) -> None:
        """Plot the input data."""
        _common.plot_traces(
            ax,
            [
                (self.traN, "k:", "traN"),
                (self.traE, "k--", "traE"),
                (self.traZ, "k", "traZ"),
                (self.rotN, "r:", "rotN"),
                (self.rotE, "r--", "rotE"),
                (self.rotZ, "r", "rotZ"),
            ],
            self.timeaxis,
        )


class TimeDomainAnalysis3C(_TimeDomainAnalysis):
    r"""Time domain three-component polarization analysis.

    Single-station three-component polarization analysis in the time domain.
    Polarization analysis is performed in a sliding time window using the
    complex analytic signal [1].

    [1] Vidale, J. E. (1986). *Complex polarization analysis of particle
    motion*, BSSA, 76(5), https://doi.org/10.1785/BSSA0760051393

    .. note:: It is recommended to bandpass filter the data to a narrow
       frequency band before attempting a time-domain polarization analysis in
       order to avoid that dispersion effects  and wave type interference
       affect the polarization.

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
        Window parameters defined as:

        |  window = {'window_length_seconds': :obj:`float`, 'overlap':
           :obj:`float`}
        |  Overlap should be on the interval 0 (no overlap between subsequent
           time windows) and 1 (complete overlap, window is moved by 1 sample
           only).
    verbose : :obj:`bool`, default=True
        Run in verbose mode.
    timeaxis : :obj:`str`, default='utc'
        Specify whether the time axis of plots is shown in UTC (timeaxis='utc')
        or in seconds relative to the first sample (timeaxis='rel').

    Attributes
    ----------
    t_windows : :obj:`list` of :obj:`~obspy.core.utcdatetime.UTCDateTime`
        Window positions of the sliding time window on the time axis (center
        point of the window)
    C : :obj:`~numpy.ndarray` of :obj:`~numpy.complex128`
        Complex covariance matrices at each window position
    time : :obj:`list` of :obj:`~obspy.core.utcdatetime.UTCDateTime`
        Time axis of the input traces
    delta : :obj:`float`
        Sampling interval of the input data in seconds
    window_length_samples : :obj:`int`
        Window length in samples.
    dop : :obj:`numpy.ndarray` of :obj:`float`
        Degree of polarization estimated at each window position.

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
    elli : :obj:`numpy.ndarray` of :obj:`float`
        Ellipticity estimated at each window position
    inc1 : :obj:`numpy.ndarray` of :obj:`float`
        Inclination of the major semi-axis of the polarization ellipse
        estimated at each window position
    inc2 : :obj:`numpy.ndarray` of :obj:`float`
        Inclination of the minor semi-axis of the polarization ellipse
        estimated at each window position
    azi1 : :obj:`numpy.ndarray` of :obj:`float`
        Azimuth of the major semi-axis of the polarization ellipse estimated at
        each window position
    azi2 : :obj:`numpy.ndarray` of :obj:`float`
        Azimuth of the minor semi-axis of the polarization ellipse estimated at
        each window position
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        N: Trace,  # noqa: N803
        E: Trace,  # noqa: N803
        Z: Trace,  # noqa: N803
        window: dict,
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
        self._setup([N, E, Z], window, timeaxis, verbose=verbose)
        self.polarization_analysis()

    def polarization_analysis(self) -> None:
        r"""Perform polarization analysis."""
        report(
            "Computing polarization attributes...",
            verbose=self.verbose,
        )
        eigenvalues, eigenvectors = np.linalg.eigh(self.C)
        self.dop = _common.degree_of_polarization(eigenvalues)
        eigenvectors = _common.orient_eigenvectors(eigenvectors)
        attributes = _common.polarization_ellipse(eigenvectors[:, :, -1])
        for name, value in attributes.items():
            setattr(self, name, value)
        report(
            "Polarization attributes have been computed!",
            verbose=self.verbose,
        )

    def filter(
        self,
        suppress: bool = False,  # noqa: FBT001, FBT002
        smooth_mask: bool = False,  # noqa: FBT001, FBT002
        plot_filtered_attributes: bool = False,  # noqa: FBT001, FBT002
        **kwargs: tuple[float, float] | None,
    ) -> Stream:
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
        suppress : :obj:`bool`, default = False
            If set to True the polarization states that fulfill the filtering
            criterion will be suppressed from the data while preserving any
            underlying signal that is orthogonal to the polarization state.
        smooth_mask : :obj:`bool`, default = False
            If set to True, the filter mask will be additionally smoothed.
        plot_filtered_attributes : :obj:`bool`, default = False
            If set to True, a plot will be generated that shows the
            polarization attributes after filtering

        Returns
        -------
        data_filtered : :obj:`~obspy.core.stream.Stream`
            Filtered data. The order of traces in the stream is Z, N, E.
        """
        if self.window["overlap"] != 1.0:
            msg = (
                "Polarization filtering is only supported if the polarization "
                "attributes have been computed at each sample. To do so, "
                "recompute the polarization attributes by setting the overlap "
                "of adjacent time windows to 1. (window['overlap']=1.)"
            )
            raise ValueError(msg)

        params = {
            name: limits
            for name, limits in kwargs.items()
            if limits is not None
        }
        if not params:
            msg = "No filter values provided!"
            raise ValueError(msg)

        # Compute eigenvectors for projection
        npts = self.N.stats.npts
        eigenvectors = np.zeros((npts, 3, 3), dtype="complex")
        eigenvectors[self._valid] = np.linalg.eigh(self.C)[1]

        # Populate filter mask (will be 1 where signal is kept and 0 everywhere
        # else)
        mask = np.zeros(npts)
        mask[self._valid] = 1
        for name, (lower, upper) in params.items():
            attribute = getattr(self, name)
            keep = attribute >= lower
            # The upper bound of dop and elli is 1, but might be exceeded due
            # to round-off errors
            if not (name in {"dop", "elli"} and upper == 1.0):
                keep &= attribute <= upper
            mask[self._valid] *= keep

        if smooth_mask:
            mask = uniform_filter1d(
                mask, size=self.window_length_samples, axis=0
            )

        indx = mask > 0
        traces = (self.N, self.E, self.Z)
        data_hilbert = np.array([hilbert(trace.data) for trace in traces]).T
        # Only keep data that is orthogonal to (suppress=True) or aligned with
        # (suppress=False) the principal eigenvector
        projected = _common.project(
            data_hilbert[indx],
            eigenvectors[indx],
            slice(0, 2) if suppress else slice(2, 3),
        ).real

        data_filtered = Stream(
            traces=[self.Z.copy(), self.N.copy(), self.E.copy()]
        )
        for trace, component in zip(data_filtered, (2, 0, 1), strict=True):
            # Integer data would truncate the filtered signal
            dtype = np.result_type(trace.data, np.float32)
            if suppress:
                filtered = trace.data.astype(dtype)
                filtered[indx] = projected[:, component]
            else:
                filtered = np.zeros(npts, dtype=dtype)
                filtered[indx] = projected[:, component]
                filtered = mask * filtered
            trace.data = filtered

        if plot_filtered_attributes:
            self.plot(
                show=False, alpha=mask[self._valid], seismograms=data_filtered
            )

        return data_filtered

    def plot(
        self,
        show: bool = True,  # noqa: FBT001, FBT002
        alpha: np.ndarray | None = None,
        seismograms: Stream | None = None,
    ) -> None:
        """Plot polarization analysis.

        Parameters
        ----------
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
        """
        _, ax = plt.subplots(5, 1, sharex=True, figsize=(10, 10))
        self._plot_seismograms(ax[0], seismograms=seismograms)

        mask = 1 if alpha is None else alpha
        ax[1].plot(self.t_windows, mask * self.elli, "k.")
        ax[1].set_ylabel("Ellipticity")
        ax[1].set_title("Ellipticity")
        ax[2].plot(self.t_windows, mask * self.inc1, "k.", label="Major")
        ax[2].plot(self.t_windows, mask * self.inc2, "r.", label="Minor")
        ax[2].set_title("Inclination of major and minor semi-axis")
        ax[2].legend()
        ax[2].set_ylabel("Degrees")
        ax[3].plot(self.t_windows, mask * self.azi1, "k.", label="Major")
        ax[3].plot(self.t_windows, mask * self.azi2, "r.", label="Minor")
        ax[3].legend()
        ax[3].set_ylabel("Degrees")
        ax[3].set_title("Azimuth of major and minor semi-axis")
        ax[4].plot(self.t_windows, mask * self.dop, "k.")
        ax[4].set_title("Degree of polarization")
        ax[4].set_ylabel("DOP")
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
