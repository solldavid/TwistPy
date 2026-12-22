# Copyright (C) 2022 The TwistPy Developers
"""Configuration of the wave parameter estimation."""

from typing import TYPE_CHECKING

import numpy as np

from twistpy._grid import grid_axis
from twistpy.polarization.model import PolarizationModel6C

if TYPE_CHECKING:
    from collections.abc import Sequence

    from twistpy.polarization.machinelearning import SupportVectorMachine

METHODS = ("ML", "MUSIC", "MVDR", "BARTLETT", "DOT")

# Wave parameters that span the search space of each wave type
SEARCH_SPACE = {
    "P": ("vp", "vp_to_vs", "theta", "phi"),
    "SV": ("vp", "vp_to_vs", "theta", "phi"),
    "SH": ("vs", "theta", "phi"),
    "L": ("vl", "phi"),
    "R": ("vr", "phi", "xi"),
}


class EstimatorConfiguration:
    r"""Configure the type of estimator used for 6C polarization analysis.

    Parameters
    ----------
    wave_types : :obj:`list` of :obj:`str`, default = ['R', 'L', 'P', 'SV',
    'SH']
        List of wave types for which wave parameters are estimated.
    method : :obj:`str`, default='ML'
        Method that is used for the estimation of wave parameters and
        polarization attributes.

        .. hint:: 'ML': Machine Learning: Initially classify the wave types
            using a machine learning model. Wave parameters are then directly
            estimated from the specified eigenvector. This is the most
            efficient way to estimate wave parameters with 6C polarization
            analysis

            'MUSIC': Wave parameters are estimated using multiple signal
            classification. This is a grid search approach and can be
            computationally expensive to compute. Enables the estimation of
            wave parameters for multiple overlapping signals.

            'MVDR': Wave parameters are estimated using the minimum variance
            distortionless response or Capon method (grid search approach).

            'BARTLETT': Wave parameters are estimated using the Bartlett method
            (grid search approach).

            'DOT': Minimize great-circle distance / dot  product (corresponding
            to the angle between the model polarization vector and the
            polarization direction in the data) on the 5-sphere between the
            measured and tested polarization vector
    free_surface : :obj:`bool`, default=True
        Specify whether free-surface polarization models should be used
    scaling_velocity : :obj:`float`, default = 1.
        Scaling velocity applied to the translational components in m/s
    use_ml_classification : :obj:`bool`, default = True
        For grid-search approaches: Specify whether an initial step of wave
        classification is performed using a machine learning model. Wave
        parameters are then only estimated in windows where the wave type of
        interest is detected. Results in a speed-up.
    svm : :obj:`~twistpy.machinelearning.SupportVectorMachine`, optional
        Pre-trained support vector machine for wave type classification. Needs
        to be provided if method='ML' or use_ml_classification = True.
    eigenvector : :obj:`int`, default=0
        Integer value identifying the eigenvector that will be used for wave
        parameter estimation. The eigenvectors are sorted in descending order
        of their corresponding eigenvalue

        |  If 0: first eigenvector, corresponding to the dominant signal in
                the time window (associated with the largest eigenvalue).
    music_signal_space_dimension : :obj:`int`, default=1
        Specify the number of overlapping waves for which wave parameters will
        be estimated using the MUSIC algorithm.
    vp : :obj:`tuple` (vp_min, vp_max, increment)
        Define the search space for the P-wave velocity in m/s for grid-search
        methods.
    vp_to_vs : :obj:`tuple` (vp_to_vs_min, vp_to_vs_max, increment)
        Define the search space for the P-wave to S-wave velocity ratio.
    vl : :obj:`tuple` (vl_min, vl_max, increment)
        Define the search space for the Love wave velocity in m/s.
    vr : :obj:`tuple` (vr_min, vr_max, increment)
        Define the search space for the Rayleigh wave velocity in m/s.
    vs : :obj:`tuple` (vr_min, vr_max, increment)
        Define the search space for the S wave velocity in m/s. Only relevant
        for SH waves for P-, and SV-waves, the S-wave velocity is computed over
        the vp-/vs-ratio
    phi : :obj:`tuple` (phi_min, phi_max, increment)
        Define the search space for the propagation azimuth in degrees,
        clockwise from North.
    theta : :obj:`tuple` (theta_min, theta_max, increment)
        Define the search space for the inclination angle in degrees.
    xi : :obj:`tuple` (xi_min, xi_max, increment)
        Define the search space for the Rayleigh wave ellipticity angle in
        degrees.
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        wave_types: Sequence[str] = ("R", "L", "P", "SV", "SH"),
        method: str = "ML",
        free_surface: bool = True,  # noqa: FBT001, FBT002
        scaling_velocity: float = 1.0,
        use_ml_classification: bool = True,  # noqa: FBT001, FBT002
        svm: SupportVectorMachine | None = None,
        eigenvector: int = 0,
        music_signal_space_dimension: int = 1,
        vp: tuple[float, float, float] = (100.0, 2000.0, 100.0),
        vp_to_vs: tuple[float, float, float] = (1.7, 2.2, 0.1),
        vs: tuple[float, float, float] = (50.0, 1000.0, 100.0),
        vl: tuple[float, float, float] = (100, 2000, 100),
        vr: tuple[float, float, float] = (100, 2000, 100),
        phi: tuple[float, float, float] = (0, 360, 1),
        theta: tuple[float, float, float] = (0, 90, 1),
        xi: tuple[float, float, float] = (-90, 90, 1),
    ) -> None:
        wave_types = (
            [wave_types] if isinstance(wave_types, str) else list(wave_types)
        )
        # Initial sanity checks
        if method not in METHODS:
            msg = (
                f"Invalid option '{method}' selected for method! Must be one "
                f"of {list(METHODS)}!"
            )
            raise ValueError(msg)
        for wave_type in wave_types:
            if wave_type not in SEARCH_SPACE:
                msg = (
                    f"Invalid wave type specified: {wave_type}! Must be one "
                    f"of {list(SEARCH_SPACE)}"
                )
                raise ValueError(msg)
        # The method 'ML' relies on the wave type classification
        use_ml_classification = use_ml_classification or method == "ML"
        if use_ml_classification:
            self._check_model(svm, wave_types)
        self.wave_types = wave_types
        self.method = method
        self.use_ml_classification = use_ml_classification
        self.vs = vs
        self.vp = vp
        self.vp_to_vs = vp_to_vs
        self.vl = vl
        self.vr = vr
        self.phi = phi
        self.theta = theta
        self.xi = xi
        self.free_surface = free_surface
        self.svm = svm
        self.eigenvector = eigenvector
        self.music_signal_space_dimension = music_signal_space_dimension
        self.scaling_velocity = scaling_velocity
        self.vp_n = len(grid_axis(vp))
        self.vs_n = len(grid_axis(vs))
        self.vp_to_vs_n = len(grid_axis(vp_to_vs))
        self.vl_n = len(grid_axis(vl))
        self.vr_n = len(grid_axis(vr))
        self.phi_n = len(grid_axis(phi))
        self.theta_n = len(grid_axis(theta))
        self.xi_n = len(grid_axis(xi))

    @staticmethod
    def _check_model(
        svm: SupportVectorMachine | None, wave_types: list[str]
    ) -> None:
        """Check that the machine learning model knows all wave types."""
        if svm is None:
            msg = (
                "A SupportVectorMachine object needs to be provided for "
                "machine-learning based wave type classification!"
            )
            raise ValueError(msg)
        classes = svm.load_model().classes_
        for wave_type in wave_types:
            if wave_type not in classes:
                msg = (
                    "The provided SupportVectorMachine model was not trained "
                    f"for wave_type '{wave_type}'. Please use a different "
                    "SupportVectorMachine that was trained for this "
                    "particular wave type."
                )
                raise ValueError(msg)

    def search_grid(self, wave_type: str) -> dict[str, np.ndarray]:
        """Get the wave parameters of all models in the search space.

        Parameters
        ----------
        wave_type : :obj:`str`
            Wave type for which to get the search space

        Returns
        -------
        grid : :obj:`dict` of :obj:`numpy.ndarray`
            Values of each wave parameter as arrays of shape (N,), with N being
            the search-space dimension. The order of the models is the same as
            for the steering vectors.
        """
        names = SEARCH_SPACE[wave_type]
        axes = [grid_axis(getattr(self, name)) for name in names]
        grids = np.meshgrid(*axes, indexing="ij")
        return {
            name: grid.ravel() for name, grid in zip(names, grids, strict=True)
        }

    def compute_steering_vectors(self, wave_type: str) -> np.ndarray:
        """Compute the steering vectors of a wave type for grid searches.

        Parameters
        ----------
        wave_type : :obj:`str`
            Wave type for which steering vectors should be computed.

        Returns
        -------
        steering_vectors : :obj:`ndarray` (6, N)
            6-C steering vectors. N is the search-space dimension.
        """
        parameters = self.search_grid(wave_type)
        if "vp_to_vs" in parameters:
            parameters["vs"] = parameters["vp"] / parameters.pop("vp_to_vs")
        return PolarizationModel6C(
            wave_type=wave_type,
            scaling_velocity=self.scaling_velocity,
            free_surface=self.free_surface,
            **parameters,
        ).polarization
