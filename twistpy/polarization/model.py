# Copyright (C) 2022 The TwistPy Developers
"""Pure-state polarization models."""

import numpy as np

WAVE_TYPES = ("P", "SV", "SH", "L", "R")


def _reflect_p(
    theta: np.ndarray, vp: np.ndarray, vs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reflect a P-wave at the free surface.

    Parameters
    ----------
    theta : :obj:`numpy.ndarray`
        Inclination angle of the incident wave (radians)
    vp : :obj:`numpy.ndarray`
        P-wave velocity
    vs : :obj:`numpy.ndarray`
        S-wave velocity

    Returns
    -------
    theta_s : :obj:`numpy.ndarray`
        Angle of the reflected S-wave (radians)
    alpha_pp : :obj:`numpy.ndarray`
        Amplitude of the reflected P-wave
    alpha_ps : :obj:`numpy.ndarray`
        Amplitude of the reflected S-wave
    """
    kappa = vp / vs
    theta_s = np.arcsin(np.sin(theta) / kappa)
    sines = np.sin(2 * theta) * np.sin(2 * theta_s)
    cosines = kappa**2 * np.cos(2 * theta_s) ** 2
    alpha_pp = (sines - cosines) / (sines + cosines)
    alpha_ps = (2 * kappa * np.sin(2 * theta) * np.cos(2 * theta_s)) / (
        sines + cosines
    )
    return theta_s, alpha_pp, alpha_ps


def _reflect_sv(
    theta: np.ndarray, vp: np.ndarray, vs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reflect an SV-wave at the free surface.

    Parameters
    ----------
    theta : :obj:`numpy.ndarray`
        Inclination angle of the incident wave (radians)
    vp : :obj:`numpy.ndarray`
        P-wave velocity
    vs : :obj:`numpy.ndarray`
        S-wave velocity

    Returns
    -------
    theta_p : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Angle of the reflected P-wave (radians), which is complex above the
        critical angle
    alpha_sp : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Amplitude of the reflected P-wave
    alpha_ss : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        Amplitude of the reflected S-wave
    """
    kappa = vp / vs
    theta_crit = np.arcsin(1 / kappa)
    theta_p = np.zeros_like(theta, dtype="complex")
    alpha_sp = np.zeros_like(theta, dtype="complex")
    alpha_ss = np.zeros_like(theta, dtype="complex")

    # Special case, critical angle
    index = theta == theta_crit
    theta_p[index] = np.pi / 2.0
    alpha_sp[index] = (4.0 * (kappa[index] ** 2 - 1)) / (
        kappa[index] * (2 - kappa[index] ** 2)
    )
    alpha_ss[index] = -1

    # Above critical angle (complex polarization)
    index = theta > theta_crit
    angle, ratio = theta[index], kappa[index]
    theta_p[index] = np.emath.arcsin(np.sin(angle) * ratio)
    real = np.cos(2 * angle) ** 2
    imag = (
        2
        * np.sqrt(np.sin(angle) ** 2 - ratio**-2)
        * np.sin(2 * angle)
        * np.sin(angle)
    )
    # The reflection is total, i.e. the amplitude of alpha_ss is 1
    alpha_ss[index] = (imag**2 - real**2 + 2j * real * imag) / (
        real**2 + imag**2
    )
    alpha_sp[index] = (
        2
        / ratio
        * np.sin(2 * angle)
        * np.cos(2 * angle)
        * (real - 1j * imag)
        / (real**2 + imag**2)
    )

    # Below critical angle
    index = theta < theta_crit
    angle, ratio = theta[index], kappa[index]
    angle_p = np.arcsin(np.sin(angle) * ratio)
    theta_p[index] = angle_p
    sines = np.sin(2 * angle) * np.sin(2 * angle_p)
    cosines = ratio**2 * np.cos(2 * angle) ** 2
    alpha_ss[index] = (sines - cosines) / (sines + cosines)
    alpha_sp[index] = -(ratio * np.sin(4 * angle)) / (sines + cosines)
    return theta_p, alpha_sp, alpha_ss


class _PolarizationModel:
    """Base class of the polarization models."""

    def __init__(
        self,
        wave_type: str,
        *,
        free_surface: bool,
        **parameters: np.ndarray | None,
    ) -> None:
        if wave_type not in WAVE_TYPES:
            msg = f"Invalid wave type '{wave_type}' specified!"
            raise ValueError(msg)
        self.free_surface, self.wave_type = free_surface, wave_type
        for name, value in parameters.items():
            setattr(self, name, value)

    def _get(self, *names: str) -> list[np.ndarray]:
        """Get wave parameters as arrays that share the same shape.

        Angles are converted to radians.
        """
        values = []
        for name in names:
            value = getattr(self, name)
            if value is None:
                msg = (
                    f"The parameter '{name}' is required to model "
                    f"'{self.wave_type}'-waves!"
                )
                raise ValueError(msg)
            value = np.atleast_1d(np.asarray(value, dtype="float"))
            if name in {"theta", "phi", "xi"}:
                value = np.radians(value)
            values.append(value)
        return [array.copy() for array in np.broadcast_arrays(*values)]

    def _get_sv(self) -> list[np.ndarray]:
        """Get the parameters of an SV-wave at the free surface."""
        theta, phi, vp, vs = self._get("theta", "phi", "vp", "vs")
        theta[theta == np.pi / 4] = np.nan
        return [theta, phi, vp, vs]

    def _translation(self) -> list[np.ndarray]:
        """Compute the translational components."""
        if self.wave_type == "P":
            return self._translation_p()
        if self.wave_type == "SV":
            return self._translation_sv()
        if self.wave_type == "R":
            phi, xi = self._get("phi", "xi")
            return [
                -1j * np.sin(xi) * np.cos(phi),
                -1j * np.sin(xi) * np.sin(phi),
                -np.cos(xi),
            ]
        # SH- and Love-waves
        (phi,) = self._get("phi")
        return [np.sin(phi), -np.cos(phi), np.zeros_like(phi)]

    def _translation_p(self) -> list[np.ndarray]:
        """Compute the translational components of P-waves."""
        theta, phi = self._get("theta", "phi")
        horizontal, vertical = np.sin(theta), np.cos(theta)
        if self.free_surface:
            theta, phi, vp, vs = self._get("theta", "phi", "vp", "vs")
            theta_s, alpha_pp, alpha_ps = _reflect_p(theta, vp, vs)
            horizontal = (1 + alpha_pp) * np.sin(theta) + alpha_ps * np.cos(
                theta_s
            )
            vertical = (1 - alpha_pp) * np.cos(theta) + alpha_ps * np.sin(
                theta_s
            )
        return [
            -horizontal * np.cos(phi),
            -horizontal * np.sin(phi),
            -vertical,
        ]

    def _translation_sv(self) -> list[np.ndarray]:
        """Compute the translational components of SV-waves."""
        theta, phi = self._get("theta", "phi")
        horizontal, vertical = np.cos(theta), np.sin(theta)
        if self.free_surface:
            theta, phi, vp, vs = self._get_sv()
            theta_p, alpha_sp, alpha_ss = _reflect_sv(theta, vp, vs)
            horizontal = (1 - alpha_ss) * np.cos(theta) - alpha_sp * np.sin(
                theta_p
            )
            vertical = (1 + alpha_ss) * np.sin(theta) - alpha_sp * np.cos(
                theta_p
            )
        return [horizontal * np.cos(phi), horizontal * np.sin(phi), -vertical]


def _normalize(components: list[np.ndarray]) -> np.ndarray:
    """Stack the components of polarization vectors and normalize them."""
    polarization = (
        np.asarray(np.broadcast_arrays(*components))
        .astype("complex")
        .squeeze()
    )
    return polarization / np.linalg.norm(polarization, axis=0)


class PolarizationModel6C(_PolarizationModel):
    r"""Six-component pure-state polarization model.

    This class computes the six-component pure-state polarization vectors for
    the specified wave-type and wave-parameters, according to Equations 40 in
    Sollberger et al. (2018) [1], corrected in [2]. Polarization models can
    either be computed for recordings at the free surface or inside the medium.
    If the wave parameters are provided as an array, polarization vectors are
    generated for each entry.

    |  [1] https://doi.org/10.1093/gji/ggx542
    |  [2] https://doi.org/10.1093/gji/ggy205

    The components are ordered as (traN, traE, traZ, rotN, rotE, rotZ), with
    the vertical axis pointing upwards and right-handed rotations, see
    :ref:`conventions`. The signs of traZ, rotN, and rotE are therefore
    opposite to the ones in the references.

    Parameters
    ----------
    wave_type : :obj:`str`
        Wave type for which the polarization model is computed. The following
        options are available:

        |  'P':     P-wave
        |  'SV':    SV-wave
        |  'SH':    SH-wave
        |  'L':     Love-wave
        |  'R':     Rayleigh-wave
    vp : :obj:`numpy.ndarray`
        P-wave velocity (m/s) at the receiver location
    vs : :obj:`numpy.ndarray`
        S-wave velocity (m/s) at the receiver location
    vl : :obj:`numpy.ndarray`
        Love-wave velocity (m/s) at the receiver location
    vr : :obj:`numpy.ndarray`
        Rayleigh-wave velocity (m/s) at the receiver location
    theta : :obj:`numpy.ndarray`
        Inclination angle (degree) from the vertical axis, only for body waves
    phi : :obj:`numpy.ndarray`
        Propagation azimuth (degree), clockwise from North. This is the
        direction into which the wave propagates, i.e. the opposite of the
        back-azimuth.
    xi : :obj:`numpy.ndarray`
        Ellipticity angle (degree), for Rayleigh waves. The particle motion is
        retrograde for negative and prograde for positive angles.
    scaling_velocity : :obj:`float`
        Scaling velocity (m/s) applied to the translational components
        to convert translations to dimensionless units, Default: 1 (m/s)
    free_surface : :obj:`bool`
        True (default): the wave is recorded at the free surface, False: the
        wave is recorded inside the medium
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        wave_type: str,
        scaling_velocity: float = 1,
        free_surface: bool = True,  # noqa: FBT001, FBT002
        vp: np.ndarray | None = None,
        vs: np.ndarray | None = None,
        vl: np.ndarray | None = None,
        vr: np.ndarray | None = None,
        theta: np.ndarray | None = None,
        phi: np.ndarray | None = None,
        xi: np.ndarray | None = None,
    ) -> None:
        super().__init__(
            wave_type,
            free_surface=free_surface,
            vp=vp,
            vs=vs,
            vl=vl,
            vr=vr,
            theta=theta,
            phi=phi,
            xi=xi,
        )
        self.scaling_velocity = scaling_velocity
        self.polarization = self.polarization_vector

    @property
    def polarization_vector(self) -> np.ndarray:
        """Pure state six-component polarization vector."""
        translation = [
            component / self.scaling_velocity
            for component in self._translation()
        ]
        return _normalize(translation + self._rotation())

    def _rotation(self) -> list[np.ndarray]:
        """Compute the rotational components."""
        if self.wave_type == "SH":
            return self._rotation_sh()
        if self.wave_type == "L":
            (vl,) = self._get("vl")
            zeros = np.zeros_like(vl)
            return [zeros, zeros, -1 / (2 * vl)]

        # For all other wave types, the rotation axis is horizontal
        if self.wave_type == "R":
            phi, xi, vr = self._get("phi", "xi", "vr")
            amplitude = np.cos(xi) / vr
        elif not self.free_surface:
            if self.wave_type == "P":
                (phi,) = self._get("phi")
                amplitude = np.zeros_like(phi)
            else:
                phi, vs = self._get("phi", "vs")
                amplitude = 1 / (2 * vs)
        elif self.wave_type == "P":
            theta, phi, vp, vs = self._get("theta", "phi", "vp", "vs")
            amplitude = _reflect_p(theta, vp, vs)[2] / (2 * vs)
        else:
            theta, phi, vp, vs = self._get_sv()
            amplitude = (1 + _reflect_sv(theta, vp, vs)[2]) / (2 * vs)
        return [
            -amplitude * np.sin(phi),
            amplitude * np.cos(phi),
            np.zeros_like(phi),
        ]

    def _rotation_sh(self) -> list[np.ndarray]:
        """Compute the rotational components of SH-waves."""
        theta, phi, vs = self._get("theta", "phi", "vs")
        if self.free_surface:
            zeros = np.zeros_like(phi)
            return [zeros, zeros, -np.sin(theta) / (2 * vs)]
        return [
            np.cos(theta) * np.cos(phi) / (2 * vs),
            np.cos(theta) * np.sin(phi) / (2 * vs),
            -np.sin(theta) / (2 * vs),
        ]


class PolarizationModel3C(_PolarizationModel):
    r"""Three-component pure-state polarization model.

    This class computes the three-component pure-state polarization vectors for
    the specified wave-type and wave-parameters. Polarization models can either
    be computed for recordings at the free surface or inside the medium. If the
    wave parameters are provided as an array, polarization vectors are
    generated for each entry. The components are ordered as (N, E, Z), with the
    vertical axis pointing upwards, see :ref:`conventions`.

    Parameters
    ----------
    wave_type : :obj:`str`
        Wave type for which the polarization model is computed. The following
        options are available:

        |  'P':     P-wave
        |  'SV':    SV-wave
        |  'SH':    SH-wave
        |  'L':     Love-wave
        |  'R':     Rayleigh-wave
    vp : :obj:`numpy.ndarray`
        P-wave velocity (m/s) at the receiver location (only relevant for
        free-surface models)
    vs : :obj:`numpy.ndarray`
        S-wave velocity (m/s) at the receiver location (only relevant for
        free-surface models)
    theta : :obj:`numpy.ndarray`
        Inclination angle (degree) from the vertical axis, only for body waves
    phi : :obj:`numpy.ndarray`
        Propagation azimuth (degree), clockwise from North. This is the
        direction into which the wave propagates, i.e. the opposite of the
        back-azimuth.
    xi : :obj:`numpy.ndarray`
        Ellipticity angle (degree), for Rayleigh waves. The particle motion is
        retrograde for negative and prograde for positive angles.
    free_surface : :obj:`bool`
        True (default): the wave is recorded at the free surface, False: the
        wave is recorded inside the medium
    """

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        wave_type: str,
        scaling_velocity: float = 1,  # noqa: ARG002
        free_surface: bool = True,  # noqa: FBT001, FBT002
        vp: np.ndarray | None = None,
        vs: np.ndarray | None = None,
        vl: np.ndarray | None = None,  # noqa: ARG002
        vr: np.ndarray | None = None,  # noqa: ARG002
        theta: np.ndarray | None = None,
        phi: np.ndarray | None = None,
        xi: np.ndarray | None = None,
    ) -> None:
        super().__init__(
            wave_type,
            free_surface=free_surface,
            vp=vp,
            vs=vs,
            theta=theta,
            phi=phi,
            xi=xi,
        )
        self.polarization = self.polarization_vector

    @property
    def polarization_vector(self) -> np.ndarray:
        """Pure state three-component polarization vector."""
        return _normalize(self._translation())
