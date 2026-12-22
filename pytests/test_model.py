# Copyright (C) 2022 The TwistPy Developers
"""Tests of the polarization models and of the wave parameter search grid."""

import numpy as np
import pytest

from twistpy.polarization import (
    EstimatorConfiguration,
    PolarizationModel3C,
    PolarizationModel6C,
)

VP, VS = 1700.0, 1000.0
CRITICAL_ANGLE = np.degrees(np.arcsin(VS / VP))


@pytest.mark.parametrize("theta", [10.0, 30.0, 40.0, 50.0, 60.0, 80.0])
@pytest.mark.parametrize(("wave_type", "velocity"), [("P", VP), ("SV", VS)])
def test_free_surface_is_traction_free(
    wave_type: str, velocity: float, theta: float
) -> None:
    """The rotation at the free surface is given by the vertical motion.

    The shear traction vanishes if dvx/dz = -dvz/dx, such that the rotation
    rate around the y-axis is proportional to the horizontal derivative of the
    vertical velocity. This must also hold for post-critical SV-waves.
    """
    vector = PolarizationModel6C(
        wave_type, theta=theta, phi=0.0, vp=VP, vs=VS
    ).polarization
    slowness = np.sin(np.radians(theta)) / velocity
    np.testing.assert_allclose(vector[4], -slowness * vector[2], atol=1e-12)


def right_handed_rotation(
    translation: np.ndarray, slowness: np.ndarray
) -> np.ndarray:
    """Compute half the curl of a plane wave from the North, East, Up axes."""
    axes = [1, 0, 2]  # East, North, and Up form a right-handed system
    return -np.cross(slowness[axes], translation[axes])[axes] / 2


@pytest.mark.parametrize("wave_type", ["P", "SV", "SH"])
def test_full_space_convention(wave_type: str) -> None:
    """Body waves inside the medium are right-handed with an upwards axis."""
    theta, phi = np.radians(20.0), np.radians(50.0)
    vector = PolarizationModel6C(
        wave_type, theta=20.0, phi=50.0, vp=VP, vs=VS, free_surface=False
    ).polarization
    # An upgoing wave that propagates in the direction phi
    direction = np.array(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ]
    )
    np.testing.assert_allclose(
        vector[3:],
        right_handed_rotation(vector[:3], direction / VS),
        atol=1e-12,
    )
    assert abs(vector[:3] @ direction) / np.linalg.norm(
        vector[:3]
    ) == pytest.approx(float(wave_type == "P"), abs=1e-12)


@pytest.mark.parametrize("wave_type", ["P", "SV", "SH", "L", "R"])
def test_free_surface_convention(wave_type: str) -> None:
    """Waves at the free surface are right-handed with an upwards axis."""
    phi = np.radians(50.0)
    vector = PolarizationModel6C(
        wave_type,
        theta=20.0,
        phi=50.0,
        vp=VP,
        vs=VS,
        vl=900.0,
        vr=800.0,
        xi=-30.0,
    ).polarization
    slowness = {
        "P": np.sin(np.radians(20.0)) / VP,
        "SV": np.sin(np.radians(20.0)) / VS,
        "SH": np.sin(np.radians(20.0)) / VS,
        "L": 1 / 900.0,
        "R": 1 / 800.0,
    }[wave_type]
    north, east = slowness * np.cos(phi), slowness * np.sin(phi)
    # The vertical derivatives follow from the vanishing shear traction
    expected = [
        east * vector[2],
        -north * vector[2],
        (north * vector[1] - east * vector[0]) / 2,
    ]
    np.testing.assert_allclose(vector[3:], expected, atol=1e-12)


@pytest.mark.parametrize("free_surface", [True, False])
def test_sv_models_agree_beyond_critical_angle(*, free_surface: bool) -> None:
    """The translation is the same for 3C and 6C models at all angles."""
    parameters = {
        "wave_type": "SV",
        "theta": np.array([20.0, 35.0, CRITICAL_ANGLE + 1, 50.0, 70.0]),
        "phi": np.full(5, 30.0),
        "vp": np.full(5, VP),
        "vs": np.full(5, VS),
        "free_surface": free_surface,
    }
    model_3c = PolarizationModel3C(**parameters).polarization
    model_6c = PolarizationModel6C(**parameters).polarization
    assert np.isfinite(model_3c).all()
    model_6c = model_6c[:3] / np.linalg.norm(model_6c[:3], axis=0)
    np.testing.assert_allclose(model_3c, model_6c, atol=1e-12)


def test_integer_parameters() -> None:
    """Integer parameters yield the same model as floats."""
    np.testing.assert_allclose(
        PolarizationModel6C(
            "SV", theta=20, phi=30, vp=1700, vs=1000
        ).polarization,
        PolarizationModel6C(
            "SV", theta=20.0, phi=30.0, vp=VP, vs=VS
        ).polarization,
    )


def test_invalid_wave_type() -> None:
    """An unknown wave type is an error instead of exiting Python."""
    with pytest.raises(ValueError, match="Invalid wave type"):
        PolarizationModel6C("X")


@pytest.mark.parametrize(
    ("vp_to_vs", "number"),
    [
        ((1.7, 2.2, 0.1), 6),
        ((1.7, 2.4, 0.1), 8),
        ((1.7, 2.1, 0.2), 3),
        ((1.5, 2.5, 0.1), 11),
        # Does not overshoot the maximum
        ((1.7, 2.1, 5), 1),
    ],
)
def test_search_grid_size(
    vp_to_vs: tuple[float, float, float], number: int
) -> None:
    """The size of the grid agrees with the number of steering vectors."""
    configuration = EstimatorConfiguration(
        wave_types=["P"],
        method="DOT",
        use_ml_classification=False,
        vp=(1000, 1200, 100),
        vp_to_vs=vp_to_vs,
        phi=(0, 90, 45),
        theta=(0, 40, 20),
    )
    vectors = configuration.compute_steering_vectors("P")
    assert configuration.vp_to_vs_n == number
    assert vectors.shape == (6, 3 * number * 3 * 3)
    assert configuration.search_grid("P")["vp_to_vs"].max() <= vp_to_vs[1]


def test_default_search_grid_size() -> None:
    """The size of the default S-wave velocity grid is correct."""
    configuration = EstimatorConfiguration(
        wave_types=["SH"],
        method="DOT",
        use_ml_classification=False,
        phi=(0, 360, 60),
        theta=(0, 90, 30),
    )
    assert configuration.compute_steering_vectors("SH").shape == (
        6,
        configuration.vs_n * configuration.phi_n * configuration.theta_n,
    )


def test_method_ml_enables_classification() -> None:
    """The method 'ML' requires a model, whatever the flag says."""
    with pytest.raises(ValueError, match="SupportVectorMachine"):
        EstimatorConfiguration(method="ML", use_ml_classification=False)
