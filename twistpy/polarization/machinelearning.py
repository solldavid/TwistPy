# Copyright (C) 2022 The TwistPy Developers
"""Wave type classification with support vector machines."""

import os
import pickle
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from twistpy._log import report
from twistpy.polarization._common import FEATURES, orient_eigenvectors
from twistpy.polarization.model import PolarizationModel6C

if TYPE_CHECKING:
    from collections.abc import Sequence

WAVE_TYPES = ("R", "L", "P", "SV", "SH", "Noise")

# Increase this number if the training data changes, such that models that were
# trained with an older version of TwistPy are not used anymore
MODEL_VERSION = 1


def _model_directory() -> Path:
    """Get the directory of the trained models."""
    directory = os.environ.get("TWISTPY_MODEL_DIRECTORY")
    if directory:
        return Path(directory).expanduser()
    return Path.home() / ".twistpy" / "models"


class SupportVectorMachine:
    """Support vector machine for six-component wave type classification.

    Used to train and classify wave types via 6-C polarization analysis. This
    class merely exists for convenience. The core functionality of this class
    inherits from :obj:`sklearn.svm.SVC`.

    Trained models are saved in the folder ``.twistpy/models`` in your home
    directory. To use a different folder, set the environment variable
    ``TWISTPY_MODEL_DIRECTORY``.

    .. warning:: Models are loaded with :mod:`pickle`, which can execute
        arbitrary code. Only use models from sources that you trust.

    Parameters
    ----------
    name : :obj:`str`
        Name of the support vector machine, which is also used as the name of
        the file
    """

    def __init__(self, name: str) -> None:
        self.name: str = name
        self.C: float | None = None
        self.kernel: str | None = None
        self.free_surface: bool | None = None
        self.N: int | None = None
        self.vp: tuple[float, float] | None = None
        self.vp_to_vs: tuple[float, float] | None = None
        self.vl: tuple[float, float] | None = None
        self.vr: tuple[float, float] | None = None
        self.phi: tuple[float, float] | None = None
        self.theta: tuple[float, float] | None = None
        self.xi: tuple[float, float] | None = None
        self.plot_confusion_matrix: bool | None = None
        self.scaling_velocity: float | None = None
        if not self.name:
            msg = "Please specify a name for this SupportVectorMachine!"
            raise ValueError(msg)

    @property
    def _file(self) -> Path:
        """File that contains the trained model."""
        return _model_directory() / f"{self.name}.pkl"

    def train(  # noqa: PLR0913, PLR0917
        self,
        wave_types: Sequence[str] = WAVE_TYPES,
        N: int = 5000,  # noqa: N803
        scaling_velocity: float = 1.0,
        vp: tuple[float, float] = (50.0, 2000.0),
        vp_to_vs: tuple[float, float] = (1.7, 2.4),
        vl: tuple[float, float] = (50, 2000),
        vr: tuple[float, float] = (50, 2000),
        phi: tuple[float, float] = (0, 360),
        theta: tuple[float, float] = (0, 90),
        xi: tuple[float, float] = (-90, 90),
        free_surface: bool = True,  # noqa: FBT001, FBT002
        C: float = 10.0,  # noqa: N803
        kernel: str = "rbf",
        gamma: str | float = "scale",
        plot_confusion_matrix: bool = True,  # noqa: FBT001, FBT002
    ) -> None:
        """Train the model with random polarization models.

        The trained model is saved. If there is already a saved model with the
        same name and the same settings, it is used instead of training a new
        one. If the settings are different, it is trained again and replaced.

        Parameters
        ----------
        wave_types : :obj:`list` of :obj:`str`, default=['R', 'L', 'P', 'SV',
        'SH', 'Noise']
            List of wave-types that are used for training.

            |  'P':     P-wave
            |  'SV':    SV-wave
            |  'SH':    SH-wave
            |  'L':     Love-wave
            |  'R':     Rayleigh-wave
        N : :obj:`int`, default=5000
            Number of randomly generated polarization models for each wave
            type. Thereof, 80% are used for training and the remaining 20% are
            used for testing to evaluate the performance of the classifier.
        scaling_velocity : :obj:`float`, default=1.
            Scaling velocity (in m/s) that was applied to the translational
            components of the real data.
        vp : :obj:`tuple`
            P-wave velocity range (in m/s) from which the random
            parametrization of the training set of polarization vectors is
            drawn as (vp_min, vp_max).
        vp_to_vs : :obj:`tuple`
            Range of P-to-S wave velocity ratios from which the random
            parametrization of the training set of polarization vectors is
            drawn (vp_to_vs_min, vp_to_vs_max).
        vl : :obj:`tuple`
            Range of Love wave velocities in m/s.
        vr : :obj:`tuple`
            Range of Rayleigh wave velocities in m/s.
        phi : :obj:`tuple`
            Azimuth angle range in degrees.
        theta : :obj:`tuple`
            Inclination angle range in degrees.
        xi : :obj:`tuple`
            Rayleigh wave ellipticity angle range in degrees.
        free_surface : :obj:`bool`, default=True
            Specifies whether free-surface polarization models apply
        C : :obj:`float`, default=10.0
            Regularization parameter for the support vector machine. See
            :obj:`sklearn.svm.SVC`.
        kernel : :obj:`str` or *callable*, default='rbf'
            Kernel type used for the support vector machine. Defaults to a
            radial basis function kernel. See :obj:`sklearn.svm.SVC`.
        gamma : :obj:`str` or float, default='scale'
            Kernel coefficient for the radial basis function kernel. See
            :obj:`sklearn.svm.SVC`.
        plot_confusion_matrix : :obj:`bool`, default=True
            Specify whether a confusion matrix will be plotted after training
        """
        # Initial sanity checks
        for wave_type in wave_types:
            if wave_type not in WAVE_TYPES:
                msg = (
                    f"Invalid wave type specified: {wave_type}! Must be in "
                    f"{list(WAVE_TYPES)}"
                )
                raise ValueError(msg)
        # Set class attributes
        self.C, self.kernel, self.free_surface = C, kernel, free_surface
        self.N, self.scaling_velocity = N, scaling_velocity
        self.vp, self.vp_to_vs, self.vl, self.vr = vp, vp_to_vs, vl, vr
        self.phi, self.theta, self.xi = phi, theta, xi
        self.plot_confusion_matrix = plot_confusion_matrix

        settings = {
            "version": MODEL_VERSION,
            # Models cannot be exchanged between versions of scikit-learn
            "sklearn": sklearn.__version__,
            "wave_types": tuple(wave_types),
            "N": N,
            "scaling_velocity": scaling_velocity,
            "vp": tuple(vp),
            "vp_to_vs": tuple(vp_to_vs),
            "vl": tuple(vl),
            "vr": tuple(vr),
            "phi": tuple(phi),
            "theta": tuple(theta),
            "xi": tuple(xi),
            "free_surface": free_surface,
            "C": C,
            "kernel": kernel,
            "gamma": gamma,
        }
        if self._file.exists():
            if self._saved_settings() == settings:
                report(
                    "A model with the same name and settings has already been "
                    f"trained and is used: '{self._file}'. Delete this file "
                    "if you want to train the model again."
                )
                return
            report(
                f"The saved model '{self._file}' was trained with different "
                "settings or versions and is replaced!"
            )

        report("Generating random polarization models for training! \n")
        features, labels = self._training_data(wave_types)

        report("Training Support Vector Machine!")
        x_train, x_test, y_train, y_test = train_test_split(
            features, labels, test_size=0.2
        )
        model = SVC(kernel=kernel, C=C, gamma=gamma)
        model.fit(x_train, y_train)
        self._save(settings, model)

        report(
            "Training successfully completed. Model score on independent test "
            f"data is '{model.score(x_test, y_test)}'!"
        )
        report(f"Model has been saved as '{self._file}'!")

        if plot_confusion_matrix:
            ConfusionMatrixDisplay.from_predictions(
                y_test,
                model.predict(x_test),
                labels=model.classes_,
                cmap="binary",
                normalize="true",
            )
            plt.show()

    def _save(self, settings: dict, model: SVC) -> None:
        """Save the settings, followed by the trained model."""
        directory = self._file.parent
        directory.mkdir(parents=True, exist_ok=True)
        # Other processes never see an incomplete file
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as file:
            temporary = Path(file.name)
            try:
                pickle.dump(settings, file)
                pickle.dump(model, file)
            except BaseException:
                file.close()
                temporary.unlink()
                raise
        temporary.replace(self._file)

    def _saved_settings(self) -> dict | None:
        """Get the settings of the saved model, or None if it is unusable."""
        try:
            with self._file.open("rb") as file:
                settings = pickle.load(file)  # noqa: S301
        except pickle.UnpicklingError, EOFError, ImportError, AttributeError:
            return None
        return settings if isinstance(settings, dict) else None

    def _training_data(
        self, wave_types: Sequence[str]
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Draw random polarization models from a uniform distribution."""
        rng = np.random.default_rng()
        parameters = {
            name: rng.uniform(*getattr(self, name), self.N)
            for name in ("phi", "theta", "xi", "vr", "vl", "vp")
        }
        parameters["vs"] = parameters["vp"] / rng.uniform(
            *self.vp_to_vs, self.N
        )
        vectors = []
        for wave_type in wave_types:
            if wave_type == "Noise":
                noise = rng.normal(size=(self.N, 6, 2)) @ [1, 1j]
                polarization = noise / np.linalg.norm(
                    noise, axis=1, keepdims=True
                )
            else:
                polarization = PolarizationModel6C(
                    wave_type=wave_type,
                    scaling_velocity=self.scaling_velocity,
                    free_surface=self.free_surface,
                    **parameters,
                ).polarization.T
            # The phase of the polarization vectors needs to be normalized in
            # the same way as for the eigenvectors that are classified
            polarization = orient_eigenvectors(polarization[:, :, np.newaxis])[
                :, :, 0
            ]
            # Direction of polarization can either be positive or negative
            vectors.append(rng.choice([-1, 1], (self.N, 1)) * polarization)
        vectors = np.concatenate(vectors)
        features = pd.DataFrame(
            np.concatenate((vectors.real, vectors.imag), axis=1),
            columns=list(FEATURES),
        ).dropna()
        labels = pd.Series(np.repeat(list(wave_types), self.N))
        return features, labels[features.index]

    def load_model(self) -> SVC:
        """
        Load a previously trained support vector machine from disk.

        Returns
        -------
        model : :obj:`~sklearn.svm.SVC`
            Scikit-learn SVC object.
        """
        if not self._file.exists():
            msg = f"The model '{self.name}' has not been trained yet"
            raise FileNotFoundError(msg)
        with self._file.open("rb") as file:
            pickle.load(file)  # noqa: S301
            return pickle.load(file)  # noqa: S301
