# Copyright (C) 2022 The TwistPy Developers
"""Tests of the storage of trained models."""

import pickle
from pathlib import Path

import pytest
from sklearn.svm import SVC

from twistpy.polarization import SupportVectorMachine, machinelearning


@pytest.fixture
def directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use a separate folder for each test, which does not exist yet."""
    path = tmp_path / "user" / "models"
    monkeypatch.setenv("TWISTPY_MODEL_DIRECTORY", str(path))
    return path


def train(**settings: object) -> SupportVectorMachine:
    """Train a very small model."""
    model = SupportVectorMachine(name="small")
    model.train(
        **{
            "wave_types": ["R", "L"],
            "N": 20,
            "plot_confusion_matrix": False,
            **settings,
        }
    )
    return model


def test_default_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Models are saved in the home directory and not in the package."""
    monkeypatch.delenv("TWISTPY_MODEL_DIRECTORY", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert isinstance(train().load_model(), SVC)
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert files == [tmp_path / ".twistpy" / "models" / "small.pkl"]


def test_model_is_reused(directory: Path) -> None:
    """The same settings do not lead to a new training."""
    train()
    content = (directory / "small.pkl").read_bytes()
    # Lists and tuples are equivalent
    train(wave_types=("R", "L"), vp=[50, 2000])
    assert (directory / "small.pkl").read_bytes() == content
    # No temporary files are left
    assert [path.name for path in directory.iterdir()] == ["small.pkl"]


@pytest.mark.parametrize(
    "settings",
    [
        {"wave_types": ["R", "Noise"]},
        {"N": 25},
        {"scaling_velocity": 100.0},
        {"vr": (100, 500)},
        {"free_surface": False},
        {"C": 1.0},
        {"kernel": "linear"},
        {"gamma": 0.5},
    ],
)
def test_different_settings_replace_model(
    directory: Path, settings: dict
) -> None:
    """A model with other settings is not silently used."""
    train()
    content = (directory / "small.pkl").read_bytes()
    model = train(**settings)
    assert (directory / "small.pkl").read_bytes() != content
    trained = model.load_model()
    for name in {"C", "kernel", "gamma"} & set(settings):
        assert getattr(trained, name) == settings[name]


@pytest.mark.parametrize("name", ["MODEL_VERSION", "sklearn"])
def test_different_version_replaces_model(
    directory: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Models of other versions are not used."""
    train()
    content = (directory / "small.pkl").read_bytes()
    if name == "sklearn":
        monkeypatch.setattr(machinelearning.sklearn, "__version__", "0.0")
    else:
        monkeypatch.setattr(machinelearning, name, -1)
    train()
    assert (directory / "small.pkl").read_bytes() != content


@pytest.mark.parametrize("content", [b"", b"invalid", pickle.dumps(SVC())])
def test_unusable_file_is_replaced(directory: Path, content: bytes) -> None:
    """Damaged files and models without settings are trained again."""
    directory.mkdir(parents=True)
    (directory / "small.pkl").write_bytes(content)
    assert isinstance(train().load_model(), SVC)


def test_failed_training_keeps_model(directory: Path) -> None:
    """The saved model is only replaced if the new one can be saved."""
    train()
    content = (directory / "small.pkl").read_bytes()
    with pytest.raises((pickle.PicklingError, AttributeError)):
        train(kernel=lambda x, y: x @ y.T)
    assert (directory / "small.pkl").read_bytes() == content
    assert [path.name for path in directory.iterdir()] == ["small.pkl"]


@pytest.mark.usefixtures("directory")
def test_model_is_not_trained() -> None:
    """A model needs to be trained before it is loaded."""
    with pytest.raises(FileNotFoundError, match="has not been trained"):
        SupportVectorMachine(name="unknown").load_model()
