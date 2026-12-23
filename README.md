![Twistpy](https://raw.githubusercontent.com/solldavid/TwistPy/main/docs/source/_static/logo_adobe_title.svg)
[![PyPI](https://img.shields.io/pypi/v/twistpy)](https://pypi.org/project/twistpy/)
[![GithubAction Status](https://github.com/solldavid/twistpy/actions/workflows/build.yaml/badge.svg)](https://github.com/solldavid/twistpy/actions/workflows/build.yaml)
![OS-support](https://img.shields.io/badge/OS-linux,win,osx-850A8B.svg)
![Python314](https://img.shields.io/badge/python-3.14+-yellow.svg)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![DOI](https://zenodo.org/badge/460458412.svg)](https://zenodo.org/badge/latestdoi/460458412)
[![License: LGPL v3](https://img.shields.io/badge/License-LGPL_v3-red.svg)](https://www.gnu.org/licenses/lgpl-3.0)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-orange.svg)](https://docs.astral.sh/ruff/formatter/)

TwistPy is a small open-source Python package for seismic data processing. It includes routines for single-station polarization
analysis and filtering, as well as array processing tools.

A special focus lies on innovative techniques to process spatial wavefield gradient data and, in particular, rotational
seismic data obtained from dedicated rotational seismometers or small-aperture arrays of three-component sensors.

Some of the tools available in TwistPy are:

- Three-component polarization analysis and filtering (both time domain and S-transform).
- Six-component polarization analysis and filtering (both time domain and S-transform).
- Six-component wave type fingerprinting.
- Single-station six-component Love- and Rayleigh-wave dispersion and Rayleigh wave ellipticity angle estimation.
- Love- and Rayleigh-wave dispersion analysis with 3C, 6C, and hybrid arrays, including confidence intervals.
- Design of 3C, 6C, and hybrid arrays: array response, side lobes, and expected precision for surface waves.
- Dynamic tilt corrections for seismometers using direct rotation measurements.
- Beamforming (Bartlett, MVDR, and MUSIC algorithm) with plane waves or
  spherical waves, e.g., for source localization.
- Beamforming with three-component, six-component, and hybrid arrays to separate
  different wave types.
- Forward and inverse S-transform (Stockwell transform).

TwistPy requires Python 3.14 or newer. If you use conda, install it in a new environment:

```bash
conda create -n twistpy -c conda-forge python=3.14 pip obspy
conda activate twistpy
pip install twistpy
```

See the [installation instructions](https://twistpy.org/installation.html) for other options.

Check out the documentation at:
https://twistpy.org/
