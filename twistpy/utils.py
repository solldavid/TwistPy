# Copyright (C) 2022 The TwistPy Developers
"""TwistPy utility functions."""

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from numpy.lib.stride_tricks import as_strided


def load_analysis(file: str) -> Any:  # noqa: ANN401
    """Read a TwistPy analysis object from the disk.

    .. warning:: The file is unpickled, which can execute arbitrary code. Only
       load files that you trust.

    Parameters
    ----------
    file : :obj:`str`
        File name (include absolute path if the file is not in the current
        working directory)

    Returns
    -------
    :obj:`~twistpy.polarization.time.TimeDomainAnalysis3C` or
    :obj:`~twistpy.polarization.time.TimeDomainAnalysis6C` or
    :obj:`~twistpy.polarization.timefrequency.TimeFrequencyAnalysis3C` or
    :obj:`~twistpy.polarization.timefrequency.TimeFrequencyAnalysis6C` or
    :obj:`~twistpy.polarization.dispersion.DispersionAnalysis`
    """
    if file is None:
        msg = "Please specify the name of the file that you want to load!"
        raise ValueError(msg)
    with Path(file).open("rb") as fid:
        return pickle.load(fid)  # noqa: S301


def stransform(
    signal: np.ndarray, dsfacf: int = 1, k: float = 1
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute the discrete S-transform of the input signal.

    The S-transform or Stockwell transform provides a time-frequency
    representation of a signal. It is an extension of the continuous wavelet
    transform (CWT), obtained using a scalable localizing Gaussian window [1].
    It is defined as:

    .. math::

        S(\tau,\ f)\ =\ \frac{\left|f\right|}{k\sqrt{2\pi}}
            \int_{-\infty}^{\infty}{u(t)
            exp\left(\frac{{-f}^2{(\tau-t)}^2}{2k^2}\right)}e^{-i2\pi ft}dt,

    where :math:`u` is the signal as a continuous function of time :math:`t`,
    :math:`\tau` is the translation of the Gaussian window, :math:`f` is
    frequency, and :math:`k` is a user-set constant specifying a scaling factor
    controlling the number of oscillations in the window. When :math:`k`
    increases, the frequency resolution increases, with a corresponding loss of
    time resolution [2].

    .. hint::
            [1] Stockwell, R. G., Mansinha, L., and Lowe, R. P. (1996).
            Localization of the complex spectrum: the S transform, IEEE
            Transactions on Signal Processing, 44(4),
            https://ieeexplore.ieee.org/document/492555

            [2] Simon, C., Ventosa, S., Schimmel, M., Heldring, A., Dañobeitia,
            J. J., Gallart, J., & Mànuel, A. (2007). The S-transform and its
            inverses: Side effects of discretizing and filtering. IEEE
            Transactions on Signal Processing, 55(10), 4928-4937.
            https://doi.org/10.1109/TSP.2007.897893

    Parameters
    ----------
    signal : :obj:`numpy.ndarray` of :obj:`float`
        Real signal
    dsfacf : :obj:`int`, default=1
        Down-sampling factor in the frequency direction -> enables efficient
        computation for long signals.

        .. warning:: Downsampling of the frequency axis (dsfacf > 1) prevents
                the accurate computation of the inverse transform!

    k : :obj:`float`, default=1.
        Scaling factor that controls the number of oscillations in the window.
        When k increases, the frequency resolution increases, with a
        corresponding loss of time resolution [2].

    Returns
    -------
    stran : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        S-transform of the signal.
    f : :obj:`numpy.ndarray` of :obj:`float`
        Normalized frequency vector (divide by sampling interval dt to get
        frequency in Hz).
    """
    spectrum = scipy.fft.fft(signal)
    npts = np.max(signal.shape)
    n_half = npts // 2
    q = np.concatenate(
        [np.arange(n_half + 1), np.arange(-n_half + 1 - npts % 2, 0)]
    )
    m = np.arange(n_half + 1)[::dsfacf, np.newaxis]
    # Each row contains the spectrum shifted by the corresponding frequency
    stride = spectrum.strides[0]
    shifted = as_strided(
        np.concatenate([spectrum, spectrum[:-1]]),
        shape=(m.shape[0], npts),
        strides=(stride * dsfacf, stride),
    )
    gaussian = np.exp(-2 * (np.pi * q * k / m[1:]) ** 2)
    stran = scipy.fft.ifft(shifted[1:] * gaussian, axis=-1)
    stran_dc = np.full((1, npts), np.mean(signal))
    stran = np.concatenate([stran_dc, stran])
    return stran, m[:, 0] / npts


def istransform(
    st: np.ndarray,
    f: np.ndarray,
    k: float = 1.0,
    use_filter: bool = False,  # noqa: FBT001, FBT002
) -> np.ndarray:
    r"""Compute the inverse S-transform.

    This function computes the approximate inverse S-transform after Schimmel
    et al. (2005) [1]. This inverse has some advantageous properties over the
    conventional inverse S-transform as it reduces filter artifacts if the
    time-frequency spectrum is modified before the back-transform. Note that
    this inverse is only an approximation of the true inverse transform (even
    though a very good one), as described in [2]. The inverse transform that is
    implemented here is defined as:

    .. math::

        \ u(t)=\ k\sqrt{2\pi}\int_{-\infty}^{\infty}
            \frac{S(\tau,\ f)}{\left|f\right|}e^{+i2\pi ft}df,

    where :math:`S(\tau, \ f)` is the time-frequency spectrum obtained using
    the forward S-transform, :math:`\tau` is the translation of the Gaussian
    window, :math:`f` is frequency, and :math:`k` is the user-set constant
    specifying the scaling factor controlling the number of oscillations in the
    window specified in the forward transform (see
    :func:`twistpy.utils.stransform` and the example below).

    The conventional inverse S-transform can simply be obtained as:

     .. math::

        \ u(t)=\ \int_{-\infty}^{\infty}\int_{-\infty}^{\infty}
            {S(\tau,\ f)}e^{+i2\pi ft}d\tau df

    Or in Python code::

        u = scipy.fft.irfft(numpy.sum(st, axis=-1))


    .. hint:: [1] Schimmel, M., & Gallart, J. (2005). The inverse S-transform
        in filters with time-frequency localization. IEEE Transactions on
        Signal Processing, 53(11), 4417-4422.
        https://doi.org/10.1109/TSP.2005.857065

        [2] Simon, C., Ventosa, S., Schimmel, M., Heldring, A., Dañobeitia, J.
        J., Gallart, J., & Mànuel, A. (2007). The S-transform and its inverses:
        Side effects of discretizing and filtering. IEEE Transactions on Signal
        Processing, 55(10), 4928-4937. https://doi.org/10.1109/TSP.2007.897893

    Parameters
    ----------
    st : :obj:`numpy.ndarray` of :obj:`numpy.complex128`
        S-transformed signal.
    f : :obj:`numpy.ndarray` of :obj:`float`
        Normalized frequency vector.
    k : :obj:`float`, default = 1.0
        Scaling factor that controls the number of oscillations in the window.
    use_filter : :obj:`bool`, default = False
        Deconvolve the filter that describes the approximation

    Returns
    -------
    signal : :obj:`numpy.ndarray` of :obj:`float`
        Real-valued signal.
    """
    npts = st.shape[1]
    weight = np.abs(f)[:, np.newaxis].copy()
    weight[0] = 1
    st = st / weight * k * np.sqrt(2 * np.pi)
    # Approximate inverse after Schimmel, which is a filtered version of the
    # exact inverse
    u = np.diag(np.fft.irfft(st, n=npts, axis=0))
    if not use_filter:
        return u
    # Filter after Simon et al. 2007: The S-Transform and its Inverses: Side
    # Effects of Discretizing and Filtering
    frequencies = np.fft.fftfreq(npts)
    if npts % 2 == 0:
        # The filter is defined with a positive Nyquist frequency
        frequencies[npts // 2] *= -1
    phase = frequencies[:, np.newaxis] * np.arange(npts)
    response = (
        np.real(np.sum(np.exp(-0.5 * phase**2 + 2j * np.pi * phase), axis=0))
        / npts
    )
    return np.real(np.fft.ifft(np.fft.fft(u) / np.fft.fft(response)))
