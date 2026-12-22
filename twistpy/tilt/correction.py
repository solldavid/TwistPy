# Copyright (C) 2022 The TwistPy Developers
"""Dynamic tilt corrections for seismometers."""

import math

import numpy as np

# Shorter Blackman windows are either 1 or vanish
MINIMUM_WINDOW = 3


def _next_pow2(n: float) -> int:
    """Get the next larger power of 2."""
    return 2 ** math.ceil(math.log2(n))


def _check_size(response: np.ndarray, source: np.ndarray) -> None:
    """Check that both signals have the same number of samples."""
    if response.size != source.size:
        msg = "Response and source must have the same number of samples!"
        raise ValueError(msg)


def _nearest_pow2(x: float) -> float:
    r"""Get nearest power of 2 for a given input x.

    Parameters
    ----------
    x : :obj:`float`
        Arbitrary number

    Returns
    -------
    y : :obj:`float`
        Nearest power of 2 from x
    """
    lower, upper = (
        math.pow(2, rounding(np.log2(x)))
        for rounding in (math.floor, math.ceil)
    )
    return upper if abs(upper - x) < abs(lower - x) else lower


def transfer_function(
    response: np.ndarray, source: np.ndarray, dt: float, smooth: float
) -> tuple:
    r"""Calculate transfer function and coherence between two signals.

    The transfer function is calculated from smoothed cross- and non-smoothed
    autospectral densities of source and response signal. Smoothing is done by
    convolution with a Blackman window.
    The complex transfer function, the autospectral densities, and a
    corresponding frequency vector are returned.

    Parameters
    ----------
    response : :obj:`numpy.ndarray`
        Sample data of the response signal.
    source : :obj:`numpy.ndarray`
        Sample data of the source signal.
    dt : :obj:`float`
        Sampling interval [s].
    smooth : :obj:`float`
        Size of the Blackman window used for smoothing [Hz].

    Returns
    -------
    output : 5-:obj:`tuple` of :obj:`numpy.ndarray`
        (``freq``, ``Grr``, ``Gss``, ``Ars``, ``coh``)
        ``freq``: array of frequencies
        ``Grr``: autospectral density of response signal,
        ``Gss``: autospectral density of source signal,
        ``Ars``: source to response transfer function,
        ``coh``: smoothed complex coherence between source and response signal
    """
    _check_size(response, source)
    nfft = 2 * int(_nearest_pow2(response.size))

    # perform ffts
    spectrum_r = np.fft.rfft(response, nfft) * dt
    spectrum_s = np.fft.rfft(source, nfft) * dt
    freq = np.fft.rfftfreq(nfft, dt)

    # calculate autospectral and crossspectral densities
    g_rs = spectrum_r * spectrum_s.conjugate()
    g_rr = spectrum_r * spectrum_r.conjugate()
    g_ss = spectrum_s * spectrum_s.conjugate()

    n_smooth = round(smooth / (freq[1] - freq[0]))
    window = (
        np.blackman(n_smooth)
        if n_smooth >= MINIMUM_WINDOW
        else np.ones(max(n_smooth, 1))
    )
    g_rs_smooth, g_rr_smooth, g_ss_smooth = (
        np.convolve(density, window, mode="same")
        for density in (g_rs, g_rr, g_ss)
    )
    coherence = g_rs_smooth / np.sqrt(g_rr_smooth * g_ss_smooth)

    # calculate transfer function
    transfer = coherence * np.sqrt(g_rr / g_ss)

    return freq, g_rr, g_ss, transfer, coherence


def remove_tilt(  # noqa: PLR0913, PLR0917
    response: np.ndarray,
    source: np.ndarray,
    dt: float,
    fmin: float | None = None,
    fmax: float | None = None,
    parallel: bool = True,  # noqa: FBT001, FBT002
    threshold: float = 0.5,
    smooth: float = 1.0,
    g: float = 9.81,
    method: str = "coh",
    trans_coh: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    r"""Remove tilt noise from translational accelerometer recordings.

    See the ``method`` argument for different correction options. The
    correction can optionally be applied only in a selected frequency band. The
    method is described in Bernauer et al. (2022) and is based on the work of
    Crawford and Webb (2000).

    Parameters
    ----------
    response : :obj:`numpy.ndarray`
        Data samples of the accelerometer signal [m/s**2].
    source : :obj:`numpy.ndarray`
        Data samples of the tilt signal [rad].
    dt : :obj:`float`
        Sampling interval [s].
    fmin : :obj:`float`, optional
        Minimum frequency for band-limited correction [Hz]. Only applicable in
        ``'coh'`` and ``'freq'`` methods.
    fmax : :obj:`float`, optional
        Maximum frequency for band-limited correction [Hz]. Only applicable in
        ``'coh'`` and ``'freq'`` methods.
    parallel : :obj:`bool`, optional, Default=True
        Flag to indicate if tilt and acceleration axes are parallel (``True``)
        or antiparallel (``False``). Not applicable in the ``'freq'`` method,
        since the sign is part of the empirical transfer function.
    threshold : :obj:`float`, optional, Default=0.5
        Correction is applied only where ``abs(coherence) >= threshold``. Only
        applicable in ``'coh'`` method.
    smooth : :obj:`float`, optional, Default=1.0
        Size of the Blackman window [Hz] used for smoothing when calculating
        the coherence with
        :py:func:`twistpy.tilt.correction.transfer_function`. Only applicable
        in ``'coh'`` and ``'freq'`` methods.
    g : :obj:`float`, optional, Default=9.81
        Gravitational acceleration [m/s**2].
    method : :obj:`str`, optional, Default='coh'
        Correction method to use.

        .. hint:: 'coh':  apply theoretical transfer
                 function where coherence is significant (via frequency
                 domain),

            'freq': Use empirical transfer function estimate (via frequency
            domain)

            'direct': Apply theoretical transfer function directly (in time
            domain).

    trans_coh : (:obj:`numpy.ndarray`, :obj:`numpy.ndarray`), optional
        If given, previously calculated transfer function and complex coherence
        between the tilt and accelerometer signals, used to decide where
        to apply the correction. The size of the given arrays must match the
        size of the spectra of ``source`` and ``response`` (the same
        zero-padding has to be applied). If set to ``None``, it is computed
        from ``response`` and ``source`` using
        :py:func:`twistpy.tilt.correction.transfer_function`.

    Returns
    -------
    signal_out : :obj:`numpy.ndarray`
        Data samples of corrected accelerometer signal [m/s**2].
    """
    _check_size(response, source)
    if method not in {"direct", "coh", "freq"}:
        msg = f"Invalid `method` argument: {method}"
        raise ValueError(msg)

    sign = 1.0 if parallel else -1.0

    if method == "direct":
        return response - sign * g * np.sin(source)

    nfft = 2 * int(_nearest_pow2(response.size))

    if trans_coh is None:
        trans_coh = transfer_function(response, source, dt, smooth)[-2:]
    transfer, coherence = trans_coh

    spectrum_r = np.fft.rfft(response, nfft)
    spectrum_s = np.fft.rfft(source, nfft)
    freq = np.fft.rfftfreq(nfft, dt)

    if not transfer.shape == coherence.shape == spectrum_r.shape:
        msg = (
            "The size of the arrays in `trans_coh` must match the size of the "
            f"spectra ({spectrum_r.size})!"
        )
        raise ValueError(msg)

    if method == "coh":
        correction = sign * g * spectrum_s
        correction[np.abs(coherence) < threshold] = 0.0
    else:
        # The empirical transfer function already contains the sign
        correction = transfer * spectrum_s
    if fmin is not None:
        correction[freq < fmin] = 0.0
    if fmax is not None:
        correction[freq > fmax] = 0.0

    return np.fft.irfft(spectrum_r - correction)[: response.size]
