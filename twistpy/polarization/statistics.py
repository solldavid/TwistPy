# Copyright (C) 2022 The TwistPy Developers
"""Statistics of wave parameters that are estimated in many time windows."""

from dataclasses import dataclass

import numpy as np

# Percentiles that correspond to one standard deviation of normal distributions
SPREAD = (15.87, 84.13)

# Minimum number of estimates and of independent blocks of time windows that
# are needed to compute a confidence interval
MINIMUM_NUMBER = 5

# Number of bootstrap weights that are kept in memory at once
CHUNK_SIZE = 2**21

# Significance level of the test for a preferred direction (Rayleigh test)
SIGNIFICANCE = 0.05


@dataclass(frozen=True)
class ParameterStatistics:
    """Statistics of a wave parameter at each frequency.

    There are two different measures of uncertainty. The spread describes how
    much the estimates vary between time windows. The confidence interval
    describes how well the median of all time windows is known, and therefore
    becomes smaller for longer recordings.

    Only random errors are included. Systematic errors, for example due to an
    incorrect calibration of the sensors, a wrong classification of the waves,
    or waves that arrive at the same time, are not detected.

    The confidence interval is slightly too narrow if there are only few time
    windows (less than about 100).

    Values are NaN at frequencies without a sufficient number of estimates. The
    limits of angles are given relative to the median and can therefore exceed
    the usual range of the angle (e.g., 350 to 365 degrees).
    """

    #: Name of the wave parameter
    name: str
    #: Frequencies in Hz
    f: np.ndarray
    #: Median of the estimates
    median: np.ndarray
    #: Lower limit of the confidence interval of the median
    ci_lower: np.ndarray
    #: Upper limit of the confidence interval of the median
    ci_upper: np.ndarray
    #: Standard error of the median
    standard_error: np.ndarray
    #: Lower limit of the spread (16th percentile of the estimates)
    spread_lower: np.ndarray
    #: Upper limit of the spread (84th percentile of the estimates)
    spread_upper: np.ndarray
    #: Number of estimates
    number: np.ndarray
    #: Number of estimates divided by the number of time windows
    detection_rate: np.ndarray
    #: Concentration of angles between 0 (all directions) and 1 (all estimates
    #: are identical). NaN for parameters that are not angles.
    concentration: np.ndarray
    #: Confidence level of the confidence interval
    confidence: float


def _block_length(number: int, overlap: float) -> int:
    """Get the number of time windows that are resampled together.

    It covers at least twice the number of windows that share data with each
    other, and grows with the number of windows to account for sources that are
    active for a longer time.
    """
    shared = 1 / max(1 - overlap, 1 / max(number, 1))
    return min(number, max(int(np.ceil(2 * shared)), round(number ** (1 / 3))))


def _bootstrap_medians(
    values: np.ndarray,
    block_length: int,
    number_of_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute the median for random selections of blocks of time windows.

    Parameters
    ----------
    values : :obj:`numpy.ndarray`
        Estimate in each time window (NaN if there is no estimate)
    block_length : :obj:`int`
        Number of subsequent time windows that are selected together
    number_of_samples : :obj:`int`
        Number of random selections
    rng : :obj:`numpy.random.Generator`
        Random number generator

    Returns
    -------
    medians : :obj:`numpy.ndarray`
        Median of each selection that contains any estimates
    """
    size = len(values)
    order = np.argsort(values)[: np.count_nonzero(~np.isnan(values))]
    blocks = int(np.ceil(size / block_length))
    step = max(1, CHUNK_SIZE // size)
    medians = []
    for start in range(0, number_of_samples, step):
        rows = min(step, number_of_samples - start)
        first = rng.integers(0, size, (rows, blocks))
        first += size * np.arange(rows)[:, np.newaxis]
        # Number of blocks that start at each window. The time axis is treated
        # as periodic, such that all windows are equally likely.
        starts = np.bincount(first.ravel(), minlength=rows * size)
        starts = starts.reshape(rows, size).astype(np.int32)
        cumulative = np.cumsum(
            np.hstack([starts[:, size - block_length :], starts]),
            axis=1,
            dtype=np.int32,
        )
        # Number of times that each estimate is selected, in ascending order
        counts = cumulative[:, order + block_length] - cumulative[:, order]
        cumulative = np.cumsum(counts, axis=1)
        total = cumulative[:, -1:]
        index = np.argmax(2 * cumulative >= total, axis=1)
        medians.append(values[order][index[total[:, 0] > 0]])
    return np.concatenate(medians)


def _describe(  # noqa: PLR0913
    values: np.ndarray,
    *,
    period: float | None,
    overlap: float,
    confidence: float,
    number_of_samples: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Compute the statistics of the estimates at a single frequency.

    Parameters
    ----------
    values : :obj:`numpy.ndarray`
        Estimate in each time window (NaN if there is no estimate)
    period : :obj:`float`
        Period of angles, None for other parameters
    overlap : :obj:`float`
        Overlap of subsequent time windows between 0 and 1
    confidence : :obj:`float`
        Confidence level
    number_of_samples : :obj:`int`
        Number of bootstrap samples
    rng : :obj:`numpy.random.Generator`
        Random number generator
    """
    valid = values[~np.isnan(values)]
    result = {
        "number": valid.size,
        "detection_rate": valid.size / max(1, values.size),
    }
    if valid.size == 0:
        return result
    block_length = _block_length(values.size, overlap)
    independent = values.size / block_length
    reliable = min(valid.size, independent) >= MINIMUM_NUMBER

    center = 0.0
    if period is not None:
        # Angles are described by their deviation from the mean direction
        mean = np.mean(np.exp(2j * np.pi * valid / period))
        center = np.angle(mean) * period / (2 * np.pi)
        values = (values - center + period / 2) % period - period / 2
        valid = values[~np.isnan(values)]
        result["concentration"] = np.abs(mean)
        number = min(valid.size, independent)
        reliable &= number * np.abs(mean) ** 2 > -np.log(SIGNIFICANCE)

    median = np.median(valid)
    # Median within the usual range of the angle, i.e. -90 to 90 degrees for
    # the ellipticity angle and 0 to 360 degrees for azimuths
    offset = center
    if period is not None:
        lowest = -90.0 if period == PERIODS["xi"] else 0.0
        offset += (
            (median + center - lowest) % period + lowest - median - center
        )
    result["median"] = median + offset
    result["spread_lower"], result["spread_upper"] = (
        np.percentile(valid, SPREAD) + offset
    )
    if reliable:
        medians = _bootstrap_medians(
            values, block_length, number_of_samples, rng
        )
        tail = 50 * (1 - confidence)
        result["ci_lower"], result["ci_upper"] = (
            np.percentile(medians, (tail, 100 - tail)) + offset
        )
        result["standard_error"] = np.std(medians, ddof=1)
    return result


# Period of the angles in degrees. Ellipticity angles of -90 and 90 degrees
# both describe a horizontal motion.
PERIODS = {"xi": 180.0, "phi_l": 360.0, "phi_r": 360.0}


def parameter_statistics(  # noqa: PLR0913
    name: str,
    f: np.ndarray,
    estimates: list[np.ndarray],
    *,
    overlap: float = 0.0,
    confidence: float = 0.95,
    number_of_samples: int = 1000,
    seed: int = 0,
) -> ParameterStatistics:
    """Compute the statistics of a wave parameter at each frequency.

    Parameters
    ----------
    name : :obj:`str`
        Name of the wave parameter
    f : :obj:`numpy.ndarray`
        Frequencies in Hz
    estimates : :obj:`list` of :obj:`numpy.ndarray`
        Estimates in subsequent time windows for each frequency (NaN if there
        is no estimate)
    overlap : :obj:`float`, default=0.
        Overlap of subsequent time windows between 0 and 1
    confidence : :obj:`float`, default=0.95
        Confidence level between 0 and 1
    number_of_samples : :obj:`int`, default=1000
        Number of bootstrap samples
    seed : :obj:`int`, default=0
        Seed of the random number generator

    Returns
    -------
    statistics : :obj:`ParameterStatistics`
        Statistics at each frequency
    """
    if not 0 < confidence < 1:
        msg = "The confidence level must be between 0 and 1!"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    results = [
        _describe(
            np.asarray(values, dtype=float),
            period=PERIODS.get(name),
            overlap=overlap,
            confidence=confidence,
            number_of_samples=number_of_samples,
            rng=rng,
        )
        for values in estimates
    ]
    columns = {
        key: np.array([result.get(key, np.nan) for result in results])
        for key in (
            "median",
            "ci_lower",
            "ci_upper",
            "standard_error",
            "spread_lower",
            "spread_upper",
            "number",
            "detection_rate",
            "concentration",
        )
    }
    return ParameterStatistics(
        name=name, f=np.asarray(f), confidence=confidence, **columns
    )
