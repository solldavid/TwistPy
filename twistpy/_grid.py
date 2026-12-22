# Copyright (C) 2022 The TwistPy Developers
"""Axes of the parameter ranges that are used in grid searches."""

import numpy as np


def grid_axis(limits: tuple[float, float, float]) -> np.ndarray:
    """Get all values of a (min, max, increment) range, including max."""
    minimum, maximum, increment = limits
    # The tolerance accounts for increments without exact binary representation
    size = int(np.floor((maximum - minimum) / increment + 1e-9)) + 1
    return minimum + np.arange(size) * increment
