"""``exp``, ``log``, ``pow``, ``sin`` and ``cos`` for every element of an array.

C++ calls the math library of the system for each number. ``numpy`` has its own versions for some processors, which round
differently in the last bit, so the same calculation would depend on the machine. The functions here call the system's.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from pquantlib.math.array import Array


def _each(function: Callable[[float], float], otherwise: Callable[[float], float], x: Array) -> Array:
    """``otherwise`` gives the infinity or NaN where ``function`` raises an exception."""
    values = np.asarray(x, dtype=np.float64)
    elements = values.ravel().tolist()
    try:
        result = [function(v) for v in elements]
    except (OverflowError, ValueError):

        def safe(v: float) -> float:
            try:
                return function(v)
            except (OverflowError, ValueError):
                return float(otherwise(v))

        with np.errstate(all="ignore"):
            result = [safe(v) for v in elements]
    return np.array(result, dtype=np.float64).reshape(values.shape)


def exp(x: Array) -> Array:
    return _each(math.exp, np.exp, x)


def log(x: Array) -> Array:
    return _each(math.log, np.log, x)


def sin(x: Array) -> Array:
    return _each(math.sin, np.sin, x)


def cos(x: Array) -> Array:
    return _each(math.cos, np.cos, x)


def power(x: Array, exponent: float) -> Array:
    return _each(lambda v: math.pow(v, exponent), lambda v: np.power(v, exponent), x)


__all__ = ["cos", "exp", "log", "power", "sin"]
