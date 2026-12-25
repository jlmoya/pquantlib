"""Arithmetic that ends in an infinity or a NaN, as in C++, where Python raises an exception."""

from __future__ import annotations

import math


def divide(a: float, b: float) -> float:
    """``a / b``, also for ``b == 0``."""
    if b != 0.0:
        return a / b
    if a == 0.0 or math.isnan(a):
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def exp(x: float) -> float:
    """``std::exp``."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def cosh(x: float) -> float:
    """``std::cosh``."""
    try:
        return math.cosh(x)
    except OverflowError:
        return math.inf


def power(base: float, exponent: float) -> float:
    """``std::pow``."""
    try:
        return math.pow(base, exponent)
    except OverflowError:
        return -math.inf if base < 0.0 and math.fmod(exponent, 2.0) != 0.0 else math.inf
    except ValueError:
        if base != 0.0:
            return math.nan
        odd = math.fabs(math.fmod(exponent, 2.0)) == 1.0
        return math.copysign(math.inf, base) if odd else math.inf


def log(x: float) -> float:
    """``std::log``."""
    if x > 0.0:
        return math.log(x)
    return -math.inf if x == 0.0 else math.nan


def sqrt(x: float) -> float:
    """``std::sqrt``."""
    return math.sqrt(x) if x >= 0.0 else math.nan


def asin(x: float) -> float:
    """``std::asin``."""
    return math.asin(x) if -1.0 <= x <= 1.0 else math.nan


__all__ = ["asin", "cosh", "divide", "exp", "log", "power", "sqrt"]
