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


def expm1(x: float) -> float:
    """``std::expm1``."""
    try:
        return math.expm1(x)
    except OverflowError:
        return math.inf


def sinh(x: float) -> float:
    """``std::sinh``."""
    try:
        return math.sinh(x)
    except OverflowError:
        return math.copysign(math.inf, x)


def log1p(x: float) -> float:
    """``std::log1p``."""
    if x > -1.0:
        return math.log1p(x)
    return -math.inf if x == -1.0 else math.nan


def log10(x: float) -> float:
    """``std::log10``."""
    if x > 0.0:
        return math.log10(x)
    return -math.inf if x == 0.0 else math.nan


def acos(x: float) -> float:
    """``std::acos``."""
    return math.acos(x) if -1.0 <= x <= 1.0 else math.nan


def atanh(x: float) -> float:
    """``std::atanh``."""
    if -1.0 < x < 1.0:
        return math.atanh(x)
    return math.copysign(math.inf, x) if math.fabs(x) == 1.0 else math.nan


def fmod(x: float, y: float) -> float:
    """``std::fmod``."""
    try:
        return math.fmod(x, y)
    except ValueError:
        return math.nan


def sin(x: float) -> float:
    """``std::sin``."""
    return math.sin(x) if math.isfinite(x) else math.nan


def cos(x: float) -> float:
    """``std::cos``."""
    return math.cos(x) if math.isfinite(x) else math.nan


def tan(x: float) -> float:
    """``std::tan``."""
    return math.tan(x) if math.isfinite(x) else math.nan


def gamma(x: float) -> float:
    """``std::tgamma``."""
    try:
        return math.gamma(x)
    except OverflowError:
        # A large number, or one next to 0; between the poles the value is next to 0 instead.
        return math.copysign(math.inf, x)
    except ValueError:
        return math.copysign(math.inf, x) if x == 0.0 else math.nan


def lgamma(x: float) -> float:
    """``std::lgamma``."""
    try:
        return math.lgamma(x)
    except (OverflowError, ValueError):
        return math.inf


__all__ = [
    "acos",
    "asin",
    "atanh",
    "cos",
    "cosh",
    "divide",
    "exp",
    "expm1",
    "fmod",
    "gamma",
    "lgamma",
    "log",
    "log1p",
    "log10",
    "power",
    "sin",
    "sinh",
    "sqrt",
    "tan",
]
