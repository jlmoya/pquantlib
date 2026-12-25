"""Modified Bessel functions of the first and second kind.

# C++ parity: ql/math/modifiedbessel.{hpp,cpp} (v1.43).

``scipy.special.iv`` and ``ive`` are not a replacement. From ``abs(x) = 13`` on
C++ sums thirty terms of the expansion for large arguments, whatever the order
is. For an order that is large against ``x`` the result is far from the exact
function, and the models that call it depend on that.
"""

from __future__ import annotations

import cmath
import math
from functools import lru_cache
from typing import Final, overload

from pquantlib import qassert
from pquantlib.math.distributions.gamma_function import GammaFunction

_EPSILON: Final[float] = 2.220446049250313e-16
_LARGE_X: Final[float] = 13.0


def _exp(x: float) -> float:
    """``std::exp``: infinity instead of an OverflowError."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _complex_exp(x: complex) -> complex:
    try:
        return cmath.exp(x)
    except OverflowError:
        # a product of infinity and zero is NaN, so a zero imaginary part stays as it is
        return complex(math.inf * math.cos(x.imag), math.inf * math.sin(x.imag) if x.imag else x.imag)


@lru_cache(maxsize=256)
def _gamma(nu: float) -> float:
    return GammaFunction.value(1.0 + nu)


@lru_cache(maxsize=256)
def _large_x_terms(nu: float) -> tuple[tuple[float, float], ...]:
    """The factors ``8k`` and the signed numerators of the expansion for large x."""
    terms: list[tuple[float, float]] = []
    na_k = sign = 1.0
    for k in range(1, 30):
        sign = -sign
        na_k *= 4.0 * nu * nu - (2.0 * k - 1.0) * (2.0 * k - 1.0)
        terms.append((8.0 * k, sign * na_k))
    return tuple(terms)


def _series[T: (float, complex)](nu: float, x: T, alpha: T) -> T:
    y = 0.25 * x * x
    k = 1
    total = b_k = alpha
    while True:
        b_k *= y / (k * (k + nu))
        if not abs(b_k) > abs(total) * _EPSILON:
            return total
        total += b_k
        k += 1
        qassert.require(k < 1000, "max iterations exceeded")


def _i_real(nu: float, x: float, weighted: bool) -> float:
    if abs(x) < _LARGE_X:
        if x == 0.0 and nu < 0.0:
            return math.copysign(math.inf, _gamma(nu))
        total = _series(nu, x, (0.5 * x) ** nu / _gamma(nu))
        return total * _exp(-x) if weighted else total
    da_k = s1 = 1.0
    for eight_k, na_k in _large_x_terms(nu):
        da_k *= eight_k * x
        s1 += na_k / da_k
    return 1.0 / math.sqrt(2 * math.pi * x) * (s1 if weighted else _exp(x) * s1)


def _i_complex(nu: float, x: complex, weighted: bool) -> complex:
    if abs(x) < _LARGE_X:
        total = _series(nu, x, (0.5 * x) ** nu / _gamma(nu))
        return total * _complex_exp(-x) if weighted else total
    da_k = s1 = s2 = 1.0 + 0.0j
    sign = 1.0
    for eight_k, na_k in _large_x_terms(nu):
        sign = -sign
        da_k *= eight_k * x
        a_k = na_k / da_k
        s1 += a_k
        s2 += sign * a_k
    weight1 = 1.0 if weighted else _complex_exp(x)
    weight2 = _complex_exp(-2.0 * x if weighted else -x)
    return (
        1.0 / cmath.sqrt(2 * math.pi * x)
        * (weight1 * s1 + 1j * cmath.exp(1j * nu * math.pi) * weight2 * s2)
    )


def _k_real(nu: float, x: float, weighted: bool) -> float:
    difference = _i_real(-nu, x, weighted) - _i_real(nu, x, weighted)
    return math.pi / 2 * difference / math.sin(math.pi * nu)


def _k_complex(nu: float, x: complex, weighted: bool) -> complex:
    difference = _i_complex(-nu, x, weighted) - _i_complex(nu, x, weighted)
    return math.pi / 2 * difference / math.sin(math.pi * nu)


def _is_real(x: complex) -> bool:
    return x.imag == 0.0 and x.real >= 0.0


@overload
def modified_bessel_i(nu: float, x: float) -> float: ...
@overload
def modified_bessel_i(nu: float, x: complex) -> complex: ...
def modified_bessel_i(nu: float, x: complex) -> complex:
    """``I_nu(x)``, C++ ``modifiedBesselFunction_i``."""
    if isinstance(x, complex):
        return complex(modified_bessel_i(nu, x.real)) if _is_real(x) else _i_complex(nu, x, False)
    _require_not_negative(x)
    return _i_real(nu, float(x), False)


@overload
def modified_bessel_k(nu: float, x: float) -> float: ...
@overload
def modified_bessel_k(nu: float, x: complex) -> complex: ...
def modified_bessel_k(nu: float, x: complex) -> complex:
    """``K_nu(x)``, C++ ``modifiedBesselFunction_k``."""
    if isinstance(x, complex):
        return complex(modified_bessel_k(nu, x.real)) if _is_real(x) else _k_complex(nu, x, False)
    return _k_real(nu, float(x), False)


@overload
def modified_bessel_i_exponentially_weighted(nu: float, x: float) -> float: ...
@overload
def modified_bessel_i_exponentially_weighted(nu: float, x: complex) -> complex: ...
def modified_bessel_i_exponentially_weighted(nu: float, x: complex) -> complex:
    """``exp(-x) I_nu(x)``, C++ ``modifiedBesselFunction_i_exponentiallyWeighted``."""
    if isinstance(x, complex):
        if _is_real(x):
            return complex(modified_bessel_i_exponentially_weighted(nu, x.real))
        return _i_complex(nu, x, True)
    _require_not_negative(x)
    return _i_real(nu, float(x), True)


@overload
def modified_bessel_k_exponentially_weighted(nu: float, x: float) -> float: ...
@overload
def modified_bessel_k_exponentially_weighted(nu: float, x: complex) -> complex: ...
def modified_bessel_k_exponentially_weighted(nu: float, x: complex) -> complex:
    """``exp(-x) K_nu(x)``, C++ ``modifiedBesselFunction_k_exponentiallyWeighted``."""
    if isinstance(x, complex):
        if _is_real(x):
            return complex(modified_bessel_k_exponentially_weighted(nu, x.real))
        return _k_complex(nu, x, True)
    return _k_real(nu, float(x), True)


def _require_not_negative(x: float) -> None:
    qassert.require(
        x >= 0.0, "negative argument requires complex version of modifiedBesselFunction"
    )


__all__ = [
    "modified_bessel_i",
    "modified_bessel_i_exponentially_weighted",
    "modified_bessel_k",
    "modified_bessel_k_exponentially_weighted",
]
