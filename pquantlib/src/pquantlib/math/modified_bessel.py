"""Modified Bessel functions of the first and second kind.

# C++ parity: ql/math/modifiedbessel.{hpp,cpp} (v1.44.1).

``scipy.special.iv`` and ``ive`` are not a replacement. From ``abs(x) = 13`` on
C++ sums thirty terms of the expansion for large arguments, whatever the order
is. For an order that is large against ``x`` the result is far from the exact
function, and the models that call it depend on that.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Iterator
from functools import lru_cache
from itertools import islice, takewhile
from typing import Final, overload

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.distributions.gamma_function import GammaFunction

_EPSILON: Final[float] = 2.220446049250313e-16
_LARGE_X: Final[float] = 13.0
_EULER_GAMMA: Final[float] = 0.57721566490153286060651209008240243


def _complex_exp(x: complex) -> complex:
    try:
        return cmath.exp(x)
    except OverflowError:
        # a product of infinity and zero is NaN, so a zero imaginary part stays as it is
        return complex(math.inf * ieee.cos(x.imag), math.inf * ieee.sin(x.imag) if x.imag else x.imag)


def _complex_divide(a: float, z: complex) -> complex:
    """``a / z`` in the order of the operations of C++; the expansions for large x magnify the last digit."""
    scale = math.ldexp(1.0, -math.frexp(max(abs(z.real), abs(z.imag)))[1])
    re, im = z.real * scale, z.imag * scale
    denominator = re * re + im * im
    return complex(a * re / denominator * scale, -a * im / denominator * scale)


def _power(x: complex, exponent: float) -> complex:
    if isinstance(x, complex):
        return _complex_exp(exponent * cmath.log(x))
    return ieee.power(x, exponent)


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


@lru_cache(maxsize=256)
def _series_divisors(nu: float) -> tuple[float, ...]:
    """``k (k + nu)`` for k from 1 on; the series ends at a zero, which belongs to a negative integer order."""
    return tuple(takewhile(bool, (k * (k + nu) for k in range(1, 999))))


def _series[T: (float, complex)](nu: float, x: T, alpha: T) -> T:
    y = 0.25 * x * x
    total = b_k = alpha
    divisors = _series_divisors(nu)
    for divisor in divisors:
        b_k *= y / divisor
        if not abs(b_k) > abs(total) * _EPSILON:
            return total
        total += b_k
    # at a zero alpha is zero, and its product with infinity is NaN
    qassert.require(len(divisors) < 998, "max iterations exceeded")
    return total


def _i_real(nu: float, x: float, weighted: bool) -> float:
    if abs(x) < _LARGE_X:
        total = _series(nu, x, ieee.power(0.5 * x, nu) / _gamma(nu))
        return total * ieee.exp(-x) if weighted else total
    da_k = s1 = 1.0
    for eight_k, na_k in _large_x_terms(nu):
        da_k *= eight_k * x
        s1 += na_k / da_k
    return 1.0 / ieee.sqrt(2 * math.pi * x) * (s1 if weighted else ieee.exp(x) * s1)


def _i_complex(nu: float, x: complex, weighted: bool) -> complex:
    if abs(x) < _LARGE_X:
        total = _series(nu, x, complex(_power(0.5 * x, nu)) / _gamma(nu))
        return total * _complex_exp(-x) if weighted else total
    da_k = s1 = s2 = 1.0 + 0.0j
    sign = 1.0
    for eight_k, na_k in _large_x_terms(nu):
        sign = -sign
        da_k *= eight_k * x
        a_k = _complex_divide(na_k, da_k)
        s1 += a_k
        s2 += sign * a_k
    weight1 = 1.0 if weighted else _complex_exp(x)
    weight2 = _complex_exp(-2.0 * x if weighted else -x)
    return (
        1.0 / cmath.sqrt(2 * math.pi * x)
        * (weight1 * s1 + 1j * cmath.exp(1j * nu * math.pi) * weight2 * s2)
    )


def _log(x: complex) -> complex:
    return cmath.log(x) if isinstance(x, complex) else ieee.log(x)


def _digamma_integers() -> Iterator[float]:
    """The digamma function at 1, 2, 3 and so on."""
    value, j = -_EULER_GAMMA, 0
    while True:
        yield value
        j += 1
        value += 1.0 / j


def _k_integer(n: int, x: complex, i_n: complex) -> complex:
    """K of the integer order n, given I of the same order.

    # C++ parity: ``modifiedBesselFunction_k_integer_impl``, modifiedbessel.cpp:102-155
    # (Abramowitz and Stegun 9.6.11).
    """
    half = 0.5 * x
    y = half * half
    n_factorial = 1.0
    for j in range(1, n + 1):
        n_factorial *= j

    sum1: complex = 0.0
    if n > 0:
        coefficient = 1.0
        for j in range(1, n):
            coefficient *= j
        minus_y: complex = 1.0
        k_factorial = 1.0
        for k in range(n):
            if k > 0:
                k_factorial *= k
                coefficient /= n - k
                minus_y *= -y
            sum1 += (coefficient / k_factorial) * minus_y
        sum1 *= 0.5 * _power(half, -float(n))

    sign = -1.0 if n % 2 == 0 else 1.0
    sum2 = sign * _log(half) * i_n

    sum3: complex = 0.0
    y_power: complex = 1.0
    k_factorial, nk_factorial = 1.0, n_factorial
    for k, psi_k, psi_nk in zip(range(1000), _digamma_integers(), islice(_digamma_integers(), n, None), strict=False):
        if k > 0:
            k_factorial *= k
            nk_factorial *= n + k
            y_power *= y
        term = (psi_k + psi_nk) * y_power / (k_factorial * nk_factorial)
        sum3 += term
        if k > 2 and abs(term) <= abs(sum3) * _EPSILON:
            break
    sum3 *= -sign * 0.5 * _power(half, float(n))
    return sum1 + sum2 + sum3


def _k_large_x(nu: float, x: complex) -> complex:
    """The sum of the expansion of K for large arguments, modifiedbessel.cpp:171-181."""
    da_k: complex = 1.0
    s: complex = 1.0
    sign = 1.0
    for eight_k, na_k in _large_x_terms(nu):
        sign = -sign
        da_k *= eight_k * x
        s += _complex_divide(sign * na_k, da_k) if isinstance(da_k, complex) else sign * na_k / da_k
    return s


def _nearest_integer_order(nu: float) -> int | None:
    nearest = math.floor(abs(nu) + 0.5)
    return nearest if abs(abs(nu) - nearest) < 1e-9 else None


def _k_real(nu: float, x: float, weighted: bool) -> float:
    if abs(x) >= _LARGE_X:
        weight = ieee.exp(-2.0 * x if weighted else -x)
        return (ieee.sqrt(ieee.divide(math.pi, 2.0 * x)) * weight * _k_large_x(nu, x)).real
    n = _nearest_integer_order(nu)
    if n is not None:
        total = _k_integer(n, x, _i_real(float(n), x, False)).real
        return total * ieee.exp(-x) if weighted else total
    difference = _i_real(-nu, x, weighted) - _i_real(nu, x, weighted)
    return math.pi / 2 * difference / ieee.sin(math.pi * nu)


def _k_complex(nu: float, x: complex, weighted: bool) -> complex:
    if abs(x) >= _LARGE_X:
        weight = _complex_exp(-2.0 * x if weighted else -x)
        return cmath.sqrt(math.pi / (2.0 * x)) * weight * _k_large_x(nu, x)
    n = _nearest_integer_order(nu)
    if n is not None:
        total = _k_integer(n, x, _i_complex(float(n), x, False))
        return total * _complex_exp(-x) if weighted else total
    difference = _i_complex(-nu, x, weighted) - _i_complex(nu, x, weighted)
    return math.pi / 2 * difference / ieee.sin(math.pi * nu)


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
