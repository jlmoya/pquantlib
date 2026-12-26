"""Laguerre-cosine / Laguerre-sine Gaussian quadrature polynomials.

# C++ parity: ql/math/integrals/gausslaguerrecosinepolynomial.hpp (v1.44.1).

These drive a 1-D quadrature for ``int_0^inf f(x) dx`` whose weight is

* ``w(x; u) = exp(-x) (1 + cos(u x)) / m0``   (cosine flavour), or
* ``w(x; u) = exp(-x) (1 + sin(u x)) / m0``   (sine flavour),

i.e. an exponentially damped trigonometric weight, normalised so the zeroth
moment is one (which :class:`MomentBasedGaussianPolynomial` requires).

The raw moments follow the linear recursion

    m_n = (2 n m_{n-1} - n (n-1) m_{n-2}) / (1 + u^2)

seeded with the two closed forms ``m0()`` / ``m1()`` that differ between the
cosine and sine flavours; ``moment(n)`` then adds ``n!`` (the moment of the
plain ``exp(-x)`` part) and divides by the normalisation.

As in :mod:`pquantlib.math.integrals.moment_based_gaussian_polynomial` the
moments are ``float`` or, with ``number=Fraction`` or ``number=Decimal``, of a
type that loses no digits.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from typing import cast

from pquantlib.math import ieee
from pquantlib.math.integrals.moment_based_gaussian_polynomial import (
    MomentBasedGaussianPolynomial,
)


class GaussLaguerreTrigonometricBase[N: (float, Fraction, Decimal) = float](MomentBasedGaussianPolynomial[N]):
    """Shared moment recursion for the Laguerre trigonometric polynomials.

    # C++ parity: gausslaguerrecosinepolynomial.hpp:32-77.
    """

    __slots__ = ("_factorials", "_m0_norm", "_moments", "_norm", "_number", "_real_u", "_u")

    def __init__(self, u: float, m0: float, number: Callable[[float], N] | None = None) -> None:
        super().__init__()
        self._number: Callable[[float], N] = cast("Callable[[float], N]", float) if number is None else number
        self._real_u: float = u
        self._u: N = self._number(u)
        # C++ calculates the normalisation in double precision for every number type
        self._m0_norm: float = m0
        self._norm: N = self._number(m0)
        self._moments: list[N] = []
        self._factorials: list[N] = [self._number(1.0)]

    @abstractmethod
    def _m0(self) -> N:
        """First seed of the moment recursion (C++ ``m0()``)."""

    @abstractmethod
    def _m1(self) -> N:
        """Second seed of the moment recursion (C++ ``m1()``)."""

    def moment(self, i: int) -> N:
        return (self._raw_moment(i) + self._fact(i)) / self._norm

    def _raw_moment(self, n: int) -> N:
        """Trigonometric part of the ``n``-th moment.

        # C++ parity: gausslaguerrecosinepolynomial.hpp:41-56 (``moment_``).
        """
        known = self._moments
        while len(known) <= n:
            i = len(known)
            if i == 0:
                known.append(self._m0())
            elif i == 1:
                known.append(self._m1())
            else:
                known.append((2 * i * known[i - 1] - i * (i - 1) * known[i - 2]) / (1 + self._u * self._u))
        return known[n]

    def _fact(self, n: int) -> N:
        """``n!``.

        # C++ parity: gausslaguerrecosinepolynomial.hpp:57-69 (``fact``).
        """
        known = self._factorials
        while len(known) <= n:
            known.append(len(known) * known[-1])
        return known[n]


class GaussLaguerreCosinePolynomial[N: (float, Fraction, Decimal) = float](GaussLaguerreTrigonometricBase[N]):
    """Gauss-Laguerre-cosine polynomial, weight ``exp(-x)(1+cos(u x))/m0``.

    # C++ parity: gausslaguerrecosinepolynomial.hpp:90-110.
    """

    __slots__ = ()

    def __init__(self, u: float, number: Callable[[float], N] | None = None) -> None:
        super().__init__(u, 1.0 + 1.0 / (1.0 + u * u), number)

    def w(self, x: float) -> float:
        return ieee.exp(-x) * (1 + ieee.cos(self._real_u * x)) / self._m0_norm

    def _m0(self) -> N:
        return 1 / (1 + self._u * self._u)

    def _m1(self) -> N:
        return (1 - self._u * self._u) / ((1 + self._u * self._u) * (1 + self._u * self._u))


class GaussLaguerreSinePolynomial[N: (float, Fraction, Decimal) = float](GaussLaguerreTrigonometricBase[N]):
    """Gauss-Laguerre-sine polynomial, weight ``exp(-x)(1+sin(u x))/m0``.

    # C++ parity: gausslaguerrecosinepolynomial.hpp:123-143.
    """

    __slots__ = ()

    def __init__(self, u: float, number: Callable[[float], N] | None = None) -> None:
        super().__init__(u, 1.0 + u / (1.0 + u * u), number)

    def w(self, x: float) -> float:
        return ieee.exp(-x) * (1 + ieee.sin(self._real_u * x)) / self._m0_norm

    def _m0(self) -> N:
        return self._u / (1 + self._u * self._u)

    def _m1(self) -> N:
        return 2 * self._u / ((1 + self._u * self._u) * (1 + self._u * self._u))


__all__ = [
    "GaussLaguerreCosinePolynomial",
    "GaussLaguerreSinePolynomial",
    "GaussLaguerreTrigonometricBase",
]
