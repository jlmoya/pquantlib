# (C) Copyright John Maddock 2006.
# (C) Copyright Paul A. Bristow 2006, 2012, 2017.
# (C) Copyright Thomas Mang 2012.
#
# Python port of boost/math/distributions/students_t.hpp and boost/math/special_functions/detail/t_distribution_inv.hpp.
# Use, modification and distribution are subject to the Boost Software License, Version 1.0. The licence text is in
# LICENSE.TXT and at http://www.boost.org/LICENSE_1_0.txt
"""Boost's Student's t distribution.

C++ QuantLib takes it from Boost where it needs more accuracy than its own ``CumulativeStudentDistribution`` has, and for
``InverseCumulativeStudent``.
"""

from __future__ import annotations

import math
import sys
from typing import Final, final

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.constants import M_SQRT2
from pquantlib.math.distributions.boost_erf import erfc_inv
from pquantlib.math.distributions.boost_gamma import beta

_EPSILON: Final = sys.float_info.epsilon
# float constants of Hill's method, which Boost widens to double
_FLOAT_0_05: Final = 0.05000000074505806
_FLOAT_0_089: Final = 0.08900000154972076
_FLOAT_0_3: Final = 0.30000001192092896
_FLOAT_0_4: Final = 0.4000000059604645
_FLOAT_0_6: Final = 0.6000000238418579
_FLOAT_0_822: Final = 0.8220000267028809
_FLOAT_6_3: Final = 6.300000190734863
_FLOAT_96_36: Final = 96.36000061035156


@final
class BoostStudentT:
    """``boost::math::students_t_distribution`` with ``df`` degrees of freedom."""

    __slots__ = ("_df", "_peak")

    def __init__(self, df: float) -> None:
        qassert.require(0.0 < df < math.inf, "degrees of freedom must be positive")
        self._df: float = df
        # density at zero
        self._peak: float = 1.0 / (ieee.sqrt(df) * beta(df / 2.0, 0.5))

    def pdf(self, x: float) -> float:
        """Density at x."""
        return self._peak * ieee.exp(-ieee.log1p(x * x / self._df) * (1.0 + self._df) / 2.0)

    def cdf(self, x: float) -> float:
        """Probability of a value up to x."""
        return 1.0 - self._tail(x) if x > 0.0 else self._tail(-x)

    def quantile(self, p: float) -> float:
        """The x for which ``cdf(x)`` is p."""
        qassert.require(0.0 < p < 1.0, "probability must be between zero and one")
        if p == 0.5:
            return 0.0
        invert = p > 0.5
        q = 1.0 - p if invert else p
        if self._df < 3.0 and self._df not in (1.0, 2.0):
            # Boost has other methods here; QuantLib has no such numbers of degrees of freedom
            x = self._quantile_by_newton(q)
        else:
            x, exact = self._estimate(q)
            if x != 0.0 and not exact:
                x = self._halley_step(x, q)
        return -x if invert else x

    def _estimate(self, u: float) -> tuple[float, bool]:
        """A first value of the quantile for u up to 0.5, and whether it is the result."""
        df = self._df
        if df == 1.0:
            return -ieee.cos(math.pi * u) / ieee.sin(math.pi * u), True
        v = 1.0 - u
        if df == 2.0:
            return (2.0 * u - 1.0) / ieee.sqrt(2.0 * u * v), True
        if df == 4.0:
            root_alpha = ieee.sqrt(4.0 * u * v)
            r = 4.0 * ieee.cos(ieee.acos(root_alpha) / 3.0) / root_alpha
            return -ieee.sqrt(r - 4.0), True
        if df == 6.0 and u >= 1.0e-150:
            # Boost leaves its loop after one of Newton's steps
            a = 4.0 * (u - u * u)
            p = 6.0 * (1.0 + 0.85498797333834849467655443627193 * (1.0 / math.cbrt(a) - 1.0))
            p2 = p * p
            p4 = p2 * p2
            p5 = p * p4
            p = 2.0 * (8.0 * a * p5 - 270.0 * p2 + 2187.0) / (5.0 * (4.0 * a * p4 - 216.0 * p - 243.0))
            return -ieee.sqrt(p - df), False
        if df > 0x10000000:
            return -erfc_inv(2.0 * u) * M_SQRT2, df >= 1.0e20
        return self._hill(u), False

    def _hill(self, u: float) -> float:
        """G. W. Hill, Algorithm 396, Student's t-quantiles, Communications of the ACM 13(10), 1970."""
        n = self._df
        a = 1.0 / (n - 0.5)
        b = 48.0 / (a * a)
        c = ((20700.0 * a / b - 98.0) * a - 16.0) * a + _FLOAT_96_36
        d = ((94.5 / (b + c) - 3.0) / b + 1.0) * ieee.sqrt(a * math.pi / 2.0) * n
        y = ieee.power(d * 2.0 * u, 2.0 / n)
        if y > _FLOAT_0_05 + a:
            # expansion about the normal distribution
            x = -erfc_inv(2.0 * u) * M_SQRT2
            y = x * x
            if n < 5.0:
                c += _FLOAT_0_3 * (n - 4.5) * (x + _FLOAT_0_6)
            c += (((_FLOAT_0_05 * d * x - 5.0) * x - 7.0) * x - 2.0) * x + b
            y = (((((_FLOAT_0_4 * y + _FLOAT_6_3) * y + 36.0) * y + 94.5) / c - y - 3.0) / b + 1.0) * x
            y = ieee.expm1(a * y * y)
        else:
            y = (
                (1.0 / (((n + 6.0) / (n * y) - _FLOAT_0_089 * d - _FLOAT_0_822) * (n + 2.0) * 3.0) + 0.5 / (n + 4.0)) * y
                - 1.0
            ) * (n + 1.0) / (n + 2.0) + 1.0 / y
        return -ieee.sqrt(n * y)

    def _halley_step(self, t: float, p: float) -> float:
        """The estimate t < 0 after one step of Halley's method.

        Far in the tail the cube underflows. Without p1 the step only halves t for three degrees of freedom, and beyond
        it overflows.
        """
        df = self._df
        t2 = t * t
        xb = df / (df + t2)
        y = t2 / (df + t2)
        if xb == 0.0:
            return t
        p0 = self._tail(-t) - p
        power = ieee.exp(-0.5 * df * ieee.log1p(t2 / df))
        f1 = power * ieee.sqrt(y) * self._peak * ieee.sqrt(df) / (y * xb)
        p1 = f1 * ieee.sqrt(y * xb * xb * xb / df)
        p2 = t * (df + 1.0) / (t * t + df)
        x = -t + ieee.divide(p0, p1 + p0 * p2 / 2.0)
        qassert.require(not math.isinf(x), "numeric overflow in the quantile of Student's t distribution")
        return -x

    def _quantile_by_newton(self, q: float) -> float:
        # The logarithm of the tail is concave in the logarithm of x, so Newton's method converges from any point below.
        x = (0.5 - q) / self._peak
        for _ in range(200):
            t = self._tail(x)
            # at most a factor e at once, so that the tail does not vanish
            change = min((ieee.log(t) - ieee.log(q)) * t / (x * self.pdf(x)), 1.0)
            x *= ieee.exp(change)
            if abs(change) < 1.0e-9:
                return -x
        qassert.fail("no convergence in the quantile of Student's t distribution")

    def _tail(self, x: float) -> float:
        """Probability of a value above x, for x from zero on."""
        x2 = x * x
        z = self._df / (self._df + x2)
        y = x2 / (self._df + x2)
        if x2 < 3.0:
            return 0.5 - 0.5 * self._incomplete_beta(0.5, self._df / 2.0, y, z, x2)
        return 0.5 * self._incomplete_beta(self._df / 2.0, 0.5, z, y, x2)

    def _incomplete_beta(self, a: float, b: float, z: float, y: float, x2: float) -> float:
        """Regularized incomplete beta function at z = 1 - y, by Boost's continued fraction."""
        if z == 0.0:
            return 0.0
        df = self._df
        front = ieee.exp(-0.5 * df * ieee.log1p(x2 / df)) * ieee.sqrt(x2 / (df + x2)) * self._peak * ieee.sqrt(df)
        f = c = a * (a * y - b * z + 1.0) / (a + 1.0)
        d = 0.0
        for m in range(1, 100000):
            low = a + 2 * m - 1.0
            numerator = (m * (a + m - 1.0) / low) * ((a + b + m - 1.0) / low) * (b - m) * z * z
            denominator = m + m * (b - m) * z / low + (a + m) * (a * y - b * z + 1.0 + m * (2.0 - z)) / (low + 2.0)
            d = 1.0 / (denominator + numerator * d)
            c = denominator + numerator / c
            delta = c * d
            f *= delta
            if abs(delta - 1.0) <= _EPSILON:
                return front / f
        qassert.fail("no convergence in the incomplete beta function")


__all__ = ["BoostStudentT"]
