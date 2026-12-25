# (C) Copyright John Maddock 2006.
# (C) Copyright Paul A. Bristow 2006, 2012, 2017.
# (C) Copyright Thomas Mang 2012.
#
# Python port of boost/math/distributions/students_t.hpp.
# Use, modification and distribution are subject to the Boost Software License, Version 1.0. The licence text is in
# LICENSE.TXT and at http://www.boost.org/LICENSE_1_0.txt
"""Boost's Student's t distribution.

C++ QuantLib takes it from Boost where it needs more accuracy than its own ``CumulativeStudentDistribution`` and
``InverseCumulativeStudent`` have.
"""

from __future__ import annotations

import math
import sys
from typing import Final, final

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.distributions.boost_gamma import beta

_EPSILON: Final = sys.float_info.epsilon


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
        q = 1.0 - p if p > 0.5 else p
        # The logarithm of the tail is concave in the logarithm of x, so Newton's method converges from any point below.
        x = (0.5 - q) / self._peak
        for _ in range(200):
            t = self._tail(x)
            # at most a factor e at once, so that the tail does not vanish
            change = min((ieee.log(t) - ieee.log(q)) * t / (x * self.pdf(x)), 1.0)
            x *= ieee.exp(change)
            if abs(change) < 1.0e-9:
                return x if p > 0.5 else -x
        qassert.fail("no convergence in the quantile of Student's t distribution")

    def _tail(self, x: float) -> float:
        """Probability of a value above x, for x from zero on."""
        x2 = x * x
        if x2 < 3.0:
            return 0.5 - 0.5 * self._incomplete_beta(0.5, self._df / 2.0, x2 / (self._df + x2), x2)
        return 0.5 * self._incomplete_beta(self._df / 2.0, 0.5, self._df / (self._df + x2), x2)

    def _incomplete_beta(self, a: float, b: float, z: float, x2: float) -> float:
        """Regularized incomplete beta function at z or 1 - z = x2 / (df + x2), by its continued fraction."""
        if z == 0.0:
            return 0.0
        df = self._df
        power = ieee.exp(-0.5 * df * ieee.log1p(x2 / df))
        front = power * ieee.sqrt(x2 / (df + x2)) * self._peak * ieee.sqrt(df) / a
        c = 1.0
        d = 1.0 / (1.0 - (a + b) * z / (a + 1.0))
        f = d
        for m in range(1, 100000):
            even = m * (b - m) * z / ((a + 2 * m - 1.0) * (a + 2 * m))
            d = 1.0 / (1.0 + even * d)
            c = 1.0 + even / c
            f *= d * c
            odd = -(a + m) * (a + b + m) * z / ((a + 2 * m) * (a + 2 * m + 1.0))
            d = 1.0 / (1.0 + odd * d)
            c = 1.0 + odd / c
            delta = d * c
            f *= delta
            if abs(delta - 1.0) <= 4.0 * _EPSILON:
                return front * f
        qassert.fail("no convergence in the incomplete beta function")


__all__ = ["BoostStudentT"]
