# (C) Copyright John Maddock 2008.
#
# Python port of boost/math/distributions/non_central_chi_squared.hpp.
# Use, modification and distribution are subject to the Boost Software License, Version 1.0. The licence text is in
# LICENSE.TXT and at http://www.boost.org/LICENSE_1_0.txt
"""Boost's non-central chi-squared distribution.

C++ QuantLib takes it from Boost where it needs more accuracy than its own
``NonCentralCumulativeChiSquareDistribution`` has.
"""

from __future__ import annotations

import math
import sys
from typing import Final, final

from pquantlib import qassert
from pquantlib.math.distributions.boost_gamma import gamma_p, gamma_p_derivative, gamma_p_inv, gamma_q, tgamma
from pquantlib.math.distributions.boost_root_finding import generic_quantile

_EPSILON: Final = sys.float_info.epsilon
_MAX_TERMS: Final = 1000000
# Boost check_non_centrality converts LLONG_MAX to double before subtracting
# the default 200 root iterations. Both operations round to 2**63.
_MAX_NCP: Final = float((1 << 63) - 1) - 200
_CONSTRUCTOR_ERROR: Final = (
    "Error in function boost::math::non_central_chi_squared_distribution<double>::"
    "non_central_chi_squared_distribution(double,double): "
)


def _check_convergence(terms: int) -> None:
    qassert.require(terms < _MAX_TERMS, "no convergence in the non-central chi-squared distribution")


@final
class BoostNonCentralChiSquared:
    """``boost::math::non_central_chi_squared_distribution``.

    Args:
        df: degrees of freedom.
        ncp: non-centrality.
    """

    __slots__ = ("_k", "_l")

    def __init__(self, df: float, ncp: float) -> None:
        if not 0.0 < df < math.inf:
            if df == math.inf:
                qassert.fail(_CONSTRUCTOR_ERROR + "Degrees of freedom argument is inf, but must be > 0 !")
            qassert.fail("degrees of freedom must be positive")
        if not 0.0 <= ncp <= _MAX_NCP:
            if ncp > _MAX_NCP:
                qassert.fail(
                    _CONSTRUCTOR_ERROR
                    + f"Non centrality parameter is {ncp:.17g}, but must be > 0, and a countable value such that x+1 != x"
                )
            qassert.fail("non-centrality must not be negative")
        self._k: float = df
        self._l: float = ncp

    def cdf(self, x: float) -> float:
        """Probability of a value up to x."""
        return self._cdf(x, False)

    def complement(self, x: float) -> float:
        """Probability of a value above x."""
        return self._cdf(x, True)

    def pdf(self, x: float) -> float:
        """Density at x."""
        qassert.require(x >= 0.0, "argument of the chi-squared distribution must not be negative")
        if self._l == 0.0:
            return gamma_p_derivative(0.5 * self._k, 0.5 * x) / 2.0
        if x == 0.0:
            return 0.0
        x2 = 0.5 * x
        k2 = 0.5 * self._k
        l2 = 0.5 * self._l
        mode = int(l2)
        largest = gamma_p_derivative(mode + 1.0, l2) * gamma_p_derivative(k2 + mode, x2)
        if largest == 0.0:
            return 0.0
        total = 0.0
        term = largest
        i = mode
        while True:
            total += term
            if term / total < _EPSILON:
                break
            _check_convergence(i - mode)
            term *= l2 * x2 / ((i + 1) * (k2 + i))
            i += 1
        term = largest
        for i in range(mode - 1, -1, -1):
            term *= (i + 1) * (k2 + i) / (l2 * x2)
            total += term
            if term / total < _EPSILON:
                break
        return total / 2.0

    def quantile(self, p: float) -> float:
        """The x for which ``cdf(x)`` is p."""
        qassert.require(0.0 <= p < 1.0, "probability must be between zero and one")
        return 0.0 if p == 0.0 else generic_quantile(self.cdf, p, self._first_guess(p))

    def _first_guess(self, p: float) -> float:
        """Pearson's approximation, or Luu's asymptotic expansion for very small values."""
        k, ncp = self._k, self._l
        c = (k + 3.0 * ncp) / (k + 2.0 * ncp)
        guess = -(ncp * ncp) / (k + 3.0 * ncp) + c * (2.0 * gamma_p_inv(0.5 * (k + 2.0 * ncp) / (c * c), p))
        if guess >= 0.005:
            return guess
        try:
            factor = math.pow(2.0, k / 2.0 - 1.0) * math.exp(ncp / 2.0) * p * k * tgamma(k / 2.0)
            return max(math.pow(factor, 2.0 / k), sys.float_info.min)
        except OverflowError:
            qassert.fail("no starting value for the quantile of the chi-squared distribution")

    def _cdf(self, x: float, upper: bool) -> float:
        qassert.require(x >= 0.0, "argument of the chi-squared distribution must not be negative")
        if self._l == 0.0:
            return gamma_q(0.5 * self._k, 0.5 * x) if upper else gamma_p(0.5 * self._k, 0.5 * x)
        if x == 0.0:
            return 1.0 if upper else 0.0
        if x == math.inf:
            return 0.0 if upper else 1.0
        if x > self._k + self._l:
            return self._upper_sum(x, 0.0) if upper else -self._upper_sum(x, -1.0)
        start = -1.0 if upper else 0.0
        total = self._ding(x, start) if self._l < 200.0 else self._lower_sum(x, start)
        return -total if upper else total

    def _upper_sum(self, x: float, start: float) -> float:
        """Upper probability as a sum outwards from the largest Poisson weight."""
        lam = self._l / 2.0
        half_df = self._k / 2.0
        y = x / 2.0
        mode = math.floor(lam + 0.5)
        poisson = gamma_p_derivative(1.0 + mode, lam)
        poisson_back = poisson * mode / lam
        gamma = gamma_q(half_df + mode, y)
        x1 = gamma_p_derivative(half_df + 1.0 + mode, y)
        x1_back = x1 * (half_df + mode) / y
        gamma_back = gamma - x1_back
        total = start
        i = mode
        while True:
            term = poisson * gamma
            total += term
            poisson *= lam / (i + 1)
            gamma += x1
            x1 *= y / (half_df + i + 1)
            if (total == 0.0 or abs(term / total) < _EPSILON) and term >= poisson * gamma:
                break
            _check_convergence(i - mode)
            i += 1
        for i in range(mode - 1, -1, -1):
            term = poisson_back * gamma_back
            total += term
            poisson_back *= i / lam
            x1_back *= (half_df + i) / y
            gamma_back -= x1_back
            if total == 0.0 or abs(term / total) < _EPSILON:
                break
        return total

    def _ding(self, x: float, start: float) -> float:
        """Lower probability by Ding's method."""
        t = gamma_p_derivative(self._k / 2.0 + 1.0, x / 2.0)
        lam = self._l / 2.0
        v = math.exp(-lam)
        u = v
        total = start + t * v
        if total == 0.0:
            return total
        term = 0.0
        i = 1
        while True:
            t = t * x / (self._k + 2.0 * i)
            u = u * lam / i
            v += u
            last = term
            term = v * t
            total += term
            if abs(term / total) < _EPSILON and term <= last:
                return total
            _check_convergence(i)
            i += 1

    def _lower_sum(self, y: float, start: float) -> float:
        """Lower probability by the method of Benton and Krishnamoorthy, for a large non-centrality."""
        x = y / 2.0
        half_ncp = self._l / 2.0
        mode = math.floor(half_ncp + 0.5)
        a = self._k / 2.0 + mode
        gamma = gamma_p(a, x)
        gamma_back = gamma
        poisson = gamma_p_derivative(mode + 1.0, half_ncp)
        poisson_back = poisson
        x1 = gamma_p_derivative(a, x)
        x1_back = x1 * x / a
        total = start + poisson * gamma
        if total == 0.0:
            return total
        term = 0.0
        for i in range(1, mode + 1):
            x1_back *= (a - i + 1.0) / x
            gamma_back += x1_back
            poisson_back = poisson_back * (mode - i + 1) / half_ncp
            last = term
            term = gamma_back * poisson_back
            total += term
            if abs(term / total) < _EPSILON and term <= last:
                break
        i = 1
        while True:
            x1 = x1 * x / (a + i - 1.0)
            gamma -= x1
            poisson = poisson * half_ncp / (mode + i)
            term = poisson * gamma
            total += term
            if abs(term / total) <= _EPSILON:
                return total
            _check_convergence(i)
            i += 1


__all__ = ["BoostNonCentralChiSquared"]
