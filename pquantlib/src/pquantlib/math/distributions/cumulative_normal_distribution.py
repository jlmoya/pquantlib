"""Cumulative normal distribution function.

# C++ parity: ql/math/distributions/normaldistribution.hpp +
#             ql/math/distributions/normaldistribution.cpp (v1.44.1).

The C++ implementation uses ``errorFunction_(z*M_SQRT_2)`` and falls back to
an Abramowitz-Stegun asymptotic expansion (26.2.12) when the principal
result falls below ``1e-8``. The Python port mirrors the same dual-path
algorithm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pquantlib import qassert
from pquantlib.math.constants import M_SQRT2, M_SQRT_2, QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.boost_erf import erfc
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.error_function import ErrorFunction

_ERROR_FUNCTION = ErrorFunction()


@dataclass(frozen=True, slots=True)
class CumulativeNormalDistribution:
    """Cumulative normal CDF at ``x`` with mean ``average`` and stddev ``sigma``."""

    average: float = 0.0
    sigma: float = 1.0
    _gaussian: NormalDistribution = field(
        default_factory=lambda: NormalDistribution(0.0, 1.0),
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        qassert.require(self.sigma > 0.0, f"sigma must be greater than 0.0 ({self.sigma:g} not allowed)")

    def __call__(self, x: float) -> float:
        z = (x - self.average) / self.sigma
        # C++: 0.5 * (1 + erf(z * M_SQRT_2)) where M_SQRT_2 = 1/sqrt(2),
        # i.e. the standard CDF formula Phi(z) = 0.5*(1 + erf(z/sqrt(2))).
        result = 0.5 * (1.0 + _ERROR_FUNCTION(z * M_SQRT_2))
        if result <= 1e-8:
            # Abramowitz-Stegun (26.2.12) asymptotic expansion for very
            # negative z. Mirrors C++ loop verbatim.
            zsqr = z * z
            sum_ = 1.0
            i = 1.0
            g = 1.0
            a = QL_MAX_REAL
            lasta = a
            while True:
                lasta = a
                x_ = (4.0 * i - 3.0) / zsqr
                y_ = x_ * ((4.0 * i - 1.0) / zsqr)
                a = g * (x_ - y_)
                sum_ -= a
                g *= y_
                i += 1.0
                a = math.fabs(a)
                if lasta <= a or a < math.fabs(sum_ * QL_EPSILON):
                    break
            result = -self._gaussian(z) / z * sum_
        return result

    def derivative(self, x: float) -> float:
        """First derivative: ``gaussian((x - average)/sigma) / sigma``."""
        xn = (x - self.average) / self.sigma
        return self._gaussian(xn) / self.sigma


@dataclass(frozen=True, slots=True)
class MaddockCumulativeNormal:
    """Normal CDF as Boost computes it, without the asymptotic fallback.

    # C++ parity: ``class MaddockCumulativeNormal`` —
    # normaldistribution.hpp:274-283, normaldistribution.cpp:188-200.

    Distinct from :class:`CumulativeNormalDistribution` above, which switches
    to an Abramowitz-Stegun asymptotic expansion once the principal result
    drops below 1e-8 and therefore returns *different* numbers in the far left
    tail. Keeping both is the point: C++ has both, and callers pick.
    """

    average: float = 0.0
    sigma: float = 1.0

    def __post_init__(self) -> None:
        qassert.require(self.sigma > 0.0, f"sigma must be greater than 0.0 ({self.sigma:g} not allowed)")

    def __call__(self, x: float) -> float:
        # Boost refuses NaN
        qassert.require(not math.isnan(x), "random variate x is NaN")
        if math.isinf(x):
            return 0.0 if x < 0.0 else 1.0
        return erfc(-((x - self.average) / (self.sigma * M_SQRT2))) / 2.0
