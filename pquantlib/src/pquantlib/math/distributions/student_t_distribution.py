"""Student's t-distribution — density, cumulative and inverse cumulative.

# C++ parity: ql/math/distributions/studenttdistribution.{hpp,cpp} (v1.44.1).

Not ``scipy.stats.t``. The C++ density is built from *QuantLib's* Lanczos
``GammaFunction.logValue`` and the C++ CDF from *QuantLib's* continued-fraction
regularized incomplete Beta; both carry the accuracy of those approximations,
which is not the accuracy of scipy's. The inverse is Boost's quantile.
"""

from __future__ import annotations

import math
import warnings
from functools import lru_cache

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.beta import incomplete_beta_function
from pquantlib.math.closeness import close_enough
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.boost_student_t import BoostStudentT
from pquantlib.math.distributions.gamma_function import GammaFunction


class StudentDistribution:
    """Student-t probability density with ``n`` degrees of freedom.

    # C++ parity: ``class StudentDistribution`` —
    # studenttdistribution.hpp:41-49, studenttdistribution.cpp:29-37.
    """

    __slots__ = ("_n",)

    def __init__(self, n: int) -> None:
        qassert.require(n > 0, "invalid parameter for t-distribution")
        self._n: int = n

    def __call__(self, x: float) -> float:
        # C++ parity: studenttdistribution.cpp:30-36 — evaluated in exactly
        # this grouping: g1 / (g2 * power * sqrt(pi * n)).
        g = GammaFunction()
        n = self._n
        g1 = ieee.exp(g.log_value(0.5 * (n + 1)))
        g2 = ieee.exp(g.log_value(0.5 * n))

        power = ieee.power(1.0 + x * x / n, 0.5 * (n + 1))

        return g1 / (g2 * power * ieee.sqrt(math.pi * n))


class CumulativeStudentDistribution:
    """Student-t cumulative distribution with ``n`` degrees of freedom.

    # C++ parity: ``class CumulativeStudentDistribution`` —
    # studenttdistribution.hpp:63-71, studenttdistribution.cpp:39-45.
    """

    __slots__ = ("_n",)

    def __init__(self, n: int) -> None:
        qassert.require(n > 0, "invalid parameter for t-distribution")
        self._n: int = n

    def __call__(self, x: float) -> float:
        # C++ parity: studenttdistribution.cpp:40-44. The difference
        # ``I(1; n/2, 1/2) - I(xx; n/2, 1/2)`` is written out rather than
        # simplified to ``1 - I(xx)``: the first term is not exactly 1 in
        # floating point and the port must not "clean it up".
        n = self._n
        xx = 1.0 * n / (x * x + n)
        sig = 1.0 if x > 0 else -1.0

        return 0.5 + 0.5 * sig * (
            incomplete_beta_function(0.5 * n, 0.5, 1.0) - incomplete_beta_function(0.5 * n, 0.5, xx)
        )


class InverseCumulativeStudent:
    """Inverse of the Student-t cumulative distribution, by Boost.

    # C++ parity: ``class InverseCumulativeStudent`` —
    # studenttdistribution.hpp:75-92, studenttdistribution.cpp:47-65.

    ``accuracy`` and ``max_iterations`` belong to the solver that C++ used before v1.44. They are deprecated and ignored.
    """

    __slots__ = ("_n",)

    def __init__(self, n: int, accuracy: float | None = None, max_iterations: int | None = None) -> None:
        if accuracy is not None or max_iterations is not None:
            warnings.warn("the solver parameters are no longer used", DeprecationWarning, stacklevel=2)
        qassert.require(n > 0, "invalid parameter for t-distribution")
        self._n: int = n

    def __call__(self, y: float) -> float:
        if y <= 0.0 or y >= 1.0:
            if close_enough(y, 1.0):
                return QL_MAX_REAL
            if abs(y) < QL_EPSILON:
                return -QL_MAX_REAL
            qassert.fail(f"InverseCumulativeStudent({y:g}) undefined: must be 0 < x < 1")
        return _boost_student_t(self._n).quantile(y)


@lru_cache(maxsize=64)
def _boost_student_t(n: int) -> BoostStudentT:
    return BoostStudentT(float(n))


__all__ = [
    "CumulativeStudentDistribution",
    "InverseCumulativeStudent",
    "StudentDistribution",
]
