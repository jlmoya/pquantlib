"""Exp-sinh quadrature for holomorphic integrands on a half-infinite interval.

# C++ parity: ql/math/integrals/expsinhintegral.hpp (v1.43).

C++ wraps ``boost::math::quadrature::exp_sinh``. This module follows Boost's
algorithm, with the same nodes and the same stopping rule, so that the value,
the error estimate and the number of evaluations agree.

As in Boost an upper limit of ``QL_MAX_REAL`` or more counts as infinite, and
so does a lower limit of ``-QL_MAX_REAL`` or less. Finite and doubly infinite
intervals are refused.
"""

#  Copyright Nick Thompson, 2017
#  The algorithm is Boost's boost/math/quadrature/detail/exp_sinh_detail.hpp.
#  Use, modification and distribution are subject to the
#  Boost Software License, Version 1.0. (See
#  http://www.boost.org/LICENSE_1_0.txt)

from __future__ import annotations

import math
from functools import lru_cache
from typing import Final

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.constants import M_PI_2, QL_MAX_REAL
from pquantlib.math.integrals.integrator import Integrator, RealFunction
from pquantlib.math.integrals.tanh_sinh_integral import DEFAULT_REL_TOLERANCE

# C++ ``Null<Size>()``.
_NULL_SIZE: Final[int] = 2147483647

_TWO_DIV_PI: Final[float] = 2.0 / math.pi
# First node on the t axis; Boost's value for double precision.
_T_MIN: Final[float] = -6.1640625
# Boost has these rows as tables. They reach further to the right than the rows it computes on demand.
_TABLE_ROWS: Final[int] = 8
_T_MAX_TABLE: Final[float] = ieee.log(
    2.0 * _TWO_DIV_PI * ieee.log(2.0 * _TWO_DIV_PI * ieee.sqrt(QL_MAX_REAL))
)


@lru_cache(maxsize=32)
def _row(row: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The abscissas and weights that a level adds to the levels before it."""
    h = 1.0 / (1 << row)
    t_max = _T_MAX_TABLE if row < _TABLE_ROWS else _T_MIN + 12.0
    stride = 1 if row == 0 else 2
    offset = 0 if row == 0 else 1
    abscissas: list[float] = []
    weights: list[float] = []
    t = _T_MIN
    while t + stride * h < t_max:
        t = _T_MIN + (stride * len(abscissas) + offset) * h
        x = ieee.exp(M_PI_2 * ieee.sinh(t))
        abscissas.append(x)
        weights.append(ieee.cosh(t) * M_PI_2 * x)
    return tuple(abscissas), tuple(weights)


class ExpSinhIntegral(Integrator):
    """Double-exponential quadrature over a half-infinite interval.

    # C++ parity: expsinhintegral.hpp:39-83.

    :param rel_tolerance: compared with the error estimate relative to the L1 norm of the integral.
    :param max_refinements: number of the last level.
    """

    __slots__ = ("_max_refinements", "_rel_tolerance")

    def __init__(
        self,
        rel_tolerance: float = DEFAULT_REL_TOLERANCE,
        max_refinements: int = 9,
    ) -> None:
        super().__init__(QL_MAX_REAL, _NULL_SIZE)
        self._rel_tolerance: float = rel_tolerance
        self._max_refinements: int = max_refinements

    def rel_tolerance(self) -> float:
        """The relative tolerance the stopping rule uses."""
        return self._rel_tolerance

    def integrate(self, f: RealFunction) -> float:
        """``int_0^inf f(x) dx``.

        # C++ parity: expsinhintegral.hpp:53-63.
        """
        self._set_number_of_evaluations(0)
        qassert.require(
            abs(self._rel_tolerance) <= 1.0,
            f"The tolerance provided ({self._rel_tolerance:g}) is unusually large",
        )
        return self._half_line(f)

    def _integrate(self, f: RealFunction, a: float, b: float) -> float:
        # C++ parity: expsinhintegral.hpp:66-78 and boost's exp_sinh.hpp.
        qassert.require(
            not math.isnan(a) and not math.isnan(b), "NaN supplied as one limit of integration"
        )
        infinite_below = a <= -QL_MAX_REAL
        infinite_above = b >= QL_MAX_REAL
        qassert.require(
            infinite_below != infinite_above,
            "exactly one limit must be infinite: exp_sinh is for half infinite integrals",
        )
        if infinite_below:
            return self._half_line(lambda t: f(b - t))
        return self._half_line(f if a == 0.0 else lambda t: f(t + a))

    def _half_line(self, f: RealFunction) -> float:  # noqa: PLR0915  (one function in boost, too)
        """# C++ parity: boost's ``exp_sinh_detail::integrate``."""
        evaluations = 0
        min_abscissa = 0.0
        max_abscissa = QL_MAX_REAL

        # two first estimates of the integral
        i0 = l1_i0 = 0.0
        for x, w in zip(*_row(0), strict=True):
            y = f(x)
            evaluations += 1
            last = i0
            i0 += y * w
            l1_i0 += abs(y) * w
            if last == i0 and i0 != 0.0:
                max_abscissa = x
                break

        xs, ws = _row(1)
        i1, l1_i1 = i0, l1_i0
        have_first = False
        first = 0
        for i, (x, w) in enumerate(zip(xs, ws, strict=True)):
            if not x < max_abscissa:
                break
            y = f(x)
            evaluations += 1
            last = i1
            i1 += y * w
            l1_i1 += abs(y) * w
            if not have_first and last == i1:
                # the sum did not change: leave out the nodes on the left from now on
                if i < len(xs) - 1 and xs[i + 1] > max_abscissa:
                    have_first = True
                else:
                    min_abscissa = x
                    first = i
            else:
                have_first = True

        if i0 == 0.0:
            # nothing found yet, look everywhere once more
            min_abscissa = 0.0
            max_abscissa = QL_MAX_REAL

        i1 *= 0.5
        l1_i1 *= 0.5
        error = abs(i0 - i1)

        for row in range(2, max(_TABLE_ROWS, self._max_refinements + 1)):
            i0 = i1
            i1 = 0.5 * i0
            l1_i1 = 0.5 * l1_i1
            xs, ws = _row(row)
            first = 0 if first == 0 else 2 * first - 1
            j = first
            while xs[j] < min_abscissa:
                j += 1
            total = abs_total = 0.0
            while j < len(xs) and xs[j] < max_abscissa:
                y = f(xs[j])
                evaluations += 1
                total += y * ws[j]
                abs_total += abs(y) * ws[j]
                j += 1
            h = 1.0 / (1 << row)
            i1 += total * h
            l1_i1 += abs_total * h
            error = abs(i0 - i1)
            qassert.require(
                math.isfinite(l1_i1),
                f"The exp_sinh quadrature evaluated your function at a singular point and returned {l1_i1:g}",
            )
            if error <= self._rel_tolerance * l1_i1:
                break

        self._increase_number_of_evaluations(evaluations)
        self._set_absolute_error(error)
        return i1


__all__ = ["ExpSinhIntegral"]
