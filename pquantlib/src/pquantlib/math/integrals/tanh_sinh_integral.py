"""Tanh-sinh quadrature for holomorphic integrands, also on infinite intervals.

# C++ parity: ql/math/integrals/tanhsinhintegral.hpp (v1.44.1).

C++ wraps ``boost::math::quadrature::tanh_sinh``. This module follows Boost's
algorithm, with the same nodes and the same stopping rule, so that the value,
the error estimate and the number of evaluations agree.

As in Boost an upper limit of ``QL_MAX_REAL`` or more counts as infinite, and
so does a lower limit of ``-QL_MAX_REAL`` or less. The algorithm knows each
node together with its distance to the nearer end of the interval, so an
integrand may be singular at an end.
"""

#  Copyright Nick Thompson, 2017
#  The algorithm is Boost's boost/math/quadrature/tanh_sinh.hpp and boost/math/quadrature/detail/tanh_sinh_detail.hpp.
#  Use, modification and distribution are subject to the
#  Boost Software License, Version 1.0. (See
#  http://www.boost.org/LICENSE_1_0.txt)

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from decimal import Decimal, localcontext
from functools import lru_cache
from typing import Final

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.constants import M_PI_2, QL_EPSILON, QL_MAX_REAL
from pquantlib.math.integrals.integrator import Integrator, RealFunction

# C++ ``Null<Size>()`` — ql/utilities/null.hpp yields
# ``std::numeric_limits<int>::max()``.
_NULL_SIZE: Final[int] = 2147483647

_MIN_VALUE: Final[float] = sys.float_info.min
_ROOT_EPSILON: Final[float] = ieee.sqrt(QL_EPSILON)

# ``std::sqrt(std::numeric_limits<Real>::epsilon())`` — the C++ default
# relative tolerance for both DE integrators.
DEFAULT_REL_TOLERANCE: Final[float] = _ROOT_EPSILON

# The nodes lie at multiples of 2^-row on the t axis, from 0 to this.
_T_MAX: Final[int] = 6
# Boost has these rows as tables and computes the others on demand.
_TABLE_ROWS: Final[int] = 8
_HALF_PI: Final[Decimal] = Decimal("1.5707963267948966192313216916397514420986")
# From this t on a node is stored as its complement, x - 1, which is negative.
_T_CROSSOVER: Final[float] = ieee.log(
    (ieee.sqrt(ieee.log(3.0) * ieee.log(3.0) + math.pi * math.pi) + ieee.log(3.0)) / math.pi
)

#: An integrand on (-1, 1): the point, and its signed distance to the nearer end.
type _UnitFunction = Callable[[float, float], float]


class _Row:
    """The nodes that a level adds, ordered from the centre to the end, with their weights."""

    __slots__ = ("abscissas", "first_complement", "weights")

    def __init__(self, abscissas: list[float], weights: list[float], first_complement: int) -> None:
        self.abscissas = abscissas
        self.weights = weights
        self.first_complement = first_complement


def _tabulated_node(t: float) -> tuple[float, float]:
    """Abscissa and weight with 18 digits, as in the tables of Boost."""
    with localcontext() as context:
        context.prec = 40
        e = Decimal(t).exp()
        square = (_HALF_PI * (e - 1 / e)).exp()
        complement = 2 / (square + 1)
        # 1 / cosh(u)**2 is (1 - tanh(u)) * (1 + tanh(u))
        weight = _HALF_PI * (e + 1 / e) / 2 * complement * (2 - complement)
        abscissa = 1 - complement if t < _T_CROSSOVER else -complement
        context.prec = 18
        return float(+abscissa), float(+weight)


def _computed_node(t: float) -> tuple[float, float]:
    """The same in double precision, tanh_sinh_detail.hpp:154-180."""
    u = M_PI_2 * ieee.sinh(t)
    cosh_u = ieee.cosh(u)
    weight = M_PI_2 * ieee.cosh(t) / (cosh_u * cosh_u)
    return math.tanh(u) if t < _T_CROSSOVER else -1.0 / (ieee.exp(u) * cosh_u), weight


@lru_cache(maxsize=32)
def _full_row(row: int) -> _Row:
    h = 1.0 / (1 << row)
    ts = [float(i) for i in range(_T_MAX + 1)] if row == 0 else [(2 * i + 1) * h for i in range(_T_MAX << (row - 1))]
    nodes = [(_tabulated_node if row < _TABLE_ROWS else _computed_node)(t) for t in ts]
    return _Row([x for x, _ in nodes], [w for _, w in nodes], sum(1 for t in ts if t < _T_CROSSOVER))


@lru_cache(maxsize=64)
def _row(row: int, min_complement: float) -> _Row:
    """A row without the nodes that are closer to the end than ``min_complement``.

    # C++ parity: ``prune_to_min_complement``, tanh_sinh_detail.hpp:855-875.
    """
    full = _full_row(row)
    if not min_complement > _MIN_VALUE * 4 or row >= _TABLE_ROWS:
        return full
    # std::lower_bound with the comparison |a| > |b|
    first, length = 0, len(full.abscissas)
    while length > 0:
        half = length // 2
        if abs(full.abscissas[first + half]) > abs(min_complement):
            first += half + 1
            length -= half + 1
        else:
            length = half
    return _Row(full.abscissas[:first], full.weights[:first], full.first_complement)


def _fail(message: str) -> None:
    qassert.fail("Error in function tanh_sinh<double>::integrate: " + message)


_NOWHERE_FINITE: Final[str] = (
    "The tanh_sinh quadrature found your function to be non-finite everywhere! "
    "Please check your function for singularities."
)


def _integrate_unit(  # noqa: PLR0915  (one function in boost, too)
    f: _UnitFunction,
    left_min_complement: float,
    right_min_complement: float,
    tolerance: float,
    rows: Callable[[int], _Row],
    max_refinements: int,
) -> tuple[float, float]:
    """The integral over (-1, 1) and its error estimate.

    # C++ parity: ``tanh_sinh_detail::integrate``, tanh_sinh_detail.hpp:201-556.
    """

    def left(xc: float) -> float:
        return f(-1.0 - xc, xc)

    def right(xc: float) -> float:
        return f(1.0 + xc, -xc)

    xs, ws = rows(0).abscissas, rows(0).weights
    i0 = M_PI_2 * f(0.0, 1.0)
    l1_i0 = abs(i0)

    # The logical indexes of the outermost nodes on both sides.
    max_left = max_right = len(xs) - 1
    while max_left > 1 and abs(xs[max_left]) < left_min_complement:
        max_left -= 1
    while max_right > 1 and abs(xs[max_right]) < right_min_complement:
        max_right -= 1

    # Leave out nodes where the integrand is not finite, and then those whose share is negligible.
    yp, ym = left(xs[max_left]), right(xs[max_right])
    tail_tolerance = max(QL_EPSILON, tolerance * tolerance)
    while max_left and not math.isfinite(yp):
        max_left -= 1
        yp = left(xs[max_left])
    while max_left > 1 and not abs(yp * ws[max_left]) > abs(l1_i0 * tail_tolerance):
        max_left -= 1
        yp = left(xs[max_left])
    while max_right and not math.isfinite(ym):
        max_right -= 1
        ym = right(xs[max_right])
    while max_right > 1 and not abs(ym * ws[max_right]) > abs(l1_i0 * tail_tolerance):
        max_right -= 1
        ym = right(xs[max_right])
    if max_left == 0 or max_right == 0:
        _fail(_NOWHERE_FINITE)

    i0 += yp * ws[max_left] + ym * ws[max_right]
    l1_i0 += abs(yp * ws[max_left]) + abs(ym * ws[max_right])
    for i in range(1, len(xs)):
        if i >= max_right and i >= max_left:
            break
        xc, w = xs[i], ws[i]
        x = 1.0 + xc
        yp = f(x, -xc) if i < max_right else 0.0
        ym = f(-x, xc) if i < max_left else 0.0
        i0 += (yp + ym) * w
        l1_i0 += (abs(yp) + abs(ym)) * w

    k = 1
    i1, l1_i1 = i0, l1_i0
    error = 0.0
    h = 1.0
    # how many times the error has grown
    thrash_count = 0
    while k < max(4, max_refinements):
        i0, l1_i0 = i1, l1_i1
        i1, l1_i1 = 0.5 * i0, 0.5 * l1_i0
        h *= 0.5
        row = rows(k)
        xs, ws = row.abscissas, row.weights

        # A row has the odd positions only. One node further out than before may be within the bounds.
        left_index, right_index = max_left - 1, max_right - 1
        max_left *= 2
        max_right *= 2
        if len(xs) > left_index + 1 and abs(xs[left_index + 1]) > left_min_complement:
            max_left += 1
            left_index += 1
        if len(xs) > right_index + 1 and abs(xs[right_index + 1]) > right_min_complement:
            max_right += 1
            right_index += 1

        while True:
            yp = left(xs[left_index])
            if math.isfinite(yp):
                break
            if max_left <= 2:
                _fail(_NOWHERE_FINITE)
            max_left -= 2
            left_index -= 1
            if not xs[left_index] < 0.0:
                break
        truncate_left = abs(l1_i1 * tail_tolerance) > abs(yp * ws[left_index])
        while True:
            ym = right(xs[right_index])
            if math.isfinite(ym):
                break
            if max_right <= 2:
                _fail(_NOWHERE_FINITE)
            max_right -= 2
            right_index -= 1
            if not xs[right_index] < 0.0:
                break
        truncate_right = abs(l1_i1 * tail_tolerance) > abs(ym * ws[right_index])

        total = yp * ws[left_index] + ym * ws[right_index]
        abs_total = abs(yp * ws[left_index]) + abs(ym * ws[right_index])
        # The error of cutting the interval off is taken as the share of the two outermost nodes.
        endpoint_error = abs_total
        for j in range(min(len(ws), max(left_index, right_index))):
            w = ws[j]
            if j >= row.first_complement:
                xc = xs[j]
                x = 1.0 + xc
            else:
                x = xs[j]
                xc = x - 1.0
            yp = 0.0 if j >= right_index else f(x, -xc)
            ym = 0.0 if j >= left_index else f(-x, xc)
            total += (yp + ym) * w
            abs_total += (abs(yp) + abs(ym)) * w
        i1 += total * h
        l1_i1 += abs_total * h

        k += 1
        last_error = error
        error = abs(i0 - i1)
        if not math.isfinite(i1):
            _fail(
                f"The tanh_sinh quadrature evaluated your function at a singular point and got {i1:.17g}. "
                "Please narrow the bounds of integration or check your function for singularities."
            )

        if error * 1.5 > last_error and k > 4:
            thrash_count += 1
            if (
                (thrash_count > 1 and last_error < 1e-3)
                or thrash_count > 2
                or last_error < _ROOT_EPSILON
                or abs(ieee.divide(endpoint_error, total)) > error
            ):
                # keep the result from before the error began to grow
                return i0, last_error + endpoint_error

        if error <= abs(tolerance * l1_i1) and k >= 4:
            # If the interval was narrowed because of values that are not finite, the integrand must not grow there.
            for index, least, side in ((left_index, left_min_complement, left), (right_index, right_min_complement, right)):
                if index and index < len(xs) - 1 and abs(xs[index + 1]) > least:
                    last = side(xs[index]) * ws[index]
                    before = side(xs[index - 1]) * ws[index - 1]
                    if abs(last) > abs(before):
                        _fail(
                            f"The tanh_sinh quadrature evaluated your function at a singular point and got {i1:.17g}. "
                            "Integration bounds were automatically narrowed, but the integral was found to be "
                            "increasing at the new endpoint.  Please check your function, and consider providing "
                            "a 2-argument functor."
                        )
            return i1, error + endpoint_error

        if truncate_left and max_left > 1:
            max_left -= 1
        if truncate_right and max_right > 1:
            max_right -= 1
    return i1, error


class TanhSinhIntegral(Integrator):
    """Double-exponential quadrature.

    # C++ parity: tanhsinhintegral.hpp:44-77.

    :param rel_tolerance: compared with the error estimate relative to the L1 norm of the integral.
    :param max_refinements: number of the last level.
    :param min_complement: nodes closer to the ends of (-1, 1) than this are not used.
    """

    __slots__ = ("_max_refinements", "_min_complement", "_rel_tolerance")

    def __init__(
        self,
        rel_tolerance: float = DEFAULT_REL_TOLERANCE,
        max_refinements: int = 15,
        min_complement: float = _MIN_VALUE * 4,
    ) -> None:
        # C++ parity: Integrator(QL_MAX_REAL, Null<Size>()).
        super().__init__(QL_MAX_REAL, _NULL_SIZE)
        self._rel_tolerance: float = rel_tolerance
        self._max_refinements: int = max(max_refinements, _TABLE_ROWS - 1)
        self._min_complement: float = min_complement

    def rel_tolerance(self) -> float:
        """The relative tolerance the stopping rule uses."""
        return self._rel_tolerance

    def _integrate(self, f: RealFunction, a: float, b: float) -> float:
        # C++ parity: tanhsinhintegral.hpp:57-70 and boost's tanh_sinh.hpp:57-225.
        qassert.require(
            not math.isnan(a) and not math.isnan(b),
            "Error in function tanh_sinh<double>::integrate: "
            "The domain of integration is not sensible; please check the bounds.",
        )

        def counted(x: float) -> float:
            self._increase_number_of_evaluations(1)
            return f(x)

        limit = ieee.sqrt(_MIN_VALUE) * 4
        if a <= -QL_MAX_REAL and b >= QL_MAX_REAL:
            value, error = self._unit(_whole_line(counted), limit, limit)
            scale = 1.0
        elif b >= QL_MAX_REAL:
            value, error = self._unit(_half_line(counted, a), limit, _MIN_VALUE)
            scale = 2.0
        elif a <= -QL_MAX_REAL:
            value, error = self._unit(_half_line(lambda x: counted(b - x), 0.0), limit, _MIN_VALUE)
            scale = 2.0
        else:
            scale = (b - a) * 0.5
            value, error = self._unit(*_finite(counted, a, b, scale))
        self._set_absolute_error(error * scale)
        return scale * value

    def _unit(self, u: _UnitFunction, left: float, right: float) -> tuple[float, float]:
        def rows(k: int) -> _Row:
            return _row(k, self._min_complement)

        return _integrate_unit(u, left, right, self._rel_tolerance, rows, self._max_refinements)


def _whole_line(f: Callable[[float], float]) -> _UnitFunction:
    def u(t: float, tc: float) -> float:
        square = t * t
        if t > 0.5:
            inverse = ieee.divide(1.0, (2.0 - tc) * tc)
        elif t < -0.5:
            inverse = ieee.divide(1.0, (2.0 + tc) * -tc)
        else:
            inverse = 1.0 / (1.0 - square)
        return f(t * inverse) * (1.0 + square) * inverse * inverse

    return u


def _half_line(f: Callable[[float], float], a: float) -> _UnitFunction:
    """The integrand over (a, inf), without the factor 2."""

    def u(t: float, tc: float) -> float:
        z = 1.0 / (t + 1.0) if t > -0.5 else ieee.divide(-1.0, tc)
        argument = 2.0 * z + a - 1.0 if t < 0.5 else a + tc / (2.0 - tc)
        return f(argument) * z * z

    return u


def _finite(f: Callable[[float], float], a: float, b: float, half: float) -> tuple[_UnitFunction, float, float]:
    """The integrand over (a, b) without the factor ``half``, and the least distances to both ends."""
    middle = (a + b) * 0.5
    a_over_half, b_over_half = a / half, b / half
    small_left, small_right = abs(a) < 0.5, abs(b) < 0.5
    least = max(_MIN_VALUE, math.nextafter(_MIN_VALUE / half, math.inf))
    left = max(math.nextafter(a_over_half, math.inf) - a_over_half, least)
    right = max(b_over_half - math.nextafter(b_over_half, -math.inf), least)

    def u(z: float, zc: float) -> float:
        if z < -0.5:
            return f(half * (a_over_half - zc) if small_left else a - half * zc)
        if z > 0.5:
            return f(half * (b_over_half - zc) if small_right else b - half * zc)
        return f(middle + half * z)

    return u, left, right


__all__ = ["DEFAULT_REL_TOLERANCE", "TanhSinhIntegral"]
