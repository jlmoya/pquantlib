"""Bivariate cumulative Student t-distribution (Dunnett & Sobel 1954).

# C++ parity: ql/math/distributions/bivariatestudenttdistribution.{hpp,cpp}
#             (v1.44.1).

The even-``n`` and odd-``n`` cases are structurally different closed forms —
equations (10) and (11) of the paper — not two limits of one expression, so
both branches are transcribed. The ``arctan`` helper is *not* ``math.atan2``:
C++ shifts the principal value into ``[0, 2*pi)``, and the shift changes the
answer wherever the argument lands in the third or fourth quadrant.
"""

from __future__ import annotations

import math
from typing import Final

from pquantlib import qassert
from pquantlib.math import ieee

# C++ parity: bivariatestudenttdistribution.cpp:24 — the guard below which
# f_x collapses to 0 (the |rho| == 1 limit).
_EPSILON: Final[float] = 1.0e-8
_M_TWOPI: Final[float] = 2.0 * math.pi


def _sign(val: float) -> float:
    # C++ parity: bivariatestudenttdistribution.cpp:26-29.
    if val == 0.0:
        return 0.0
    return -1.0 if val < 0.0 else 1.0


def _arctan(x: float, y: float) -> float:
    """``atan2`` shifted into ``[0, 2*pi)``.

    # C++ parity: bivariatestudenttdistribution.cpp:34-37.
    """
    res = math.atan2(x, y)
    return res if res >= 0.0 else res + 2 * math.pi


def _f_x(m: float, h: float, k: float, rho: float) -> float:
    """Function ``x(m, h, k)`` from the top of page 155.

    # C++ parity: bivariatestudenttdistribution.cpp:40-47.
    """
    un_cor = 1 - rho * rho
    sub = ieee.power(h - rho * k, 2)
    denom = sub + un_cor * (m + k * k)
    if denom < _EPSILON:
        return 0.0  # limit case for rho = +/-1.0
    return sub / (sub + un_cor * (m + k * k))


type _Factors = list[tuple[float, float]]
"""For each j of a loop: the factor of ``f_j`` and the one of ``dgj``."""


def _factors(n: int) -> _Factors:
    if n % 2 == 0:
        return [((j - 1.5) / (j - 1), (j - 2) / (2 * j - 3)) for j in range(3, n // 2 + 1)]
    return [((j - 1) / (j - 0.5), (2 * j - 3) / (j - 1)) for j in range(2, (n - 1) // 2 + 1)]


def _sum(total: float, f_j: float, g_j: float, dgj: float, div: float, mult: float, factors: _Factors) -> float:
    """``total`` and the terms of the rest of the j's."""
    for f_factor, g_factor in factors:
        f_j *= f_factor / div
        dgj *= g_factor * mult
        g_j += dgj
        total += f_j * g_j
    return total


def _even_sum(x: float, sgn: float, div: float, n: int, factors: _Factors) -> float:
    """The sum in the second and in the third line of equation (10)."""
    gj_m = sgn * 2 / math.pi  # multiplier for g_j
    # initializations for j = 1:
    f_j = ieee.sqrt(math.pi / div)
    g_j = 1 + gj_m * _arctan(ieee.sqrt(x), ieee.sqrt(1 - x))
    total = f_j * g_j
    if n < 4:
        return total
    # different formulas for j = 2:
    f_j *= 0.5 / div
    dgj = gj_m * ieee.sqrt(x * (1 - x))
    g_j += dgj
    total += f_j * g_j
    return _sum(total, f_j, g_j, dgj, div, 2 * (1 - x), factors)


def _odd_sum(x: float, sgn: float, div: float, factors: _Factors) -> float:
    """The sum in the second and in the third line of equation (11)."""
    # initializations for j = 1:
    f_j = 2 / ieee.sqrt(math.pi) / div
    dgj = sgn * ieee.sqrt(x)
    g_j = 1 + dgj
    return _sum(f_j * g_j, f_j, g_j, dgj, div, (1 - x) / 2, factors)


def _p_n(h: float, k: float, n: int, rho: float, factors: _Factors) -> float:
    """The bivariate Student-t CDF itself.

    # C++ parity: ``P_n`` — bivariatestudenttdistribution.cpp:50-160.
    """
    un_cor = 1.0 - rho * rho

    div = 4 * ieee.sqrt(n * math.pi)
    x_hk = _f_x(n, h, k, rho)
    x_kh = _f_x(n, k, h, rho)
    div_h = 1 + h * h / n
    div_k = 1 + k * k / n
    sgn_hk = _sign(h - rho * k)
    sgn_kh = _sign(k - rho * h)

    if n % 2 == 0:
        # n is even, equation (10).
        res = _arctan(ieee.sqrt(un_cor), -rho) / _M_TWOPI
        res += k / div * _even_sum(x_hk, sgn_hk, div_k, n, factors)
        res += h / div * _even_sum(x_kh, sgn_kh, div_h, n, factors)
        return res

    # n is odd, equation (11).
    hk = h * k
    hkcn = hk + rho * n
    sqrt_expr = ieee.sqrt(h * h - 2 * rho * hk + k * k + n * un_cor)
    res = (
        _arctan(
            ieee.sqrt(float(n)) * (-(h + k) * hkcn - (hk - n) * sqrt_expr),
            (hk - n) * hkcn - n * (h + k) * sqrt_expr,
        )
        / _M_TWOPI
    )
    if n > 1:
        res += k / div * _odd_sum(x_hk, sgn_hk, div_k, factors)
        res += h / div * _odd_sum(x_kh, sgn_kh, div_h, factors)
    return res


class BivariateCumulativeStudentDistribution:
    """``P[X <= x, Y <= y]`` for a bivariate Student-t.

    # C++ parity: ``class BivariateCumulativeStudentDistribution`` —
    # bivariatestudenttdistribution.hpp:38-49,
    # bivariatestudenttdistribution.cpp:162-174.

    Parameters
    ----------
    n: degrees of freedom.
    rho: correlation.
    """

    __slots__ = ("_factors", "_n", "_rho")

    def __init__(self, n: int, rho: float) -> None:
        self._n: int = n
        self._rho: float = float(rho)
        qassert.require(self._n > 0, "degrees of freedom must be positive")
        qassert.require(-1.0 <= self._rho <= 1.0, f"rho must be in [-1, 1] ({self._rho:g} not allowed)")
        self._factors: _Factors = _factors(self._n)

    def __call__(self, x: float, y: float) -> float:
        return _p_n(x, y, self._n, self._rho, self._factors)


__all__ = ["BivariateCumulativeStudentDistribution"]
