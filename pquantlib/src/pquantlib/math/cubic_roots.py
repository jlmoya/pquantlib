# (C) Copyright Nick Thompson 2021.
# (C) Copyright John Maddock 2006.
#
# Python port of cubic_roots in Boost.Math (boost/math/tools/cubic_roots.hpp) and of quadratic_roots in
# boost/math/tools/roots.hpp.
# Use, modification and distribution are subject to the Boost Software License, Version 1.0. The licence text is in
# LICENSE.TXT and at http://www.boost.org/LICENSE_1_0.txt
"""The real roots of a cubic equation, as Boost calculates them.

QuantLib takes them from Boost for the first guess of a SABR calibration.
"""

from __future__ import annotations

import math

from pquantlib.math import ieee
from pquantlib.math.ieee import divide, sqrt


def cubic_roots(a: float, b: float, c: float, d: float) -> tuple[float, float, float]:
    """Real roots of ``a x^3 + b x^2 + c x + d``, ascending, with NaN in the places that are left.

    A double root counts twice only if the rounding lets it be seen.
    """
    nan = math.nan
    if a == 0.0:
        if b == 0.0:
            if c == 0.0:
                return (0.0, 0.0, 0.0) if d == 0.0 else (nan, nan, nan)
            return -d / c, nan, nan
        return (*_quadratic_roots(b, c, d), nan)
    if d == 0.0:
        return _sorted([*_quadratic_roots(a, b, c), 0.0])
    p = b / a
    q = c / a
    r = d / a
    q3 = (p * p - 3.0 * q) / 9.0
    r2 = (2.0 * p * p * p - 9.0 * p * q + 27.0 * r) / 54.0
    roots = [nan, nan, nan]
    if r2 * r2 < q3 * q3 * q3:
        root_q = ieee.sqrt(q3)
        cosine = r2 / (q3 * root_q)
        theta = ieee.acos(cosine) / 3.0 if abs(cosine) <= 1.0 else nan
        st = ieee.sin(theta)
        ct = ieee.cos(theta)
        roots[0] = -2.0 * root_q * ct - p / 3.0
        roots[1] = -root_q * (-ct + ieee.sqrt(3.0) * st) - p / 3.0
        roots[2] = root_q * (ct + ieee.sqrt(3.0) * st) - p / 3.0
    else:
        arg = r2 * r2 - q3 * q3 * q3
        big_a = (-1.0 if r2 >= 0.0 else 1.0) * math.cbrt(abs(r2) + sqrt(arg))
        big_b = q3 / big_a if big_a != 0.0 else 0.0
        roots[0] = big_a + big_b - p / 3.0
        # as in Boost, equality is meant: any perturbation makes the other two roots complex
        if big_a == big_b or arg == 0.0:
            roots[1] = roots[2] = -big_a - p / 3.0
    return _sorted([_polished(a, b, c, d, root) for root in roots])


def _polished(a: float, b: float, c: float, d: float, root: float) -> float:
    """One step of Halley's method."""
    f = _fma(_fma(_fma(a, root, b), root, c), root, d)
    df = _fma(_fma(3.0 * a, root, 2.0 * b), root, c)
    if df == 0.0:
        return root
    d2f = _fma(6.0 * a, root, 2.0 * b)
    denominator = 2.0 * df * df - f * d2f
    if denominator != 0.0:
        return root - 2.0 * f * df / denominator
    return root - f / df


def _quadratic_roots(a: float, b: float, c: float) -> tuple[float, float]:
    """Real roots of ``a x^2 + b x + c`` for ``a`` other than zero, ascending, or two NaN."""
    if b == 0.0:
        x0_squared = -c / a
        if x0_squared < 0.0:
            return math.nan, math.nan
        x0 = ieee.sqrt(x0_squared)
        return -x0, x0
    w = 4.0 * a * c
    discriminant = _fma(b, b, -w) + _fma(-c, 4.0 * a, w)
    if discriminant < 0.0:
        return math.nan, math.nan
    q = -(b + math.copysign(sqrt(discriminant), b)) / 2.0
    x0 = q / a
    x1 = divide(c, q)
    return (x0, x1) if x0 < x1 else (x1, x0)


def _fma(x: float, y: float, z: float) -> float:
    try:
        return math.fma(x, y, z)
    except (OverflowError, ValueError):
        # math.fma raises where C++ gives an infinity or NaN
        return x * y + z


def _sorted(roots: list[float]) -> tuple[float, float, float]:
    first, second, third = sorted(roots, key=lambda root: (math.isnan(root), 0.0 if math.isnan(root) else root))
    return first, second, third


__all__ = ["cubic_roots"]
